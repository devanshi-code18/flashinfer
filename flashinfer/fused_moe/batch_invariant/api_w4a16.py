# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The W4A16 MoE classes ``moe.w4a16.<act>``: MXFP4 expert weights (e2m1 codes, two per byte, the low nibble the even
element; one UE8M0 byte per 32 elements of a row) against bf16 activations, defined as the bf16 classes on the exactly
decoded weights (:mod:`.spec_w4a16`). The op is the bf16 op (:func:`.api.fused_moe`: routing, plan, gather, two grouped
GEMMs, slot-order combine) with the expert weights kept at 4-bit and decoded where the GEMM reads them: both GEMMs run the
W4A16 swapped body (:mod:`.blocks.swap_w4a16`) at every token count -- the packed weight tile streams through the TMA and
transform warpgroups decode it into the tensor memory, where the ``mma16`` fold reads its A operand (the bf16 swapped
body's instructions, A from TMEM); the token tile (8 .. 256, :func:`.blocks.swap_w4a16.is_w4a16_record`) grows with the
rows per expert, so prefill decodes in the kernel too (no bf16 copy of the experts). A record is a placement of the class:
the output equals the bf16 op on :meth:`MoEWeightsW4A16.dequantize`'s weights bit for bit at every record (the tests
compare them).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union

import torch

from ...gemm.batch_invariant.generator import Knobs
from . import spec as S
from .api import (
    MoEWeights,
    _check_fused_inputs,
    combine_rows,
    gather_rows,
    interleave_fc1,
    launch_grid,
    permute_plan,
    swapped_pads,
)
from .blocks.epilogue import GroupedChain
from .blocks.scheduler import MAX_E
from .spec_w4a16 import CLASS, MX_BLOCK

__all__ = [
    "CLASS",
    "MoEWeightsW4A16",
    "decode_mxfp4",
    "fused_moe_w4a16",
    "grouped_gemm_w4a16",
    "w4a16_record",
]

#: K must be a whole number of 128-element stages for the decoding swapped body (one 32-bit word of scale bytes per row and
#: k-tile) and of 32-element scale blocks for the decode.
K_ALIGN = 128

_E2M1 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _scale_bits(sf: torch.Tensor) -> torch.Tensor:
    """UE8M0 bytes -> the bf16 powers of two ``2^(s - 127)`` (``0x00`` -> the subnormal ``2^-127``, ``0xFF`` -> NaN)."""
    s = sf.to(torch.int32)
    bits = torch.where(
        s == 0,
        torch.full_like(s, 0x40),
        torch.where(s == 255, torch.full_like(s, 0x7FC0), s << 7),
    )
    return bits.to(torch.int16).view(torch.bfloat16)


def decode_mxfp4(w4: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """The class's weight decode (the reference): ``w4 [..., K / 2]`` uint8 packed e2m1 (low nibble first), ``sf [..., K /
        32]`` uint8 UE8M0 -> ``[..., K]`` bf16, ``bf16(e2m1) * 2^(s - 127)`` rounded once (exact for ``s <= 252``; the
    largest codes at 253 / 254 round to +-inf; 255 is NaN). Chunked over the leading rows."""
    if w4.dtype != torch.uint8 or sf.dtype != torch.uint8:
        raise TypeError("decode_mxfp4 takes uint8 packed codes and uint8 UE8M0 scales")
    KB = w4.shape[-1]
    K = 2 * KB
    if sf.shape[-1] * MX_BLOCK != K or sf.shape[:-1] != w4.shape[:-1]:
        raise ValueError(
            f"scales {tuple(sf.shape)} do not match codes {tuple(w4.shape)}"
        )
    lut = torch.tensor(_E2M1, dtype=torch.bfloat16, device=w4.device)
    w2 = w4.reshape(-1, KB)
    s2 = sf.reshape(-1, sf.shape[-1])
    out = torch.empty(w2.shape[0], K, dtype=torch.bfloat16, device=w4.device)
    step = max(1, (1 << 24) // max(K, 1))
    for r0 in range(0, w2.shape[0], step):
        b = w2[r0 : r0 + step]
        codes = torch.stack([b & 0xF, b >> 4], dim=-1).reshape(b.shape[0], K)
        vals = lut[codes.long()]
        scale = _scale_bits(s2[r0 : r0 + step]).repeat_interleave(MX_BLOCK, dim=-1)
        out[r0 : r0 + step] = vals * scale  # an exact product, rounded to itself
    return out.reshape(*w4.shape[:-1], K)


def scales_ktile_major(sf: torch.Tensor) -> torch.Tensor:
    """The decoding swapped body's scale layout: ``sf [E, N, K / 32]`` uint8 -> ``[E, K / 128, N]`` int32, word ``(e, t,
    n)`` = row ``n``'s four scale bytes of the k-tile ``t`` (little-endian: byte ``j`` the block ``4 t + j``), so one TMA box
    of 128 rows x one k-tile is 512 contiguous bytes. A copy of the scales (1/16 of the codes' bytes), no arithmetic."""
    E, N, KS = sf.shape
    return (
        sf.view(E, N, KS // 4, 4)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(torch.int32)
        .view(E, KS // 4, N)
    )


def scales_row_major(st: torch.Tensor) -> torch.Tensor:
    """The inverse of :func:`scales_ktile_major`: ``[E, K / 128, N]`` int32 -> ``sf [E, N, K / 32]`` uint8 (a copy, no
    arithmetic)."""
    E, KT, N = st.shape
    return (
        st.contiguous()
        .view(torch.uint8)
        .view(E, KT, N, 4)
        .permute(0, 2, 1, 3)
        .reshape(E, N, 4 * KT)
    )


# ----------------------------------------------------------------------------- weights


@dataclass
class MoEWeightsW4A16:
    """The expert weights as the W4A16 kernels consume them: ``w1i [E, N1, H / 2]`` uint8 packed e2m1, the rows
    interleaved as :func:`.api.interleave_fc1` interleaves the bf16 class's (gated; as given ungated: ``N1 = I``), and
    their UE8M0 scales ``s1t [E, H / 128, N1]`` int32 k-tile-major (:func:`scales_ktile_major`: the kernel's layout, the
    only copy held: 4.25 bits per weight); ``w2 [E, H, I / 2]`` and ``s2t [E, I / 128, H]``; the GEMM1 chain ``act`` with
    its ``params``. ``s1`` / ``s2``: the row-major scale bytes ``[E, N, K / 32]`` uint8, rebuilt on demand."""

    w1i: torch.Tensor
    s1t: torch.Tensor
    w2: torch.Tensor
    s2t: torch.Tensor
    gated: bool = True
    act: str = "silu"
    params: Tuple[Optional[float], ...] = ()

    @property
    def s1(self) -> torch.Tensor:
        return scales_row_major(self.s1t)

    @property
    def s2(self) -> torch.Tensor:
        return scales_row_major(self.s2t)

    @staticmethod
    def from_quantized(
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        *,
        gated: bool = True,
        act: Optional[str] = None,
        params: Sequence[Optional[float]] = (),
        interleaved: bool = False,
    ) -> "MoEWeightsW4A16":
        """An MXFP4 checkpoint's experts, taken as given: ``w1 [E, N1, H / 2]`` uint8 (FlashInfer's canonical row order: up
        rows, then gate rows, for a gated chain), ``w1_scale [E, N1, H / 32]`` uint8 UE8M0 (row-major), ``w2 [E, H, I / 2]``,
        ``w2_scale [E, H, I / 32]``. No arithmetic: the gate / up rows of both tensors are interleaved (a row permutation)."""
        act = act if act is not None else ("silu" if gated else "relu2")
        if act not in (S.ACTS if gated else S.UNGATED_ACTS):
            raise ValueError(f"no {'gated' if gated else 'ungated'} chain {act!r}")
        key = S.params_key(params)
        if len(key) != len(S.ACT_PARAMS.get(act, ())):
            raise ValueError(
                f"chain {act!r} takes parameters {S.ACT_PARAMS.get(act, ())}, got {key!r}"
            )
        for name, t in (
            ("w1", w1),
            ("w1_scale", w1_scale),
            ("w2", w2),
            ("w2_scale", w2_scale),
        ):
            if t.dtype != torch.uint8 or t.dim() != 3:
                raise TypeError(
                    f"MoEWeightsW4A16: {name} must be a 3-D uint8 tensor, got {t.dtype} {tuple(t.shape)}"
                )
        E, N1, HB = w1.shape
        H = 2 * HB
        I = N1 // 2 if gated else N1
        if not 1 <= E <= MAX_E:
            raise ValueError(
                f"the W4A16 MoE classes take 1 to {MAX_E} experts, got {E}"
            )
        if tuple(w2.shape) != (E, H, I // 2):
            raise ValueError(
                f"w2 {tuple(w2.shape)} does not match w1 {tuple(w1.shape)} (gated={gated})"
            )
        if tuple(w1_scale.shape) != (E, N1, H // MX_BLOCK) or tuple(w2_scale.shape) != (
            E,
            H,
            I // MX_BLOCK,
        ):
            raise ValueError(
                f"scales {tuple(w1_scale.shape)} / {tuple(w2_scale.shape)} do not match the weights (one UE8M0 byte per "
                f"{MX_BLOCK} elements of a row)"
            )
        if H % K_ALIGN or I % K_ALIGN:
            raise ValueError(
                f"H ({H}) and I ({I}) must be multiples of {K_ALIGN} (whole 128-element decode stages)"
            )
        if gated and not interleaved:
            w1, w1_scale = interleave_fc1(w1), interleave_fc1(w1_scale)
        return MoEWeightsW4A16(
            w1.contiguous(),
            scales_ktile_major(w1_scale.contiguous()),
            w2.contiguous(),
            scales_ktile_major(w2_scale.contiguous()),
            gated,
            act,
            key,
        )

    @staticmethod
    def prepare(
        fc1: torch.Tensor,
        fc2: torch.Tensor,
        gated: bool = True,
        act: Optional[str] = None,
        params: Sequence[Optional[float]] = (),
    ) -> "MoEWeightsW4A16":
        """bf16 experts (``fc1 [E, N1, H]`` canonical, ``fc2 [E, H, I]``) quantized by the ``mxfp4.quant`` class (the
        batch-invariant MXFP4 quantizer, one UE8M0 scale per 32 elements of a row, linear scale layout)."""
        from ...batch_invariant.quantization.mx_api import mx_quantize
        from ...batch_invariant.quantization.mx_spec import MXFP4 as MXFP4_FORMAT

        def q(w):
            E_, R, K = w.shape
            c, s = mx_quantize(
                w.reshape(E_ * R, K).to(torch.bfloat16).contiguous(),
                MXFP4_FORMAT,
                "linear",
            )
            return c.reshape(E_, R, K // 2), s.reshape(E_, R, K // MX_BLOCK)

        c1, s1 = q(fc1)
        c2, s2 = q(fc2)
        return MoEWeightsW4A16.from_quantized(
            c1, s1, c2, s2, gated=gated, act=act, params=params
        )

    @property
    def num_experts(self) -> int:
        return self.w1i.shape[0]

    @property
    def hidden_size(self) -> int:
        return 2 * self.w1i.shape[2]

    @property
    def intermediate_size(self) -> int:
        return self.w1i.shape[1] // 2 if self.gated else self.w1i.shape[1]

    @property
    def chain1(self) -> GroupedChain:
        return GroupedChain(
            "glu" if self.gated else "act", self.act, "bf16", self.params
        )

    def dequantize(self) -> MoEWeights:
        """The bf16 class's weights this class is defined on: the decoded tensors (already interleaved)."""
        return MoEWeights(
            decode_mxfp4(self.w1i, self.s1),
            decode_mxfp4(self.w2, self.s2),
            self.gated,
            self.act,
            self.params,
        )

    def view(self) -> Dict[str, object]:
        return {
            "w1i": self.w1i,
            "s1t": self.s1t,
            "w2": self.w2,
            "s2t": self.s2t,
            "gated": self.gated,
            "act": self.act,
            "params": self.params,
        }

    @staticmethod
    def from_view(view: Dict[str, object]) -> "MoEWeightsW4A16":
        gated = bool(view.get("gated", True))
        return MoEWeightsW4A16(
            view["w1i"],  # type: ignore[arg-type]
            view["s1t"],  # type: ignore[arg-type]
            view["w2"],  # type: ignore[arg-type]
            view["s2t"],  # type: ignore[arg-type]
            gated,
            str(view.get("act", "silu" if gated else "relu2")),
            tuple(view.get("params", ())),  # type: ignore[arg-type]
        )


# ----------------------------------------------------------------------------- the op


def _swapped_default(T: int, k: int, E: int) -> Knobs:
    """The op's default record (both GEMMs): the W4A16 swapped record at the token tile :func:`.blocks.swap_w4a16.
    default_token_tile` picks for the mean routed rows per expert."""
    from .blocks.swap_w4a16 import default_token_tile, w4a16_knobs

    return w4a16_knobs(default_token_tile(-(-T * k // E)))


def w4a16_record(config: Knobs) -> Knobs:
    """The W4A16 record the op runs for a given record (a placement): a W4A16 record as given; a bf16 swapped record keeps
    its token tile and raster at the 128-row weight tile; a bf16 grouped record (tokens on the M side) takes the widest
    default token tile within its M tile."""
    from .blocks.swap_w4a16 import W4A16_DEFAULT_TILES, is_w4a16_record, w4a16_knobs

    if is_w4a16_record(config):
        return config
    if config.swap_ab:
        return w4a16_knobs(config.tile_n, raster=config.raster_along)
    tn = max(
        [t for t in W4A16_DEFAULT_TILES if t <= config.tile_m]
        or [W4A16_DEFAULT_TILES[0]]
    )
    return w4a16_knobs(tn, raster=config.raster_along)


def grouped_gemm_w4a16(
    a: torch.Tensor,
    w4: torch.Tensor,
    sf: Optional[torch.Tensor],
    counts: torch.Tensor,
    config: Knobs,
    chain: Union[str, GroupedChain] = "plain",
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
    Tk: Optional[int] = None,
    grid: Optional[int] = None,
    sft: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """:func:`.api.grouped_gemm` with the weights ``w4 [E, N, K / 2]`` / ``sf [E, N, K / 32]`` (uint8) decoded in the kernel:
    the W4A16 swapped body at ``w4a16_record(config)`` (any record: a placement). The bits of ``grouped_gemm(a,
    decode_mxfp4(w4, sf), ...)`` at every record. ``sft``: the scales k-tile-major (:func:`scales_ktile_major`; ``sf`` may be
    None then), made
    here when not given."""
    from .api import _DTYPE_OF, _OUT, _check_grouped_chain, _grouped_out
    from .blocks.swap_w4a16 import K256_MAX_TOKEN_TILE, get_compiled_swapped_w4a16

    E, N, KB = w4.shape
    K = 2 * KB
    if a.shape[1] != K or a.dtype != torch.bfloat16:
        raise ValueError(
            f"grouped_gemm_w4a16: rows {tuple(a.shape)} {a.dtype} do not match the weights' K = {K}"
        )
    if K % K_ALIGN:
        raise ValueError(f"grouped_gemm_w4a16: K = {K} must be a multiple of {K_ALIGN}")
    Tk = Tk if Tk is not None else (out.shape[0] if out is not None else a.shape[0])
    config = w4a16_record(config)
    if isinstance(chain, str):
        chain = GroupedChain.legacy(chain, _OUT[out_dtype])
    n_out = _check_grouped_chain("grouped_gemm_w4a16", N, chain)
    out = _grouped_out(
        "grouped_gemm_w4a16", out, Tk, n_out, _DTYPE_OF[chain.out_fmt], a.device
    )
    # the 256-element k-step where K allows it and the token tile streams the weights (a placement)
    k256 = K % (2 * K_ALIGN) == 0 and config.tile_n <= K256_MAX_TOKEN_TILE
    kernel = get_compiled_swapped_w4a16(config, chain, k256)
    if Tk == 0:
        return out
    if grid is None:
        grid = launch_grid(a.device, config, Tk, E, N)
    if sft is None:
        sft = scales_ktile_major(sf)
    kernel(
        a.unsqueeze(-1), w4.permute(1, 2, 0), sft.permute(2, 1, 0), out, counts, grid
    )
    return out


def fused_moe_w4a16(
    x: torch.Tensor,
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    w: MoEWeightsW4A16,
    out: Optional[torch.Tensor] = None,
    config1: Optional[Knobs] = None,
    config2: Optional[Knobs] = None,
    return_intermediates: bool = False,
    plan: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    finalize: bool = True,
    w_round: bool = False,
):
    """The W4A16 MoE FFN for pre-routed tokens: :func:`.api.fused_moe` on ``w.dequantize()`` bit for bit, with the weights
    read at 4.25 bits per element. ``config1`` / ``config2``: the GEMMs' records (by default :func:`_swapped_default`; a given
    record runs as :func:`w4a16_record`; placements all); ``finalize=False`` skips the combine (the unfinalized form of
    :func:`.api.fused_moe`)."""
    if not isinstance(w, MoEWeightsW4A16):
        raise TypeError(
            "fused_moe_w4a16 takes MoEWeightsW4A16 (MoEWeightsW4A16.prepare / from_quantized)"
        )
    T, H, k, experts, scales, out = _check_fused_inputs(
        "fused_moe_w4a16",
        x,
        token_selected_experts,
        token_final_scales,
        out,
        w.hidden_size,
        torch.bfloat16,
        8,
        "bf16",
    )
    E, I = w.num_experts, w.intermediate_size
    if config1 is None or config2 is None:
        # the decoding swapped body at every token count: the token tile grows with the rows per expert, the weights stay
        # 4-bit (decoded in the kernel)
        c = _swapped_default(T, k, E)
        config1, config2 = config1 or c, config2 or c
    config1, config2 = w4a16_record(config1), w4a16_record(config2)
    counts, dest, src = plan if plan is not None else permute_plan(experts, E)
    Tk = T * k
    pad1, pad2 = swapped_pads(config1, config2)
    a_buf = torch.empty(Tk + pad2, I, dtype=torch.bfloat16, device=x.device)
    x_buf, x_perm = gather_rows(x, src, k, Tk, pad1, "bf16")
    a = grouped_gemm_w4a16(
        x_buf, w.w1i, None, counts, config1, w.chain1, out=a_buf[:Tk], Tk=Tk, sft=w.s1t
    )
    y = grouped_gemm_w4a16(
        a_buf, w.w2, None, counts, config2, "plain", torch.bfloat16, Tk=Tk, sft=w.s2t
    )
    if finalize:
        combine_rows(y, dest, scales, out, k, w_round)
    if return_intermediates:
        return out, dict(
            counts=counts,
            dest=dest,
            src=src,
            x_perm=x_perm,
            a=a,
            y=y,
            config1=config1,
            config2=config2,
        )
    return out
