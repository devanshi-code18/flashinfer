# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The W4A16 MoE classes (MXFP4 expert weights x bf16 activations, :mod:`flashinfer.fused_moe.batch_invariant.api_w4a16`):
the class is the bf16 class on the exactly decoded weights, so every test here compares bits with the bf16 op on
``MoEWeightsW4A16.dequantize()`` (never a tolerance), plus the decode itself against a float64 model."""

import itertools

import pytest
import torch

from flashinfer.utils import get_compute_capability

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda"))[0] != 10,
    reason="the batch-invariant MoE classes run on SM100 / SM103 / SM107",
)

# Kimi-K3 routed experts: hidden 3584, intermediate 3072, top-16 of 896 (112 per rank at EP8), SiTU (4, 25)
KIMI = dict(H=3584, I=3072, k=16, E=112)
SITU_KIMI = ("situ", (4.0, 25.0, None))


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _mx(E, N, K, g, lo=118, hi=130):
    w4 = torch.randint(0, 256, (E, N, K // 2), generator=g, dtype=torch.uint8)
    sf = torch.randint(lo, hi, (E, N, K // 32), generator=g, dtype=torch.uint8)
    return w4.cuda(), sf.cuda()


def _weights(H, I, E, g, act="silu", params=(), gated=True):
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import MoEWeightsW4A16

    N1 = 2 * I if gated else I
    w1, s1 = _mx(E, N1, H, g)
    w2, s2 = _mx(E, H, I, g)
    return MoEWeightsW4A16.from_quantized(
        w1, s1, w2, s2, gated=gated, act=act, params=params
    )


def _routing(T, k, E, g, hot=None):
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).to(
        torch.int32
    )
    if hot is not None:
        ids[:, : len(hot)] = torch.tensor(hot, dtype=torch.int32)
    w = torch.rand(T, k, generator=g)
    w = (w / w.sum(-1, keepdim=True)).float()
    return ids.cuda(), w.cuda()


def test_decode_is_exact_for_every_code_and_scale():
    """``deq(c, s) = e2m1(c) * 2^(s - 127)`` in bf16 is the float64 value rounded once, for all 16 codes x the 255 non-NaN
    scales: exact for ``s <= 252`` (signed zeros included: the code 0x8 is -0), the largest codes at ``s`` 253 / 254 round to
    +-inf. (The kernel's decode: ``test_in_kernel_decode_takes_the_whole_scale_range``.)"""
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import decode_mxfp4

    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)
    codes = torch.arange(256, dtype=torch.uint8)  # every byte: both nibbles
    w4 = codes.repeat(255, 1).view(255, 2, 128).contiguous()  # [255, 2, 128] -> K = 256
    s = torch.arange(0, 255, dtype=torch.uint8)  # 0x00 .. 0xFE
    sf = s.view(255, 1, 1).expand(255, 2, 8).contiguous()
    got = decode_mxfp4(w4.cuda(), sf.cuda()).cpu()
    nib = torch.stack([w4 & 0xF, w4 >> 4], dim=-1).reshape(255, 2, 256).long()
    sign = torch.where(nib & 8 != 0, -1.0, 1.0).to(torch.float64)
    v = (
        sign
        * e2m1[nib & 7]
        * torch.pow(
            torch.tensor(2.0, dtype=torch.float64), s.double().view(255, 1, 1) - 127
        )
    )
    ref = v.to(torch.bfloat16)
    exact = s <= 252
    assert torch.equal(
        ref[exact].double(), v[exact]
    )  # representable: the decode is exact
    # 253 / 254: the codes whose product reaches 2^128 round to +-inf, as one mul.rn does
    assert ref[~exact].isinf().any()
    assert torch.equal(bits(got), bits(ref))


def test_from_quantized_takes_the_checkpoint_bytes_as_given():
    """``from_quantized`` (the ``prepare_quantized_weights`` path) keeps the checkpoint's bytes: its decoded weights are the
    bf16 class's ``MoEWeights.prepare`` of the decoded checkpoint (the gate / up interleave moves rows of the codes and their
    scales together); refused shapes raise."""
    from flashinfer.fused_moe.batch_invariant.api import MoEWeights
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import (
        MoEWeightsW4A16,
        decode_mxfp4,
    )

    g = torch.Generator().manual_seed(1)
    E, H, I = 3, 256, 384
    w1, s1 = _mx(E, 2 * I, H, g)
    w2, s2 = _mx(E, H, I, g)
    w = MoEWeightsW4A16.from_quantized(w1, s1, w2, s2)
    ref = MoEWeights.prepare(decode_mxfp4(w1, s1), decode_mxfp4(w2, s2))
    d = w.dequantize()
    assert torch.equal(bits(d.w1i), bits(ref.w1i)) and torch.equal(
        bits(d.w2), bits(ref.w2)
    )
    with pytest.raises(ValueError):
        MoEWeightsW4A16.from_quantized(
            w1[:, :, :96], s1[:, :, :6], w2, s2
        )  # H = 192: not a multiple of 128
    with pytest.raises(ValueError):
        MoEWeightsW4A16.from_quantized(w1, s1[:, :, :4], w2, s2)
    with pytest.raises(TypeError):
        MoEWeightsW4A16.from_quantized(w1.view(torch.int8), s1, w2, s2)


def test_prepare_is_the_mxfp4_quant_class_then_from_quantized():
    """``prepare`` from bf16 experts quantizes with the batch-invariant ``mxfp4.quant`` class (linear scales) and is
    ``from_quantized`` of those bytes."""
    from flashinfer.batch_invariant.quantization.mx_api import mx_quantize
    from flashinfer.batch_invariant.quantization.mx_spec import MXFP4
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import MoEWeightsW4A16

    g = torch.Generator().manual_seed(2)
    E, H, I = 2, 256, 256
    fc1 = (torch.randn(E, 2 * I, H, generator=g) * 0.05).to(torch.bfloat16).cuda()
    fc2 = (torch.randn(E, H, I, generator=g) * 0.05).to(torch.bfloat16).cuda()
    w = MoEWeightsW4A16.prepare(fc1, fc2)
    c1, q1 = mx_quantize(fc1.reshape(-1, H), MXFP4, "linear")
    c2, q2 = mx_quantize(fc2.reshape(-1, I), MXFP4, "linear")
    v = MoEWeightsW4A16.from_quantized(
        c1.view(E, 2 * I, H // 2),
        q1.view(E, 2 * I, H // 32),
        c2.view(E, H, I // 2),
        q2.view(E, H, I // 32),
    )
    for a, b in ((w.w1i, v.w1i), (w.s1, v.s1), (w.w2, v.w2), (w.s2, v.s2)):
        assert torch.equal(a, b)
    # one scale layout held (the kernel's), the row-major bytes rebuilt from it exactly
    assert set(w.view()) >= {"w1i", "s1t", "w2", "s2t"} and "s1" not in w.view()


def test_grouped_gemm_decodes_to_the_bf16_bits_at_every_record():
    """The decoding swapped body at every token tile (8 .. 256), and at the W4A16 records the bf16 grouped records map to,
    gives the bf16 grouped GEMM's bits on the decoded weights: fp32 / bf16 outputs, the gated and the ungated chain, groups
    of 0 .. 300 rows (one to several token tiles), empty experts, K in {128, 384, 512}, the dense buffer with 32 pad rows
    (a wide tile's last box reads the TMA's zero fill past it)."""
    from flashinfer.fused_moe.batch_invariant.api import grouped_gemm
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import (
        decode_mxfp4,
        grouped_gemm_w4a16,
    )
    from flashinfer.fused_moe.batch_invariant.blocks.swap_w4a16 import (
        W4A16_TOKEN_TILES,
        w4a16_knobs,
    )
    from flashinfer.gemm.batch_invariant.generator import Knobs

    g = torch.Generator().manual_seed(3)
    dense = Knobs((64, 64), (1, 1), False, True, "m", 1)
    dense2 = Knobs((128, 128), (1, 1), False, True, "m", 1)
    for counts, N, K in [
        ([5, 0, 70, 1, 33, 64, 0, 3], 256, 512),
        ([300, 0, 129, 256, 2], 384, 256),
        ([1] * 16, 384, 384),
        ([3, 7, 11, 13] * 8, 1024, 128),
        ([0] * 60 + [40] + [0] * 3, 128, 256),
    ]:
        E, Tk = len(counts), sum(counts)
        cnt = torch.tensor(counts, dtype=torch.int32, device="cuda")
        w4, sf = _mx(E, N, K, g)
        wb = decode_mxfp4(w4, sf)
        a = (
            ((torch.rand(Tk + 32, K, generator=g) * 2 - 1) * 2)
            .to(torch.bfloat16)
            .cuda()
        )
        for ch, dt in (
            ("plain", torch.float32),
            ("plain", torch.bfloat16),
            ("swiglu", torch.bfloat16),
            ("relu2", torch.bfloat16),
        ):
            ref = grouped_gemm(a, wb, cnt, dense, ch, dt, Tk=Tk)
            for cfg in [w4a16_knobs(tn) for tn in W4A16_TOKEN_TILES] + [
                dense,
                dense2,
            ]:
                got = grouped_gemm_w4a16(a, w4, sf, cnt, cfg, ch, dt, Tk=Tk)
                assert torch.equal(bits(got), bits(ref)), (
                    cfg.describe(),
                    ch,
                    dt,
                    counts[:4],
                    N,
                    K,
                )


def test_in_kernel_decode_takes_the_whole_scale_range():
    """The decoding swapped body at the scale bytes' edges -- 0 (``2^-127``, a bf16 subnormal), 1, 2, 126 .. 128, 250 ..
    252, and 253 / 254 (the largest codes round to +-inf) -- with every code byte in every row: the bf16 grouped GEMM's
    bits on ``decode_mxfp4``'s weights at every token tile (the NaN outputs of the inf rows: NaN in both). 255 (NaN) is
    outside the class's domain."""
    from flashinfer.fused_moe.batch_invariant.api import grouped_gemm
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import (
        decode_mxfp4,
        grouped_gemm_w4a16,
    )
    from flashinfer.fused_moe.batch_invariant.blocks.swap_w4a16 import (
        W4A16_TOKEN_TILES,
        w4a16_knobs,
    )
    from flashinfer.gemm.batch_invariant.generator import Knobs

    g = torch.Generator().manual_seed(11)
    E, N, K = 3, 256, 512
    counts = [9, 0, 40]
    finite = torch.tensor([0, 1, 2, 126, 127, 128, 250, 251, 252], dtype=torch.uint8)
    # every byte once per row (K / 2 = 256 bytes), in a per-row order
    w4 = torch.stack([torch.randperm(256, generator=g) for _ in range(E * N)]).to(
        torch.uint8
    )
    w4 = w4.view(E, N, K // 2)
    sf = finite[torch.randint(len(finite), (E, N, K // 32), generator=g)]
    big = torch.arange(N) % 37 == 5  # a few rows carry the overflowing scales
    sf[:, big, :] = torch.tensor([253, 254], dtype=torch.uint8)[
        torch.randint(2, (E, int(big.sum()), K // 32), generator=g)
    ]
    w4, sf = w4.cuda(), sf.cuda()
    cnt = torch.tensor(counts, dtype=torch.int32, device="cuda")
    Tk = sum(counts)
    a = (torch.rand(Tk + 32, K, generator=g) * 2 - 1).to(torch.bfloat16).cuda()
    ref = grouped_gemm(
        a,
        decode_mxfp4(w4, sf),
        cnt,
        Knobs((64, 64), (1, 1), False, True, "m", 1),
        "plain",
        torch.float32,
        Tk=Tk,
    )
    assert ref.isinf().any() and ref.isfinite().any()
    nan = ref.isnan()
    for tn in W4A16_TOKEN_TILES:
        got = grouped_gemm_w4a16(
            a,
            w4,
            sf,
            cnt,
            w4a16_knobs(tn),
            "plain",
            torch.float32,
            Tk=Tk,
        )
        assert torch.equal(got.isnan(), nan), tn
        assert torch.equal(bits(got)[~nan], bits(ref)[~nan]), tn


@pytest.mark.parametrize(
    "act,params,gated",
    [
        ("silu", (), True),
        (SITU_KIMI[0], SITU_KIMI[1], True),
        ("gelu_tanh", (), True),
        ("relu2", (), False),
    ],
    ids=["swiglu", "situ_kimi", "geglu_tanh", "relu2"],
)
def test_op_is_the_bf16_class_on_the_decoded_weights(act, params, gated):
    """``fused_moe_w4a16`` == the bf16 ``fused_moe`` on ``dequantize()`` bit for bit, at decode and prefill token counts
    (the dispatcher's swapped and grouped records), every chain listed, with dropped slots (id -1 / >= E)."""
    from flashinfer.fused_moe.batch_invariant.api import fused_moe
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import fused_moe_w4a16

    g = torch.Generator().manual_seed(4)
    H, I, k, E = 512, 384, 8, 32
    w = _weights(H, I, E, g, act, params, gated)
    wb = w.dequantize()
    for T in (1, 3, 17, 64, 300, 1100):
        x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
        ids, sc = _routing(T, k, E, g)
        if T > 2:
            ids[1, 0] = -1
            ids[2, 3] = E + 5
        got = fused_moe_w4a16(x, ids, sc, w)
        ref = fused_moe(x, ids, sc, wb)
        assert torch.equal(bits(got), bits(ref)), (act, T)


def test_records_and_placements_keep_the_bits():
    """Every record pair gives the same bits (the W4A16 swapped records at 8 .. 256 tokens, bf16 swapped and grouped records
    mapped to them), as for the bf16 class."""
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import fused_moe_w4a16
    from flashinfer.fused_moe.batch_invariant.blocks.swap import swap_knobs
    from flashinfer.fused_moe.batch_invariant.blocks.swap_w4a16 import w4a16_knobs
    from flashinfer.gemm.batch_invariant.generator import Knobs

    g = torch.Generator().manual_seed(5)
    H, I, k, E = 512, 256, 8, 16
    w = _weights(H, I, E, g, *SITU_KIMI)
    T = 40
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    ids, sc = _routing(T, k, E, g)
    recs = (
        [swap_knobs(tn, weight_tile=128) for tn in (8, 16, 32)]
        + [w4a16_knobs(tn) for tn in (64, 128, 256)]
        + [
            Knobs((128, 128), (1, 1), False, True, "m", 1),
            Knobs((128, 64), (1, 1), False, True, "n", 1),
        ]
    )
    outs = [
        bits(fused_moe_w4a16(x, ids, sc, w, config1=c1, config2=c2))
        for c1, c2 in itertools.product(recs, recs)
    ]
    for o in outs[1:]:
        assert torch.equal(o, outs[0])


def test_batch_permutation_and_subbatch_invariance_kimi_shape():
    """At the Kimi-K3 expert shape (H 3584, I 3072, top-16 of 112 local experts, SiTU 4 / 25) a token's bits do not depend on
    the batch: prefixes of 1 .. 4096 tokens, a permutation, sub-batches, a token alone, and a probe token with 2048 others on
    its own experts (one hot group) or on unrelated experts; the batches span the default records' token tiles 8 .. 256
    (decode to prefill), a hot group several 256-token tiles."""
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import fused_moe_w4a16

    g = torch.Generator().manual_seed(6)
    H, I, k, E = KIMI["H"], KIMI["I"], KIMI["k"], KIMI["E"]
    w = _weights(H, I, E, g, *SITU_KIMI)
    T = 4096
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    ids, sc = _routing(T, k, E, g)
    full = bits(fused_moe_w4a16(x, ids, sc, w))
    for n in (1, 2, 3, 7, 16, 33, 64, 128, 255, 512, 1000, 2048, 4095):
        assert torch.equal(
            bits(fused_moe_w4a16(x[:n], ids[:n], sc[:n], w)), full[:n]
        ), n
    perm = torch.randperm(T, generator=torch.Generator().manual_seed(7)).cuda()
    assert torch.equal(
        bits(fused_moe_w4a16(x[perm], ids[perm], sc[perm], w)), full[perm]
    )
    for n in (1, 5, 100, 777):
        idx = torch.randperm(T, generator=torch.Generator().manual_seed(n))[:n].cuda()
        assert torch.equal(
            bits(fused_moe_w4a16(x[idx], ids[idx], sc[idx], w)), full[idx]
        ), n
    extra = 2048
    x_e = (torch.randn(extra, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    w_e = torch.rand(extra, k, generator=g).cuda()
    for t in (0, T // 2, T - 1):
        hot = ids[t : t + 1].expand(extra, k).contiguous()
        out = fused_moe_w4a16(
            torch.cat([x[t : t + 1], x_e]),
            torch.cat([ids[t : t + 1], hot]),
            torch.cat([sc[t : t + 1], w_e]),
            w,
        )
        assert torch.equal(bits(out)[:1], full[t : t + 1]), ("hot group", t)
        mine = set(ids[t].tolist())
        others = (
            torch.tensor(
                [e for e in range(E) if e not in mine][:k],
                dtype=torch.int32,
                device="cuda",
            )
            .view(1, k)
            .expand(extra, k)
            .contiguous()
        )
        out = fused_moe_w4a16(
            torch.cat([x[t : t + 1], x_e]),
            torch.cat([ids[t : t + 1], others]),
            torch.cat([sc[t : t + 1], w_e]),
            w,
        )
        assert torch.equal(bits(out)[:1], full[t : t + 1]), ("unrelated hot experts", t)


def test_accuracy_against_a_float32_reference_kimi_shape():
    """Against a float32 evaluation of the same quantized model (decoded weights, fp32 GEMMs, fp32 SiTU, no bf16 intermediate, fp32 combine) the
    class's error is the bf16 class's rounding: relative l2 below 1%, and equal to the bf16 class's on the decoded weights
    (the same bits)."""
    from flashinfer.fused_moe.batch_invariant.api import fused_moe
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import (
        decode_mxfp4,
        fused_moe_w4a16,
    )

    g = torch.Generator().manual_seed(8)
    H, I, k, E = KIMI["H"], KIMI["I"], KIMI["k"], KIMI["E"]
    w = _weights(H, I, E, g, *SITU_KIMI)
    T = 64
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    ids, sc = _routing(T, k, E, g)
    got = fused_moe_w4a16(x, ids, sc, w).float()
    # canonical (un-interleaved) fp32 weights: decode, then undo the interleave by recomputing it on a row index
    from flashinfer.fused_moe.batch_invariant.api import interleave_fc1

    idx = (
        interleave_fc1(torch.arange(2 * I, device="cuda").view(1, 2 * I, 1).float())
        .view(-1)
        .long()
    )
    w1 = torch.empty(E, 2 * I, H, device="cuda")
    w1[:, idx] = decode_mxfp4(w.w1i, w.s1).float()
    w2 = decode_mxfp4(w.w2, w.s2).float()
    ref = torch.zeros(T, H, device="cuda")
    xf = x.float()
    for t in range(T):
        for r in range(k):
            e = int(ids[t, r])
            h = w1[e] @ xf[t]
            up, gate = h[:I], h[I:]
            act = (
                4.0
                * torch.tanh(gate / 4.0)
                * torch.sigmoid(gate)
                * (25.0 * torch.tanh(up / 25.0))
            )
            ref[t] += sc[t, r] * (w2[e] @ act)
    rel = ((got - ref).norm() / ref.norm()).item()
    assert rel < 1e-2, rel
    assert torch.equal(
        bits(fused_moe_w4a16(x, ids, sc, w)),
        bits(fused_moe(x, ids, sc, w.dequantize())),
    )
    print(f"rel l2 vs fp32 reference: {rel:.4%}")


def test_fingerprint_names_the_bf16_class_and_the_decode():
    from flashinfer.fused_moe.batch_invariant.spec import spec_fingerprint
    from flashinfer.fused_moe.batch_invariant.spec_w4a16 import spec_fingerprint_w4a16

    a = spec_fingerprint_w4a16(
        3584, 3072, 16, 112, act="situ", params=(4.0, 25.0, None)
    )
    b = spec_fingerprint_w4a16(3584, 3072, 16, 112)
    assert a != b and a.startswith("moe-")
    assert a != spec_fingerprint(
        3584, 3072, 16, 112, act="situ", params=(4.0, 25.0, None)
    )
    assert a == spec_fingerprint_w4a16(
        3584, 3072, 16, 112, act="situ", params=(4.0, 25.0, None)
    )


def test_layer_backend_is_the_bf16_backend_on_the_decoded_weights():
    """``MoELayer`` with ``BatchInvariantW4A16Config`` (``QuantConfig(weight=MXFP4)``): the weight view from
    ``prepare_quantized_weights`` (an MXFP4 checkpoint's bytes) and from ``prepare_weights`` (bf16 experts) give the bits of
    the bf16 backend on the decoded weights, from logits and pre-routed, SiTU at the Kimi scales; the unfinalized triple
    folds to the finalized output."""
    from flashinfer.fused_moe import (
        BackendOptions,
        BatchInvariantBf16Config,
        BatchInvariantW4A16Config,
        ExecutionConfig,
        ExpertConfig,
        MoEActivationPack,
        MoEConfig,
        MoEFinalizeConfig,
        MoELayer,
        MoEWeightPack,
        QuantConfig,
        RoutingConfig,
        RoutingInputMode,
        SiTU,
    )
    from flashinfer.fused_moe.api import QuantFormat
    from flashinfer.fused_moe.batch_invariant.api import combine_unfinalized
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import (
        MoEWeightsW4A16,
        decode_mxfp4,
    )
    from flashinfer.fused_moe.batch_invariant.runner import BatchInvariantMoeRunner
    from flashinfer.fused_moe.batch_invariant.runner_w4a16 import (
        BatchInvariantW4A16Runner,
    )
    from flashinfer.tllm_enums import RoutingMethodType

    g = torch.Generator().manual_seed(9)
    H, I, k, E = 512, 384, 8, 32
    act = SiTU(gate_scale=4.0, linear_scale=25.0)
    w1, s1 = _mx(E, 2 * I, H, g)
    w2, s2 = _mx(E, H, I, g)

    def layer(cfg, quant, finalize=True):
        return MoELayer(
            MoEConfig(
                routing=RoutingConfig(
                    num_experts=E, top_k=k, method=RoutingMethodType.Renormalize
                ),
                quant=quant,
                experts=ExpertConfig(intermediate_size=I),
                activation=act,
                backend=BackendOptions((cfg,)),
                execution=ExecutionConfig(enable_pdl=False, tune_max_num_tokens=1024),
                finalize=MoEFinalizeConfig(do_finalize=finalize),
            ),
            device=torch.device("cuda"),
        )

    pw = MoEWeightPack({})
    pw.prepare_for(
        BatchInvariantW4A16Runner.backend_key,
        BatchInvariantW4A16Config.prepare_quantized_weights(
            w1,
            s1,
            w2,
            s2,
            num_local_experts=E,
            hidden_size=H,
            intermediate_size=I,
            activation=act,
        ),
    )
    pb = MoEWeightPack({})
    pb.prepare_for(
        BatchInvariantMoeRunner.backend_key,
        BatchInvariantBf16Config.prepare_weights(
            decode_mxfp4(w1, s1),
            decode_mxfp4(w2, s2),
            num_local_experts=E,
            hidden_size=H,
            intermediate_size=I,
            activation=act,
        ),
    )
    lw = layer(BatchInvariantW4A16Config(), QuantConfig(weight=QuantFormat.MXFP4))
    lb = layer(BatchInvariantBf16Config(), QuantConfig())
    for T in (1, 5, 77, 700):
        x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
        logits = torch.randn(T, E, generator=g).cuda()
        ap = MoEActivationPack(
            x,
            None,
            routing_input_mode=RoutingInputMode.FromLogits,
            routing_logits=logits,
        )
        assert torch.equal(bits(lw(ap, pw)), bits(lb(ap, pb))), ("logits", T)
        ids, sc = _routing(T, k, E, g)
        ap = MoEActivationPack(
            x,
            None,
            topk_ids=ids,
            topk_weights=sc,
            routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        )
        out = lw(ap, pw)
        assert torch.equal(bits(out), bits(lb(ap, pb))), ("prerouted", T)
        triple = layer(
            BatchInvariantW4A16Config(),
            QuantConfig(weight=QuantFormat.MXFP4),
            finalize=False,
        )(ap, pw)
        assert torch.equal(bits(combine_unfinalized(*triple)), bits(out)), (
            "unfinalized",
            T,
        )
    # prepare_weights from bf16 experts == prepare_quantized_weights of the mxfp4.quant bytes
    fc1 = (torch.randn(E, 2 * I, H, generator=g) * 0.05).to(torch.bfloat16).cuda()
    fc2 = (torch.randn(E, H, I, generator=g) * 0.05).to(torch.bfloat16).cuda()
    v = BatchInvariantW4A16Config.prepare_weights(fc1, fc2, activation=act)
    ref = MoEWeightsW4A16.prepare(fc1, fc2, act="situ", params=(4.0, 25.0, None)).view()
    for key in ("w1i", "s1t", "w2", "s2t"):
        assert torch.equal(v[key], ref[key]), key
