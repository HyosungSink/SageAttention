import pytest
import torch
import torch.nn.functional as F

SUPPORTED_SM12X_CAPS = {(12, 0), (12, 1)}
BLOCK_SIZE = 128

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in SUPPORTED_SM12X_CAPS,
    reason="sageattn3 Blackwell kernel requires an SM120/SM121 CUDA GPU",
)


def _pad_128(length: int) -> int:
    return ((length + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE


@pytest.mark.parametrize(
    "batch,heads,q_len,kv_len",
    [
        (1, 24, 4096, 3072),
        (1, 24, 4096, 3112),
        (1, 1, 512, 128),
        (2, 128, 256, 128),
        (2, 128, 384, 128),
        (1, 4, 4096, 128),
        (2, 4, 300, 100),
        (2, 4, 130, 100),
        (2, 4, 100, 50),
    ],
)
def test_causal_q_gt_kv_shapes(batch, heads, q_len, kv_len):
    """Causal attention with q_len > kv_len completes across persistent waves and unaligned shapes."""
    import sageattn3

    gen = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn((batch, heads, q_len, 128), device="cuda", dtype=torch.bfloat16, generator=gen)
    k = torch.randn((batch, heads, kv_len, 128), device="cuda", dtype=torch.bfloat16, generator=gen)
    v = torch.randn((batch, heads, kv_len, 128), device="cuda", dtype=torch.bfloat16, generator=gen)

    out = sageattn3.sageattn3_blackwell(q, k, v, is_causal=True, per_block_mean=True)
    torch.cuda.synchronize()

    assert out.shape == q.shape
    assert out.dtype == q.dtype
    assert torch.isfinite(out).all()

    # Bound the asserted zero prefix to the intersection of skipped blocks and the
    # logical bottom-right causal prefix (q_len - kv_len) so unaligned cases do not
    # encode the pre-existing independent-padding over-masking behavior.
    zero_prefix = min(q_len - kv_len, _pad_128(q_len) - _pad_128(kv_len))
    if zero_prefix > 0:
        assert torch.count_nonzero(out[:, :, :zero_prefix, :]) == 0
    assert out[:, :, zero_prefix:, :].abs().max().item() > 0.0


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("per_block_mean", [True, False])
def test_causal_q_gt_kv_all_kernel_configs_and_bit_exact_tail(head_dim, dtype, per_block_mean):
    """Cover every compiled Is_causal=True specialization, LSE tile isolation, and bit-exact tail parity."""
    from sageattn3.api import (
        blockscaled_fp4_attn,
        preprocess_qkv,
        scale_and_quant_fp4,
        scale_and_quant_fp4_permute,
        scale_and_quant_fp4_transpose,
    )

    batch, heads, q_len, kv_len = 4, 8, 512, 128
    skipped_rows = q_len - kv_len
    skipped_blocks = skipped_rows // BLOCK_SIZE
    is_bf16 = dtype == torch.bfloat16

    gen = torch.Generator(device="cuda").manual_seed(7)
    q = torch.randn((batch, heads, q_len, head_dim), device="cuda", dtype=dtype, generator=gen)
    k = torch.randn((batch, heads, kv_len, head_dim), device="cuda", dtype=dtype, generator=gen)
    v = torch.randn((batch, heads, kv_len, head_dim), device="cuda", dtype=dtype, generator=gen)

    q_p, k_p, v_p, delta_s = preprocess_qkv(q, k, v, per_block_mean=per_block_mean)
    qlist = scale_and_quant_fp4(q_p)
    klist = scale_and_quant_fp4_permute(k_p)
    vlist = scale_and_quant_fp4_transpose(v_p)

    # Pre-seed the softmax_lse small-pool slot (64 KiB) with a finite sentinel while
    # out (>= 2 MiB for head_dim in {64, 128}) allocates from the large pool, so any
    # out-of-tile store_zero gLSE write from m_block=2 into m_block=3 (rows 384..511)
    # is deterministically caught.
    sentinel_val = 1.2345
    sentinel = torch.full((batch, heads, q_len), sentinel_val, device="cuda", dtype=torch.float32)
    sentinel_ptr = sentinel.data_ptr()
    del sentinel

    out_full, lse_full = blockscaled_fp4_attn(
        qlist,
        klist,
        vlist,
        delta_s,
        kv_len,
        is_causal=True,
        per_block_mean=per_block_mean,
        is_bf16=is_bf16,
    )
    torch.cuda.synchronize()

    assert out_full.shape == q.shape
    assert out_full.dtype == dtype
    assert torch.isfinite(out_full).all()
    assert torch.count_nonzero(out_full[:, :, :skipped_rows, :]) == 0
    assert lse_full.data_ptr() == sentinel_ptr
    assert torch.isposinf(lse_full[:, :, :skipped_rows]).all()
    assert (lse_full[:, :, skipped_rows:] == sentinel_val).all()
    assert out_full[:, :, skipped_rows:, :].abs().max().item() > 0.0

    # With identical quantized inputs and delta_s, non-skipped query tiles must be
    # bit-identical (including signed zeros) to an equal-length kernel launch.
    q_tail = q_p[:, :, skipped_rows:, :].contiguous()
    ds_tail = delta_s[:, :, skipped_blocks:, :].contiguous() if per_block_mean else delta_s
    out_tail, _ = blockscaled_fp4_attn(
        scale_and_quant_fp4(q_tail),
        klist,
        vlist,
        ds_tail,
        kv_len,
        is_causal=True,
        per_block_mean=per_block_mean,
        is_bf16=is_bf16,
    )
    torch.cuda.synchronize()
    assert torch.equal(
        out_full[:, :, skipped_rows:, :].contiguous().view(torch.uint16),
        out_tail.contiguous().view(torch.uint16),
    )


def test_noncausal_and_q_le_kv_unaffected():
    """Ensure non-causal q_len > kv_len and causal q_len <= kv_len remain intact."""
    import sageattn3

    gen = torch.Generator(device="cuda").manual_seed(19)
    q = torch.randn((2, 8, 512, 128), device="cuda", dtype=torch.bfloat16, generator=gen)
    k = torch.randn((2, 8, 256, 128), device="cuda", dtype=torch.bfloat16, generator=gen)
    v = torch.randn((2, 8, 256, 128), device="cuda", dtype=torch.bfloat16, generator=gen)

    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=False)
    out_nc = sageattn3.sageattn3_blackwell(q, k, v, is_causal=False)
    torch.cuda.synchronize()
    assert torch.isfinite(out_nc).all()
    cos_sim = F.cosine_similarity(out_nc.float().flatten(), ref.flatten(), dim=0).item()
    assert cos_sim > 0.95

    for q_len, kv_len in [(256, 256), (256, 512)]:
        qc = torch.randn((1, 8, q_len, 128), device="cuda", dtype=torch.bfloat16, generator=gen)
        kc = torch.randn((1, 8, kv_len, 128), device="cuda", dtype=torch.bfloat16, generator=gen)
        vc = torch.randn((1, 8, kv_len, 128), device="cuda", dtype=torch.bfloat16, generator=gen)
        out_c = sageattn3.sageattn3_blackwell(qc, kc, vc, is_causal=True)
        torch.cuda.synchronize()
        assert out_c.shape == qc.shape
        assert torch.isfinite(out_c).all()
        assert out_c.abs().max().item() > 0.0
