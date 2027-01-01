import gc
import pytest
import torch
import torch.nn.functional as F


def _require_cuda_and_vram(min_free_gb: float):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    gc.collect()
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < min_free_gb * (1024**3):
        pytest.skip(f"Insufficient free VRAM: {free_bytes / (1024**3):.1f} GiB < {min_free_gb} GiB")


def _max_element_offset(t: torch.Tensor) -> int:
    return sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))


@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("smooth_k", [False, True])
def test_sageattn_fused_qkv_strided_exceeding_uint32_offset(layout, smooth_k):
    """Fused-QKV views whose element offsets exceed 2^32 must match contiguous output."""
    _require_cuda_and_vram(26.0)
    from sageattention import sageattn

    gen = torch.Generator(device="cuda").manual_seed(0)
    num_heads = 56
    head_dim = 128
    seq_len = 200500 if layout == "NHD" else 204800

    qc = kc = vc = buf = q = k = v = out_contig = out_strided = None
    try:
        contig_shape = (1, seq_len, num_heads, head_dim) if layout == "NHD" else (1, num_heads, seq_len, head_dim)
        qc = torch.randn(contig_shape, device="cuda", dtype=torch.bfloat16, generator=gen)
        kc = torch.randn(contig_shape, device="cuda", dtype=torch.bfloat16, generator=gen)
        vc = torch.randn(contig_shape, device="cuda", dtype=torch.bfloat16, generator=gen)

        with torch.no_grad():
            out_contig = sageattn(qc, kc, vc, tensor_layout=layout, is_causal=False, smooth_k=smooth_k)

        if layout == "NHD":
            # stride_seq = 3 * 56 * 128 = 21504; (200500 - 1) * 21504 > 2^32
            buf = torch.empty(1, seq_len, 3, num_heads, head_dim, device="cuda", dtype=torch.bfloat16)
        else:
            # stride_h = 3 * 204800 * 128 = 78643200; 55 * 78643200 > 2^32
            buf = torch.empty(1, num_heads, 3, seq_len, head_dim, device="cuda", dtype=torch.bfloat16)

        q, k, v = buf[:, :, 0], buf[:, :, 1], buf[:, :, 2]
        assert _max_element_offset(q) >= 2**32
        assert _max_element_offset(k) >= 2**32
        assert _max_element_offset(v) >= 2**32

        q.copy_(qc)
        k.copy_(kc)
        v.copy_(vc)
        del qc, kc, vc
        qc = kc = vc = None
        gc.collect()
        torch.cuda.empty_cache()

        with torch.no_grad():
            out_strided = sageattn(q, k, v, tensor_layout=layout, is_causal=False, smooth_k=smooth_k)

        if smooth_k:
            torch.testing.assert_close(out_strided, out_contig, rtol=1e-2, atol=1e-2)
        else:
            torch.testing.assert_close(out_strided, out_contig, rtol=0, atol=0)
    finally:
        del qc, kc, vc, buf, q, k, v, out_contig, out_strided
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.parametrize(
    "mode",
    ["nhd_seq_stride", "nhd_batch_stride", "hnd_head_stride"],
)
def test_sageattn_and_quant_batch_head_seq_strides_exceeding_uint32(mode):
    """Low-VRAM strided views exercising batch, head, seq, LSE, sub_mean, and (on >= sm89) FP8 V > 2^32."""
    _require_cuda_and_vram(10.0)
    from sageattention import _fused, sageattn
    from sageattention.quant import per_block_int8, per_channel_fp8, per_warp_int8

    gen = torch.Generator(device="cuda").manual_seed(7)
    buf = q = k = v = qc = kc = vc = None
    out_c = lse_c = out_s = lse_s = None
    qi_c = qs_c = ki_c = ks_c = qi_s = qs_s = ki_s = ks_s = None
    qi_bc = qs_bc = ki_bc = ks_bc = qi_bs = qs_bs = ki_bs = ks_bs = None
    vf_c = vs_c = vf_s = vs_s = None
    vc_fp16 = vm = buf_fp16 = v_fp16_s = sm_c = sm_s = None
    try:
        buf_elems = 4_400_000_000
        buf = torch.empty(buf_elems, device="cuda", dtype=torch.bfloat16)

        if mode == "nhd_seq_stride":
            layout = "NHD"
            shape = (2, 128, 4, 128)
            strides = (512, 34_000_000, 128, 1)
            offsets = (0, 1024, 2048)
        elif mode == "nhd_batch_stride":
            layout = "NHD"
            shape = (2, 128, 4, 128)
            strides = (4_300_000_000, 1536, 128, 1)
            offsets = (0, 512, 1024)
        else:
            layout = "HND"
            shape = (2, 8, 128, 128)
            strides = (393_216, 620_000_000, 128, 1)
            offsets = (0, 16384, 32768)

        qc = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen)
        kc = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen)
        vc = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen)

        q = buf.as_strided(shape, strides, storage_offset=offsets[0])
        k = buf.as_strided(shape, strides, storage_offset=offsets[1])
        v = buf.as_strided(shape, strides, storage_offset=offsets[2])
        assert _max_element_offset(q) >= 2**32
        assert _max_element_offset(k) >= 2**32
        assert _max_element_offset(v) >= 2**32

        q.copy_(qc)
        k.copy_(kc)
        v.copy_(vc)

        with torch.no_grad():
            out_c, lse_c = sageattn(qc, kc, vc, tensor_layout=layout, is_causal=False, smooth_k=False, return_lse=True)
            out_s, lse_s = sageattn(q, k, v, tensor_layout=layout, is_causal=False, smooth_k=False, return_lse=True)

        torch.testing.assert_close(out_s, out_c, rtol=0, atol=0)
        torch.testing.assert_close(lse_s, lse_c, rtol=0, atol=0)

        # Verify quantizers & sub_mean directly on >2^32 strided views.
        qi_c, qs_c, ki_c, ks_c = per_warp_int8(qc, kc, km=None, tensor_layout=layout)
        qi_s, qs_s, ki_s, ks_s = per_warp_int8(q, k, km=None, tensor_layout=layout)
        torch.testing.assert_close(qi_s, qi_c, rtol=0, atol=0)
        torch.testing.assert_close(qs_s, qs_c, rtol=0, atol=0)
        torch.testing.assert_close(ki_s, ki_c, rtol=0, atol=0)
        torch.testing.assert_close(ks_s, ks_c, rtol=0, atol=0)

        qi_bc, qs_bc, ki_bc, ks_bc = per_block_int8(qc, kc, km=None, tensor_layout=layout)
        qi_bs, qs_bs, ki_bs, ks_bs = per_block_int8(q, k, km=None, tensor_layout=layout)
        torch.testing.assert_close(qi_bs, qi_bc, rtol=0, atol=0)
        torch.testing.assert_close(qs_bs, qs_bc, rtol=0, atol=0)
        torch.testing.assert_close(ki_bs, ki_bc, rtol=0, atol=0)
        torch.testing.assert_close(ks_bs, ks_bc, rtol=0, atol=0)

        # FP8 cast instructions in csrc/numeric_conversion.cuh require SM89+.
        if torch.cuda.get_device_capability() >= (8, 9):
            vf_c, vs_c, _ = per_channel_fp8(vc, tensor_layout=layout, scale_max=2.25, smooth_v=False)
            vf_s, vs_s, _ = per_channel_fp8(v, tensor_layout=layout, scale_max=2.25, smooth_v=False)
            torch.testing.assert_close(vf_s.view(torch.uint8), vf_c.view(torch.uint8), rtol=0, atol=0)
            torch.testing.assert_close(vs_s, vs_c, rtol=0, atol=0)

        seq_dim = 1 if layout == "NHD" else 2
        tlayout = 0 if layout == "NHD" else 1
        vc_fp16 = vc.to(torch.float16)
        vm = vc_fp16.mean(dim=seq_dim)
        buf_fp16 = buf.view(torch.float16)
        v_fp16_s = buf_fp16.as_strided(shape, strides, storage_offset=offsets[2])
        v_fp16_s.copy_(vc_fp16)
        sm_c = torch.empty_like(vc_fp16)
        sm_s = torch.empty_like(vc_fp16)
        _fused.sub_mean_cuda(vc_fp16, vm, sm_c, tlayout)
        _fused.sub_mean_cuda(v_fp16_s, vm, sm_s, tlayout)
        torch.testing.assert_close(sm_s, sm_c, rtol=0, atol=0)
    finally:
        del buf, q, k, v, qc, kc, vc, out_c, lse_c, out_s, lse_s
        del qi_c, qs_c, ki_c, ks_c, qi_s, qs_s, ki_s, ks_s
        del qi_bc, qs_bc, ki_bc, ks_bc, qi_bs, qs_bs, ki_bs, ks_bs
        del vf_c, vs_c, vf_s, vs_s
        del vc_fp16, vm, buf_fp16, v_fp16_s, sm_c, sm_s
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_sm89_qattn_kernel_independent_k_batch_and_lse_exceeding_uint32(layout):
    """sm89 CUDA attention kernels handle >2^32 offsets in Q, independent K (nonzero batch/head), and O, with return_lse=1 (2,048 LSE elements)."""
    _require_cuda_and_vram(12.0)
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) not in ((8, 9), (12, 0), (12, 1)):
        pytest.skip(f"sm89 FP8 kernel test requires sm89/sm120/sm121, got sm{major}{minor}")

    from sageattention import sm89_compile
    from sageattention.quant import per_channel_fp8, per_warp_int8

    gen = torch.Generator(device="cuda").manual_seed(11)
    q_bf16 = k_bf16 = v_bf16 = None
    q_i8 = q_scale = k_i8 = k_scale = v_fp8 = v_scale = None
    o_contig = lse_contig = qk_buf = q_strided = k_strided = o_qk_strided = lse_qk_strided = o_buf = o_strided = lse_strided = None
    try:
        batch_size = 2
        seq_len = 128
        num_heads = 8
        head_dim = 128
        tlayout = 0 if layout == "NHD" else 1
        shape = (batch_size, seq_len, num_heads, head_dim) if layout == "NHD" else (batch_size, num_heads, seq_len, head_dim)

        q_bf16 = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen)
        k_bf16 = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen)
        v_bf16 = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen)

        q_i8, q_scale, k_i8, k_scale = per_warp_int8(q_bf16, k_bf16, km=None, BLKQ=128, WARPQ=32, BLKK=64, tensor_layout=layout)
        v_fp8, v_scale, _ = per_channel_fp8(v_bf16, tensor_layout=layout, scale_max=2.25, smooth_v=False)
        del q_bf16, k_bf16, v_bf16
        q_bf16 = k_bf16 = v_bf16 = None
        gc.collect()
        torch.cuda.empty_cache()

        o_contig = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        sm_scale = head_dim**-0.5

        lse_contig = sm89_compile.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
            q_i8, k_i8, v_fp8, o_contig, q_scale, k_scale, v_scale, tlayout, 0, 2, sm_scale, 1
        )
        assert lse_contig.numel() == batch_size * num_heads * seq_len

        # Single int8 backing buffer holding both strided Q and independent strided K (> 2^32 via batch/head strides)
        qk_buf = torch.empty(4_400_000_000, device="cuda", dtype=torch.int8)
        if layout == "NHD":
            # Batch 1 base offset = 4,300,000,000 >= 2^32 for both Q and K
            strides = (4_300_000_000, 2048, 128, 1)
            q_off, k_off = 0, 1024
        else:
            # Head 7 base offset = 7 * 620,000,000 = 4,340,000,000 >= 2^32 for both Q and K
            strides = (262_144, 620_000_000, 128, 1)
            q_off, k_off = 0, 16384

        q_strided = qk_buf.as_strided(shape, strides, storage_offset=q_off)
        k_strided = qk_buf.as_strided(shape, strides, storage_offset=k_off)
        assert _max_element_offset(q_strided) >= 2**32
        assert _max_element_offset(k_strided) >= 2**32
        q_strided.copy_(q_i8)
        k_strided.copy_(k_i8)

        # Test strided Q & K with contiguous O first, then free qk_buf and test strided O (> 2^32)
        o_qk_strided = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        lse_qk_strided = sm89_compile.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
            q_strided, k_strided, v_fp8, o_qk_strided, q_scale, k_scale, v_scale, tlayout, 0, 2, sm_scale, 1
        )
        torch.testing.assert_close(o_qk_strided, o_contig, rtol=0, atol=0)
        torch.testing.assert_close(lse_qk_strided, lse_contig, rtol=0, atol=0)
        del qk_buf, q_strided, k_strided, o_qk_strided, lse_qk_strided
        qk_buf = q_strided = k_strided = o_qk_strided = lse_qk_strided = None
        gc.collect()
        torch.cuda.empty_cache()

        o_buf = torch.empty(4_400_000_000, device="cuda", dtype=torch.bfloat16)
        o_strided = o_buf.as_strided(shape, strides, storage_offset=0)
        assert _max_element_offset(o_strided) >= 2**32

        lse_strided = sm89_compile.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
            q_i8, k_i8, v_fp8, o_strided, q_scale, k_scale, v_scale, tlayout, 0, 2, sm_scale, 1
        )
        torch.testing.assert_close(o_strided, o_contig, rtol=0, atol=0)
        torch.testing.assert_close(lse_strided, lse_contig, rtol=0, atol=0)
    finally:
        del q_bf16, k_bf16, v_bf16, q_i8, q_scale, k_i8, k_scale, v_fp8, v_scale
        del o_contig, lse_contig, qk_buf, q_strided, k_strided, o_qk_strided, lse_qk_strided, o_buf, o_strided, lse_strided
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("seq_len", [140000, 167000, 186000])
def test_sageattn_long_seq_accuracy_vs_sdpa(head_dim, seq_len):
    """Long-sequence sageattn output matches PyTorch SDPA without silent noise corruption."""
    _require_cuda_and_vram(12.0)
    from sageattention import sageattn

    gen = torch.Generator(device="cuda").manual_seed(42)
    q = k = v = ref = out = None
    try:
        q = torch.randn(1, 8, seq_len, head_dim, device="cuda", dtype=torch.bfloat16, generator=gen)
        k = torch.randn(1, 8, seq_len, head_dim, device="cuda", dtype=torch.bfloat16, generator=gen)
        v = torch.randn(1, 8, seq_len, head_dim, device="cuda", dtype=torch.bfloat16, generator=gen)

        with torch.no_grad():
            ref = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            out = sageattn(q, k, v, tensor_layout="HND", is_causal=False)

        cos = F.cosine_similarity(out.float().reshape(-1, head_dim), ref.float().reshape(-1, head_dim), dim=-1).mean().item()
        assert cos > 0.99
    finally:
        del q, k, v, ref, out
        gc.collect()
        torch.cuda.empty_cache()
