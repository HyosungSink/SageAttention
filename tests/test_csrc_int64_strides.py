import pytest
import torch


def _cuda_total_gib():
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / (1024**3)


def _cuda_arch():
    if not torch.cuda.is_available():
        return (0, 0)
    return torch.cuda.get_device_capability(0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or _cuda_total_gib() < 24.0,
    reason="Requires CUDA GPU with >= 24 GiB VRAM for L=200,000 fused-QKV test",
)
def test_fused_qkv_strided_quantizers_exceed_uint32():
    from sageattention import _fused
    from sageattention.quant import per_block_int8, per_warp_int8

    seq, heads, dim = 200000, 56, 128
    torch.manual_seed(0)
    buf = torch.randn((1, seq, 3, heads, dim), dtype=torch.bfloat16, device="cuda")
    q_nhd, k_nhd, v_nhd = buf[:, :, 0], buf[:, :, 1], buf[:, :, 2]
    assert (seq - 1) * q_nhd.stride(1) + (heads - 1) * q_nhd.stride(2) + (dim - 1) > 2**32

    q_nhd_c = q_nhd.contiguous()
    k_nhd_c = k_nhd.contiguous()
    v_nhd_c = v_nhd.contiguous()

    # 1. transpose_pad_permute_cuda (NHD and HND)
    padded = (seq + 63) // 64 * 64
    out_s = torch.empty((1, dim, heads, padded), dtype=torch.bfloat16, device="cuda")
    out_c = torch.empty_like(out_s)
    _fused.transpose_pad_permute_cuda(v_nhd, out_s, 0)
    _fused.transpose_pad_permute_cuda(v_nhd_c, out_c, 0)
    torch.cuda.synchronize()
    assert torch.equal(out_s, out_c)
    del out_s, out_c

    v_hnd = v_nhd.transpose(1, 2)
    v_hnd_c = v_hnd.contiguous()
    out_s = torch.empty((1, heads, dim, padded), dtype=torch.bfloat16, device="cuda")
    out_c = torch.empty_like(out_s)
    _fused.transpose_pad_permute_cuda(v_hnd, out_s, 1)
    _fused.transpose_pad_permute_cuda(v_hnd_c, out_c, 1)
    torch.cuda.synchronize()
    assert torch.equal(out_s, out_c)
    del out_s, out_c, v_hnd, v_hnd_c

    # 2. per_warp_int8 (quant_per_warp_int8_cuda + quant_per_block_int8_cuda)
    qs_i8, qs_sc, ks_i8, ks_sc = per_warp_int8(q_nhd, k_nhd, tensor_layout="NHD")
    qc_i8, qc_sc, kc_i8, kc_sc = per_warp_int8(q_nhd_c, k_nhd_c, tensor_layout="NHD")
    torch.cuda.synchronize()
    assert torch.equal(qs_i8, qc_i8)
    assert torch.equal(qs_sc, qc_sc)
    assert torch.equal(ks_i8, kc_i8)
    assert torch.equal(ks_sc, kc_sc)
    del qs_i8, qs_sc, ks_i8, ks_sc, qc_i8, qc_sc, kc_i8, kc_sc

    # 3. per_block_int8 with sm_scale + fuse_sub_mean (using shared km)
    km = k_nhd_c.mean(dim=1, keepdim=True)
    qs_i8, qs_sc, ks_i8, ks_sc = per_block_int8(q_nhd, k_nhd, km=km, tensor_layout="NHD")
    qc_i8, qc_sc, kc_i8, kc_sc = per_block_int8(q_nhd_c, k_nhd_c, km=km, tensor_layout="NHD")
    torch.cuda.synchronize()
    assert torch.equal(qs_i8, qc_i8)
    assert torch.equal(qs_sc, qc_sc)
    assert torch.equal(ks_i8, kc_i8)
    assert torch.equal(ks_sc, kc_sc)
    del qs_i8, qs_sc, ks_i8, ks_sc, qc_i8, qc_sc, kc_i8, kc_sc, km

    # 4. sub_mean_cuda
    vm = v_nhd_c.mean(dim=1)
    vs_sm = torch.empty(v_nhd.shape, dtype=torch.float16, device="cuda")
    vc_sm = torch.empty_like(vs_sm)
    _fused.sub_mean_cuda(v_nhd, vm, vs_sm, 0)
    _fused.sub_mean_cuda(v_nhd_c, vm, vc_sm, 0)
    torch.cuda.synchronize()
    assert torch.equal(vs_sm, vc_sm)
    del vm, vs_sm, vc_sm, buf, q_nhd, k_nhd, v_nhd, q_nhd_c, k_nhd_c, v_nhd_c
    torch.cuda.empty_cache()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or _cuda_total_gib() < 24.0
    or _cuda_arch() not in {(8, 9), (12, 0), (12, 1)},
    reason="Requires SM89/SM120/SM121 CUDA GPU with >= 24 GiB VRAM",
)
@pytest.mark.parametrize("tensor_layout", ["NHD", "HND"])
def test_fused_qkv_strided_sageattn_exceed_uint32(tensor_layout):
    from sageattention import sageattn

    seq, heads, dim = 200000, 56, 128
    torch.manual_seed(0)
    buf = torch.randn((1, seq, 3, heads, dim), dtype=torch.bfloat16, device="cuda")
    q_s, k_s, v_s = buf[:, :, 0], buf[:, :, 1], buf[:, :, 2]
    if tensor_layout == "HND":
        q_s, k_s, v_s = q_s.transpose(1, 2), k_s.transpose(1, 2), v_s.transpose(1, 2)
        q_short_s = q_s[:, :, :256]
        k_short_s = k_s[:, :, :256]
        v_short_s = v_s[:, :, :256]
    else:
        q_short_s = q_s[:, :256]
        k_short_s = k_s[:, :256]
        v_short_s = v_s[:, :256]

    q_c, k_c, v_c = q_s.contiguous(), k_s.contiguous(), v_s.contiguous()
    if tensor_layout == "HND":
        q_short_c, k_short_c, v_short_c = q_c[:, :, :256], k_c[:, :, :256], v_c[:, :, :256]
    else:
        q_short_c, k_short_c, v_short_c = q_c[:, :256], k_c[:, :256], v_c[:, :256]

    # Long strided K/V (tests K quantizer + V transpose_pad_permute + attention)
    o_s = sageattn(q_short_s, k_s, v_s, tensor_layout=tensor_layout, smooth_k=False)
    o_c = sageattn(q_short_c, k_c, v_c, tensor_layout=tensor_layout, smooth_k=False)
    torch.cuda.synchronize()
    assert torch.equal(o_s, o_c)
    del o_s, o_c

    # Long strided Q (tests Q quantizer + O write)
    o_s = sageattn(q_s, k_short_s, v_short_s, tensor_layout=tensor_layout, smooth_k=False)
    o_c = sageattn(q_c, k_short_c, v_short_c, tensor_layout=tensor_layout, smooth_k=False)
    torch.cuda.synchronize()
    assert torch.equal(o_s, o_c)
    del o_s, o_c, buf, q_s, k_s, v_s, q_c, k_c, v_c
    torch.cuda.empty_cache()


@pytest.mark.skipif(
    not torch.cuda.is_available() or _cuda_total_gib() < 40.0 or _cuda_arch() < (8, 0),
    reason="Requires SM80+ CUDA GPU with >= 40 GiB VRAM for >2^32 contiguous multi-batch test",
)
def test_contiguous_multibatch_exceeds_int32_and_uint32():
    from sageattention import _fused, sm80_compile

    # Per-batch element count = 64 * 262144 * 128 = 2^31 (overflows host int32);
    # batch index 2 starts at element 2^32 (wraps to 0 in device uint32).
    batch, heads, seq, dim = 3, 64, 262144, 128
    short_seq = 128

    # 1. QuantInt8Kernel (quant_per_warp_int8_cuda)
    q_big = torch.empty((batch, heads, seq, dim), dtype=torch.bfloat16, device="cuda")
    for b in range(batch):
        q_big[b].fill_(float(b + 1))
    q_i8 = torch.zeros((batch, heads, seq, dim), dtype=torch.int8, device="cuda")
    q_sc = torch.zeros((batch, heads, (seq // 128) * 4), dtype=torch.float32, device="cuda")
    _fused.quant_per_warp_int8_cuda(q_big, q_i8, q_sc, 128, 32, 1)
    torch.cuda.synchronize()
    for b in range(batch):
        assert torch.allclose(q_sc[b, 0, 0], torch.tensor((b + 1) / 127.0, device="cuda"), atol=1e-5)
        assert int(q_i8[b, 0, 0, 0].item()) == 127
        assert int(q_i8[b, -1, -1, -1].item()) == 127
    del q_big, q_i8, q_sc
    torch.cuda.empty_cache()

    # 2. MeanScaleKernel (scale_fuse_quant_cuda and mean_scale_fuse_quant_cuda)
    v_tp = torch.empty((batch, heads, dim, seq), dtype=torch.bfloat16, device="cuda")
    for b in range(batch):
        v_tp[b].fill_(float(b + 1))
    v_fp8 = torch.zeros((batch, heads, dim, seq), dtype=torch.float8_e4m3fn, device="cuda")
    v_sc = torch.zeros((batch, heads, dim), dtype=torch.float32, device="cuda")
    _fused.scale_fuse_quant_cuda(v_tp, v_fp8, v_sc, seq, 2.25, 1)
    torch.cuda.synchronize()
    for b in range(batch):
        assert torch.allclose(v_sc[b, 0, 0], torch.tensor((b + 1) / 2.25, device="cuda"), atol=1e-5)
        assert torch.allclose(v_fp8[b, 0, 0, 0].float(), torch.tensor(2.25, device="cuda"), atol=0.25)
        assert torch.allclose(v_fp8[b, -1, -1, -1].float(), torch.tensor(2.25, device="cuda"), atol=0.25)

    v_mean = torch.zeros((batch, heads, dim), dtype=torch.float32, device="cuda")
    _fused.mean_scale_fuse_quant_cuda(v_tp, v_fp8, v_mean, v_sc, seq, 2.25, 1)
    torch.cuda.synchronize()
    for b in range(batch):
        assert torch.allclose(v_mean[b, 0, 0], torch.tensor(float(b + 1), device="cuda"), atol=1e-3)
    del v_tp, v_fp8, v_sc, v_mean
    torch.cuda.empty_cache()

    # 3. SM80 attention kernel (Q/O/Lse > 2^32 AND K/V > 2^32)
    q_i8 = torch.ones((batch, heads, seq, dim), dtype=torch.int8, device="cuda")
    q_sc = torch.ones((batch, heads, (seq // 128) * 4), dtype=torch.float32, device="cuda")
    k_i8 = torch.ones((batch, heads, short_seq, dim), dtype=torch.int8, device="cuda")
    k_sc = torch.ones((batch, heads, short_seq // 64), dtype=torch.float32, device="cuda")
    v_f16 = torch.empty((batch, heads, short_seq, dim), dtype=torch.float16, device="cuda")
    for b in range(batch):
        v_f16[b].fill_(float(b + 1))
    o_big = torch.zeros((batch, heads, seq, dim), dtype=torch.bfloat16, device="cuda")
    lse = sm80_compile.qk_int8_sv_f16_accum_f32_attn(
        q_i8, k_i8, v_f16, o_big, q_sc, k_sc, 1, 0, 2, dim**-0.5, 1
    )
    torch.cuda.synchronize()
    for b in range(batch):
        assert o_big[b, 0, 0, 0].item() == pytest.approx(float(b + 1), rel=1e-2)
        assert o_big[b, -1, -1, -1].item() == pytest.approx(float(b + 1), rel=1e-2)
    assert torch.isfinite(lse).all()
    del q_i8, q_sc, k_i8, k_sc, v_f16, o_big, lse
    torch.cuda.empty_cache()

    q_i8 = torch.ones((batch, heads, short_seq, dim), dtype=torch.int8, device="cuda")
    q_sc = torch.ones((batch, heads, (short_seq // 128) * 4), dtype=torch.float32, device="cuda")
    k_i8 = torch.ones((batch, heads, seq, dim), dtype=torch.int8, device="cuda")
    k_sc = torch.ones((batch, heads, seq // 64), dtype=torch.float32, device="cuda")
    v_f16 = torch.empty((batch, heads, seq, dim), dtype=torch.float16, device="cuda")
    for b in range(batch):
        v_f16[b].fill_(float(b + 1))
    o_short = torch.zeros((batch, heads, short_seq, dim), dtype=torch.bfloat16, device="cuda")
    sm80_compile.qk_int8_sv_f16_accum_f32_attn(
        q_i8, k_i8, v_f16, o_short, q_sc, k_sc, 1, 0, 2, dim**-0.5, 0
    )
    torch.cuda.synchronize()
    for b in range(batch):
        assert o_short[b, 0, 0, 0].item() == pytest.approx(float(b + 1), rel=1e-2)
    del q_i8, q_sc, k_i8, k_sc, v_f16, o_short
    torch.cuda.empty_cache()

    # 4. SM89 attention kernel (Q/O/Lse > 2^32 AND K/V > 2^32)
    if _cuda_arch() >= (8, 9):
        from sageattention import sm89_compile

        q_i8 = torch.ones((batch, heads, seq, dim), dtype=torch.int8, device="cuda")
        q_sc = torch.ones((batch, heads, (seq // 128) * 4), dtype=torch.float32, device="cuda")
        k_i8 = torch.ones((batch, heads, short_seq, dim), dtype=torch.int8, device="cuda")
        k_sc = torch.ones((batch, heads, short_seq // 64), dtype=torch.float32, device="cuda")
        v_f8 = torch.ones((batch, heads, dim, short_seq), dtype=torch.float8_e4m3fn, device="cuda")
        v_sc = (
            torch.tensor([1.0, 2.0, 3.0], device="cuda")
            .view(batch, 1, 1)
            .expand(batch, heads, dim)
            .contiguous()
        )
        o_big = torch.zeros((batch, heads, seq, dim), dtype=torch.bfloat16, device="cuda")
        lse = sm89_compile.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
            q_i8, k_i8, v_f8, o_big, q_sc, k_sc, v_sc, 1, 0, 2, dim**-0.5, 1
        )
        torch.cuda.synchronize()
        for b in range(batch):
            assert o_big[b, 0, 0, 0].item() == pytest.approx(float(b + 1), rel=1e-2)
            assert o_big[b, -1, -1, -1].item() == pytest.approx(float(b + 1), rel=1e-2)
        assert torch.isfinite(lse).all()
        del q_i8, q_sc, k_i8, k_sc, v_f8, v_sc, o_big, lse
        torch.cuda.empty_cache()

        q_i8 = torch.ones((batch, heads, short_seq, dim), dtype=torch.int8, device="cuda")
        q_sc = torch.ones((batch, heads, (short_seq // 128) * 4), dtype=torch.float32, device="cuda")
        k_i8 = torch.ones((batch, heads, seq, dim), dtype=torch.int8, device="cuda")
        k_sc = torch.ones((batch, heads, seq // 64), dtype=torch.float32, device="cuda")
        v_vals = [0.5, 1.0, 1.5]
        v_f8 = torch.empty((batch, heads, dim, seq), dtype=torch.float8_e4m3fn, device="cuda")
        for b, val in enumerate(v_vals):
            v_f8[b].fill_(val)
        v_sc = torch.ones((batch, heads, dim), dtype=torch.float32, device="cuda")
        o_short = torch.zeros((batch, heads, short_seq, dim), dtype=torch.bfloat16, device="cuda")
        sm89_compile.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
            q_i8, k_i8, v_f8, o_short, q_sc, k_sc, v_sc, 1, 0, 2, dim**-0.5, 0
        )
        torch.cuda.synchronize()
        for b, val in enumerate(v_vals):
            assert o_short[b, 0, 0, 0].item() == pytest.approx(val, rel=1e-2)
        del q_i8, q_sc, k_i8, k_sc, v_f8, v_sc, o_short
        torch.cuda.empty_cache()
