import importlib.util

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("sageattn3") is None,
    reason="CUDA and installed sageattn3 package are required",
)


def _reference_group_mean(q: torch.Tensor):
    group_size = 128
    b, h, l, d = q.shape
    q_groups = q.reshape(b, h, l // group_size, group_size, d)
    qm_f32 = q_groups.sum(dim=3, dtype=torch.float32) / group_size
    q_out = (q_groups.to(torch.float32) - qm_f32.unsqueeze(3)).to(q.dtype).reshape_as(q)
    return q_out, qm_f32.to(q.dtype)


@pytest.mark.parametrize(
    "dtype,head_dim,contiguous",
    [
        (torch.bfloat16, 64, True),
        (torch.float16, 128, False),
    ],
)
def test_triton_group_mean_matches_reference(dtype, head_dim, contiguous):
    from sageattn3.api import triton_group_mean

    generator = torch.Generator(device="cuda").manual_seed(0)
    if contiguous:
        q = torch.randn((2, 4, 256, head_dim), device="cuda", dtype=dtype, generator=generator)
    else:
        q = torch.randn((2, 256, 4, head_dim), device="cuda", dtype=dtype, generator=generator).transpose(1, 2)

    q_out, qm = triton_group_mean(q)
    ref_q_out, ref_qm = _reference_group_mean(q)

    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(qm, ref_qm, rtol=rtol, atol=atol)
    torch.testing.assert_close(q_out, ref_q_out, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    "shape",
    [
        # Exceeds signed int32 element limit via batch stride (pid_b * stride_qb >= 2^31).
        (9, 32, 65536, 128),
        # Exceeds signed int32 element limit via head/sequence strides (pid_h * stride_qh >= 2^31).
        (1, 32, 589824, 128),
    ],
)
def test_triton_group_mean_large_tensor_int64_offsets(shape):
    from sageattn3.api import triton_group_mean

    free_bytes, _ = torch.cuda.mem_get_info()
    required_bytes = 12 * 1024**3
    if free_bytes < required_bytes:
        pytest.skip(f"Requires >= 12 GiB free CUDA memory, got {free_bytes / 1024**3:.1f} GiB")

    q = q_out = qm = None
    try:
        q = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        assert q.numel() > 2**31
        assert max((q.shape[0] - 1) * q.stride(0), (q.shape[1] - 1) * q.stride(1)) >= 2**31

        q_out, qm = triton_group_mean(q)

        # Verify both the head slice (offsets < 2^31) and tail slice (offsets >= 2^31).
        ref_q_out_head, ref_qm_head = _reference_group_mean(q[:1, :1, :256, :])
        torch.testing.assert_close(qm[:1, :1, :2, :], ref_qm_head, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(q_out[:1, :1, :256, :], ref_q_out_head, rtol=2e-2, atol=2e-2)

        ref_q_out_tail, ref_qm_tail = _reference_group_mean(q[-1:, -1:, -256:, :])
        torch.testing.assert_close(qm[-1:, -1:, -2:, :], ref_qm_tail, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(q_out[-1:, -1:, -256:, :], ref_q_out_tail, rtol=2e-2, atol=2e-2)
    finally:
        del q, q_out, qm
        torch.cuda.empty_cache()
