import gc
from typing import Tuple

import pytest
import torch

SUPPORTED_BLACKWELL_CAPS = {(10, 0), (12, 0), (12, 1)}
GROUP_SIZE = 128
INT32_MAX = (1 << 31) - 1

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in SUPPORTED_BLACKWELL_CAPS,
    reason="sageattn3 requires a supported Blackwell CUDA GPU (SM100/SM120/SM121)",
)


@pytest.fixture
def _cleanup_cuda_memory():
    yield
    gc.collect()
    torch.cuda.empty_cache()


def _require_free_cuda_bytes(min_bytes: int) -> None:
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < min_bytes:
        gc.collect()
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < min_bytes:
        pytest.skip(f"Need >= {min_bytes / 1024**3:.1f} GiB free VRAM, got {free_bytes / 1024**3:.1f} GiB")


def _make_exact_block(
    device: torch.device, base: int, head_dim: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build an exact BF16 [GROUP_SIZE, D] block with closed-form mean and residual."""
    rows = torch.arange(GROUP_SIZE, device=device, dtype=torch.float32)
    half = GROUP_SIZE // 2
    row_delta = torch.where(rows < half, rows - half, rows - (half - 1))
    col_mean = base + torch.arange(head_dim, device=device, dtype=torch.float32)
    block = (col_mean[None, :] + row_delta[:, None]).to(torch.bfloat16)
    expected_qo = row_delta[:, None].expand(GROUP_SIZE, head_dim).to(torch.bfloat16)
    return block, expected_qo, col_mean.to(torch.bfloat16)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_triton_group_mean_matches_reference(dtype, head_dim):
    from sageattn3.api import triton_group_mean

    B, H, L = 2, 8, 512
    gen = torch.Generator(device="cuda").manual_seed(42)
    q = torch.randn((B, H, L, head_dim), device="cuda", dtype=dtype, generator=gen)

    q_out, qm = triton_group_mean(q)
    torch.cuda.synchronize()

    q_f32 = q.to(torch.float32).view(B, H, L // GROUP_SIZE, GROUP_SIZE, head_dim)
    qm_ref_f32 = q_f32.mean(dim=3)
    q_out_ref = (q_f32 - qm_ref_f32.unsqueeze(3)).view(B, H, L, head_dim).to(dtype)

    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(qm, qm_ref_f32.to(dtype), rtol=tol, atol=tol)
    torch.testing.assert_close(q_out, q_out_ref, rtol=tol, atol=tol)


@pytest.mark.usefixtures("_cleanup_cuda_memory")
def test_group_mean_int64_batch_offset_overflow():
    """Verify pid_b * stride_qb > INT32_MAX produces exact outputs above the 2^31 boundary."""
    from sageattn3.api import triton_group_mean

    _require_free_cuda_bytes(11 * 1024**3)
    B, H, L, D = 9, 32, 65536, 128
    assert (B - 1) * (H * L * D) > INT32_MAX

    q = torch.empty((B, H, L, D), dtype=torch.bfloat16, device="cuda")
    for b in range(B):
        q[b].fill_(float(b + 1))

    checks = [
        (0, 0, 0, _make_exact_block(q.device, base=4, head_dim=D)),
        (8, 0, 0, _make_exact_block(q.device, base=20, head_dim=D)),
        (8, H - 1, L // GROUP_SIZE - 1, _make_exact_block(q.device, base=36, head_dim=D)),
    ]
    for b, h, g, (block, _, _) in checks:
        q[b, h, g * GROUP_SIZE : (g + 1) * GROUP_SIZE, :] = block

    q_out, qm = triton_group_mean(q)
    torch.cuda.synchronize()

    for b, h, g, (_, expected_qo, expected_qm) in checks:
        torch.testing.assert_close(qm[b, h, g], expected_qm, rtol=0, atol=0)
        torch.testing.assert_close(q_out[b, h, g * GROUP_SIZE : (g + 1) * GROUP_SIZE], expected_qo, rtol=0, atol=0)

    const_qm = torch.full((D,), 9.0, dtype=torch.bfloat16, device="cuda")
    const_qo = torch.zeros((GROUP_SIZE, D), dtype=torch.bfloat16, device="cuda")
    torch.testing.assert_close(qm[8, 1, 0], const_qm, rtol=0, atol=0)
    torch.testing.assert_close(q_out[8, 1, :GROUP_SIZE], const_qo, rtol=0, atol=0)


@pytest.mark.usefixtures("_cleanup_cuda_memory")
@pytest.mark.parametrize("case", ["head", "seq_nhd"])
def test_group_mean_int64_head_and_seq_offset_overflow(case):
    """Verify pid_h * stride_qh and offsets * stride_ql above INT32_MAX."""
    from sageattn3.api import triton_group_mean

    _require_free_cuda_bytes(10 * 1024**3)
    B, H, L, D = 1, 33, 524288, 128

    if case == "head":
        q = torch.ones((B, H, L, D), dtype=torch.bfloat16, device="cuda")
        assert (H - 1) * q.stride(1) > INT32_MAX
        target_h, base = H - 1, 12
    else:
        q = torch.ones((B, L, H, D), dtype=torch.bfloat16, device="cuda").transpose(1, 2)
        assert (L - 1) * q.stride(2) > INT32_MAX
        target_h, base = 0, 28

    block, expected_qo, expected_qm = _make_exact_block(q.device, base=base, head_dim=D)
    q[0, target_h, -GROUP_SIZE:, :] = block

    q_out, qm = triton_group_mean(q)
    torch.cuda.synchronize()

    torch.testing.assert_close(qm[0, target_h, -1], expected_qm, rtol=0, atol=0)
    torch.testing.assert_close(q_out[0, target_h, -GROUP_SIZE:], expected_qo, rtol=0, atol=0)
