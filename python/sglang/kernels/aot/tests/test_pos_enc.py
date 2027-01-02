import sys

import pytest
import sgl_kernel
import torch


@pytest.mark.parametrize(
    "head_size, rot_dim",
    [
        (1, 2),
        (0, 2),
        (4, 0),
        (4, 3),
        (64, (1 << 32) + 2),
    ],
)
def test_rotary_embedding_rejects_invalid_rot_dim(head_size: int, rot_dim: int):
    """Reject invalid rot_dim or non-positive head_size before launch without mutating inputs."""
    buf_width = max(head_size * 2, 4)
    q_buf = torch.arange(1, 1 + buf_width, dtype=torch.float16, device="cuda").view(
        1, buf_width
    )
    k_buf = q_buf + 10.0
    q_expected = q_buf.clone()
    k_expected = k_buf.clone()
    positions = torch.zeros(1, dtype=torch.int64, device="cuda")
    cos_sin_cache = (
        torch.ones(1, 1, dtype=torch.float16, device="cuda").expand(1, rot_dim)
        if rot_dim > 64
        else torch.ones(1, rot_dim, dtype=torch.float16, device="cuda")
    )

    with pytest.raises(RuntimeError, match="must be positive, even, <= head_size"):
        sgl_kernel.rotary_embedding(
            positions,
            q_buf[:, :head_size],
            k_buf[:, :head_size],
            head_size,
            cos_sin_cache,
            True,
        )

    torch.cuda.synchronize()
    assert torch.equal(q_buf, q_expected)
    assert torch.equal(k_buf, k_expected)


@pytest.mark.parametrize(
    "head_size, rot_dim, is_neox, dtype",
    [
        (64, 64, True, torch.float16),
        (64, 32, False, torch.bfloat16),
    ],
)
def test_rotary_embedding_valid_full_and_partial_rot_dim(
    head_size: int, rot_dim: int, is_neox: bool, dtype: torch.dtype
):
    """Valid rot_dim <= head_size rotates [:rot_dim] and leaves the unrotated tail intact."""
    positions = torch.zeros(2, dtype=torch.int64, device="cuda")
    q = torch.arange(2 * 2 * head_size, dtype=dtype, device="cuda").view(
        2, 2, head_size
    )
    k = (q[:, :1, :] + 1.0).contiguous()
    q_orig, k_orig = q.clone(), k.clone()

    cos_sin_cache = torch.empty(1, rot_dim, dtype=dtype, device="cuda")
    cos_sin_cache[:, : rot_dim // 2] = 0.0
    cos_sin_cache[:, rot_dim // 2 :] = 1.0

    sgl_kernel.rotary_embedding(positions, q, k, head_size, cos_sin_cache, is_neox)
    torch.cuda.synchronize()

    for out, orig in [(q, q_orig), (k, k_orig)]:
        if is_neox:
            half = rot_dim // 2
            expected_rot = torch.cat(
                (-orig[..., half:rot_dim], orig[..., :half]), dim=-1
            )
        else:
            expected_rot = torch.stack(
                (-orig[..., 1:rot_dim:2], orig[..., 0:rot_dim:2]), dim=-1
            ).flatten(-2)
        assert torch.equal(out[..., :rot_dim], expected_rot)
        assert torch.equal(out[..., rot_dim:], orig[..., rot_dim:])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
