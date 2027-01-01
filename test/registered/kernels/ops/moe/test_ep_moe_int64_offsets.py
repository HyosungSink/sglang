"""MoE Triton kernels must use 64-bit pointer offsets past 2^31 - 1 elements.

Large batches, high expert counts, and tall scale buffers push linear and
strided element offsets past signed int32 range (2^31 - 1). Each kernel must
preserve normal-shape parity, compile cleanly across runtime branches, and
produce exact head/tail outputs without CUDA illegal memory accesses or silent
loop wrap-around when total elements or scale strides exceed 2^31 - 1.
"""

import gc
import sys

import pytest
import torch
import triton

from sglang.kernels.ops.moe.ep_moe_kernels import (
    _fp8_quant_expert_rows_kernel,
    _fwd_kernel_ep_scatter_2_optimal_sail,
    deepep_permute_triton_kernel,
    deepep_post_reorder_triton_kernel,
    expand_to_masked_slab,
    fused_moe_dispatch_index,
    masked_slab_to_expand,
    relu2_masked_post_quant,
    silu_and_mul_masked_post_per_tensor_quant_fwd,
    silu_and_mul_masked_post_quant_fwd,
    silu_mul_dynamic_scale_triton_kernel_for_cutlass_moe,
    silu_mul_dynamic_tensorwise_quant_for_cutlass_moe,
    silu_mul_static_tensorwise_quant_for_cutlass_moe,
    silu_mul_static_tensorwise_quant_triton_kernel_for_cutlass_moe,
    tma_align_input_scale,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA required",
)

_FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def _require_free_vram(required_bytes: int) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    free_bytes = torch.cuda.mem_get_info()[0]
    if free_bytes < required_bytes + (512 << 20):
        pytest.skip(
            f"Needs ~{required_bytes / (1 << 30):.1f} GiB free VRAM; "
            f"only {free_bytes / (1 << 30):.1f} GiB available"
        )


def _silu_mul_ref(x: torch.Tensor) -> torch.Tensor:
    gate, up = x.chunk(2, dim=-1)
    gate_f = gate.float()
    return (gate_f * torch.sigmoid(gate_f)) * up.float()


def _unpack_ue8m0_scales(packed: torch.Tensor) -> torch.Tensor:
    num_experts, groups_per_word, max_m = packed.shape
    bytes_u8 = packed.view(torch.uint8).view(num_experts, groups_per_word, max_m, 4)
    exponents = bytes_u8.permute(0, 2, 1, 3).reshape(
        num_experts, max_m, groups_per_word * 4
    )
    return torch.exp2(exponents.float() - 127.0)


def test_cutlass_silu_mul_quant_normal_parity():
    torch.manual_seed(0)
    num_tokens, hidden = 128, 512
    x = torch.randn((num_tokens, 2 * hidden), dtype=torch.bfloat16, device="cuda")
    out_dyn = torch.empty(
        (num_tokens, hidden), dtype=torch.float8_e4m3fn, device="cuda"
    )
    scale_dyn = torch.empty((1,), dtype=torch.float32, device="cuda")
    nt = torch.tensor([num_tokens], dtype=torch.int32, device="cuda")

    silu_mul_dynamic_tensorwise_quant_for_cutlass_moe(
        x, out_dyn, scale_dyn, nt, num_tokens, hidden
    )

    ref = _silu_mul_ref(x)
    ref_scale = max(ref.abs().max().item(), 1e-10) / _FP8_MAX
    torch.testing.assert_close(
        scale_dyn, torch.tensor([ref_scale], device="cuda"), rtol=1e-3, atol=1e-6
    )
    ref_q = (ref / ref_scale).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    torch.testing.assert_close(out_dyn.float(), ref_q.float(), rtol=0.1, atol=0.1)

    out_static = torch.empty_like(out_dyn)
    static_scale = torch.tensor([2.0], dtype=torch.float32, device="cuda")
    silu_mul_static_tensorwise_quant_for_cutlass_moe(
        x, out_static, static_scale, nt, num_tokens, hidden
    )
    ref_static = (ref / 2.0).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    torch.testing.assert_close(
        out_static.float(), ref_static.float(), rtol=0.1, atol=0.1
    )


def test_masked_silu_mul_and_relu2_normal_parity():
    torch.manual_seed(1)
    num_experts, max_m, hidden, group_size = 4, 16, 512, 128
    masked_m = torch.tensor([3, 0, 12, 5], dtype=torch.int32, device="cuda")

    # Per-tensor quant
    x = torch.randn(
        (num_experts, max_m, 2 * hidden), dtype=torch.bfloat16, device="cuda"
    )
    out = torch.zeros(
        (num_experts, max_m, hidden), dtype=torch.float8_e4m3fn, device="cuda"
    )
    scale = torch.tensor([2.0], dtype=torch.float32, device="cuda")
    silu_and_mul_masked_post_per_tensor_quant_fwd(x, out, masked_m, scale)
    for e, valid in enumerate(masked_m.tolist()):
        if valid == 0:
            continue
        gate, up = x[e, :valid].chunk(2, dim=-1)
        g = gate.float()
        g = (g * torch.sigmoid(g)).to(torch.bfloat16).float()
        ref = (
            ((g * up.float()) / 2.0).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
        )
        torch.testing.assert_close(out[e, :valid].float(), ref.float(), rtol=0, atol=0)

    # Packed UE8M0 group quant: verify valid rows/scales AND untouched padding sentinels.
    out_g = torch.full(
        (num_experts, max_m, hidden), 0x7F, dtype=torch.uint8, device="cuda"
    ).view(torch.float8_e4m3fn)
    num_groups = hidden // group_size
    out_scale_packed = torch.full(
        (num_experts, num_groups // 4, max_m), -1, dtype=torch.int32, device="cuda"
    )
    silu_and_mul_masked_post_quant_fwd(
        x,
        out_g,
        out_scale_packed,
        group_size,
        masked_m,
        scale_ue8m0=True,
        num_real_tokens=int(masked_m.sum().item()),
        topk=1,
    )
    unpacked_scales = _unpack_ue8m0_scales(out_scale_packed)
    raw_out_g = out_g.view(torch.uint8)
    for e, valid in enumerate(masked_m.tolist()):
        assert bool((raw_out_g[e, valid:] == 0x7F).all())
        assert bool((out_scale_packed[e, :, valid:] == -1).all())
        if valid == 0:
            continue
        gate, up = x[e, :valid].chunk(2, dim=-1)
        g = gate.float()
        g = (g * torch.sigmoid(g)).to(torch.bfloat16).float()
        act = g * up.float()
        grp_absmax = act.abs().view(valid, num_groups, group_size).amax(dim=-1)
        grp_absmax = grp_absmax.clamp(min=1e-10)
        exp_scale = torch.exp2(torch.ceil(torch.log2(grp_absmax / _FP8_MAX)))
        torch.testing.assert_close(
            unpacked_scales[e, :valid], exp_scale, rtol=0, atol=0
        )
        dequant = out_g[e, :valid].float() * unpacked_scales[
            e, :valid
        ].repeat_interleave(group_size, dim=-1)
        err_bound = (
            unpacked_scales[e, :valid].repeat_interleave(group_size, dim=-1) * 32.0
        )
        assert bool(((dequant - act).abs() <= err_bound).all())

    # ReLU2 masked post quant: verify independent reference scales, quantized
    # values, and untouched sentinel preservation on masked output/scale slots.
    rx = torch.randn((num_experts, max_m, hidden), dtype=torch.bfloat16, device="cuda")
    rout, rsc = relu2_masked_post_quant(
        rx,
        masked_m=masked_m,
        group_size=group_size,
        scale_tma_aligned=False,
        scale_ue8m0=False,
    )
    assert rout.shape == (num_experts, max_m, hidden)
    assert rsc.shape == (num_experts, max_m, num_groups)
    for e, valid in enumerate(masked_m.tolist()):
        if valid == 0:
            continue
        r = torch.relu(rx[e, :valid].float())
        r_ref = (r * r).to(torch.bfloat16).float()
        amax = (
            r_ref.abs()
            .view(valid, num_groups, group_size)
            .amax(dim=-1)
            .clamp(min=1e-10)
        )
        b = ((_FP8_MAX / amax).view(torch.int32) >> 23) << 23
        mul = b.view(torch.float32)
        ref_scale = 1.0 / mul
        ref_q = (
            (r_ref.view(valid, num_groups, group_size) * mul.unsqueeze(-1))
            .clamp(-_FP8_MAX, _FP8_MAX)
            .view(valid, hidden)
            .to(torch.float8_e4m3fn)
        )
        torch.testing.assert_close(rsc[e, :valid], ref_scale, rtol=0, atol=0)
        torch.testing.assert_close(
            rout[e, :valid].float(), ref_q.float(), rtol=0, atol=0
        )

    # Sentinel preservation on masked rows for both FP32 and packed UE8M0 scales.
    for ue8m0 in (False, True):
        out_s = torch.full(
            (num_experts, max_m, hidden), 0x7F, dtype=torch.uint8, device="cuda"
        ).view(torch.float8_e4m3fn)
        if ue8m0:
            sc_s = torch.full(
                (num_experts, max_m, num_groups // 4),
                -1,
                dtype=torch.int32,
                device="cuda",
            )
            bn = max(4, 512 // group_size) * group_size
        else:
            sc_s = torch.full(
                (num_experts, max_m, num_groups),
                -1.0,
                dtype=torch.float32,
                device="cuda",
            )
            bn = hidden
        _fp8_quant_expert_rows_kernel[(triton.cdiv(hidden, bn), 32, num_experts)](
            rx,
            rx.stride(0),
            rx.stride(1),
            out_s,
            out_s.stride(0),
            out_s.stride(1),
            sc_s,
            sc_s.stride(0),
            sc_s.stride(1),
            sc_s.stride(2),
            masked_m,
            hidden,
            _FP8_MAX,
            group_size,
            bn,
            2,
            ue8m0,
            num_warps=4,
        )
        raw_out_s = out_s.view(torch.uint8)
        for e, valid in enumerate(masked_m.tolist()):
            assert bool((raw_out_s[e, valid:] == 0x7F).all())
            if ue8m0:
                assert bool((sc_s[e, valid:] == -1).all())
            else:
                assert bool((sc_s[e, valid:] == -1.0).all())
            if valid > 0 and not ue8m0:
                torch.testing.assert_close(
                    sc_s[e, :valid], rsc[e, :valid], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    out_s[e, :valid].float(), rout[e, :valid].float(), rtol=0, atol=0
                )


def test_ep_scatter_2_optimal_sail_strided_scales():
    num_tokens, topk, hidden, scale_hidden = 16, 2, 128, 4
    total_dst = num_tokens * topk
    for is_block_wise in (True, False):
        recv_x = torch.randn(
            (num_tokens, hidden),
            dtype=torch.float8_e4m3fn.to(torch.float8_e4m3fn)
            if False
            else torch.bfloat16,
            device="cuda",
        ).to(torch.float8_e4m3fn)
        recv_topk = torch.tensor(
            [[t % 4, (t + 1) % 4] for t in range(num_tokens)],
            dtype=torch.int32,
            device="cuda",
        )
        expert_start_loc = torch.tensor(
            [0, 8, 16, 24], dtype=torch.int32, device="cuda"
        )
        output_tensor = torch.empty(
            (total_dst, hidden), dtype=torch.float8_e4m3fn, device="cuda"
        )
        output_index = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")
        if is_block_wise:
            # Column-major scale layout so stride(1) != 1 on both input and output.
            recv_x_scale = (
                torch.arange(
                    num_tokens * scale_hidden, dtype=torch.float32, device="cuda"
                )
                .view(scale_hidden, num_tokens)
                .t()
            )
            assert recv_x_scale.stride(1) == num_tokens
            output_tensor_scale = torch.empty(
                (scale_hidden, total_dst), dtype=torch.float32, device="cuda"
            ).t()
            assert output_tensor_scale.stride(1) == total_dst
        else:
            recv_x_scale = torch.arange(
                num_tokens, dtype=torch.float32, device="cuda"
            ).unsqueeze(1)
            output_tensor_scale = torch.empty(
                (total_dst, 1), dtype=torch.float32, device="cuda"
            )

        _fwd_kernel_ep_scatter_2_optimal_sail[(num_tokens,)](
            num_tokens,
            expert_start_loc,
            recv_x,
            recv_x.stride(0),
            recv_x.stride(1),
            recv_x_scale,
            recv_x_scale.stride(0),
            recv_x_scale.stride(1),
            recv_topk,
            recv_topk.stride(0),
            recv_topk.stride(1),
            output_tensor,
            output_tensor.stride(0),
            output_tensor.stride(1),
            output_tensor_scale,
            output_tensor_scale.stride(0),
            output_tensor_scale.stride(1),
            output_index,
            output_index.stride(0),
            output_index.stride(1),
            with_scale=True,
            topk_num=topk,
            HIDDEN_SIZE=hidden,
            SCALE_HIDDEN_SIZE=scale_hidden if is_block_wise else 1,
            BLOCK_SIZE=triton.next_power_of_2(topk),
            COPY_SIZE=64,
            num_stages=2,
            num_warps=4,
            is_block_wise=is_block_wise,
        )
        torch.cuda.synchronize()
        for t in range(num_tokens):
            for s in range(topk):
                dst = output_index[t, s].item()
                torch.testing.assert_close(
                    output_tensor[dst].float(), recv_x[t].float()
                )
                if is_block_wise:
                    torch.testing.assert_close(
                        output_tensor_scale[dst], recv_x_scale[t]
                    )
                else:
                    torch.testing.assert_close(
                        output_tensor_scale[dst, 0], recv_x_scale[t, 0]
                    )


def test_cutlass_static_quant_past_int32():
    num_tokens, hidden = 262_145, 4096
    # x (bf16, 2*H) + out (fp8, H)
    _require_free_vram(num_tokens * hidden * 5)
    x = out = scale = nt = None
    try:
        x = torch.ones((num_tokens, 2 * hidden), dtype=torch.bfloat16, device="cuda")
        out = torch.empty(
            (num_tokens, hidden), dtype=torch.float8_e4m3fn, device="cuda"
        )
        scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")
        nt = torch.tensor([num_tokens], dtype=torch.int32, device="cuda")

        silu_mul_static_tensorwise_quant_triton_kernel_for_cutlass_moe[(1024,)](
            x, out, scale, nt, hidden, BLOCK_SIZE=1024, NUM_STAGES=2
        )
        torch.cuda.synchronize()

        expected = torch.tensor(
            torch.sigmoid(torch.tensor(1.0)).item(), dtype=torch.float8_e4m3fn
        ).item()
        torch.testing.assert_close(
            out[0, :8].float(), torch.full((8,), expected, device="cuda")
        )
        torch.testing.assert_close(
            out[-1, -8:].float(), torch.full((8,), expected, device="cuda")
        )
    finally:
        del x, out, scale, nt
        gc.collect()
        torch.cuda.empty_cache()


def test_cutlass_dynamic_scale_past_int32():
    num_tokens, hidden = 524_289, 4096
    _require_free_vram(num_tokens * 2 * hidden * 2)
    x = scale = nt = None
    try:
        x = torch.ones((num_tokens, 2 * hidden), dtype=torch.bfloat16, device="cuda")
        # Unique larger activation in the final row beyond 2^31 elements.
        x[-1, :].fill_(4.0)
        scale = torch.zeros((1,), dtype=torch.float32, device="cuda")
        nt = torch.tensor([num_tokens], dtype=torch.int32, device="cuda")

        silu_mul_dynamic_scale_triton_kernel_for_cutlass_moe[(1024,)](
            x, scale, nt, hidden, _FP8_MAX, BLOCK_SIZE=1024, NUM_STAGES=2
        )
        torch.cuda.synchronize()

        expected_scale = (
            4.0 * torch.sigmoid(torch.tensor(4.0)).item() * 4.0
        ) / _FP8_MAX
        torch.testing.assert_close(
            scale,
            torch.tensor([expected_scale], device="cuda"),
            rtol=1e-3,
            atol=1e-6,
        )
    finally:
        del x, scale, nt
        gc.collect()
        torch.cuda.empty_cache()


def test_expand_to_masked_slab_scale_past_int32():
    experts, max_m, align, hidden, scale_hidden = 33, 1_048_576, 128, 8, 64
    # output [E*max_m, hidden] fp8 + scale [E*sh, max_m] fp32
    req_bytes = experts * max_m * (hidden + scale_hidden * 4)
    _require_free_vram(req_bytes)
    psum = recv_x = recv_x_scale = out_x = out_s = mm = None
    try:
        # Valid aligned monotone prefix sum: 1 row in expert 0, 0 in 1..31, 1 in 32.
        psum_vals = [1] + [align] * (experts - 2) + [align + 1]
        psum = torch.tensor(psum_vals, dtype=torch.int32, device="cuda")
        recv_x = torch.zeros(
            (2 * align, hidden), dtype=torch.float8_e4m3fn, device="cuda"
        )
        recv_x[0].fill_(1.0)
        recv_x[align].fill_(2.0)
        recv_x_scale = torch.zeros(
            (2 * align, scale_hidden), dtype=torch.float32, device="cuda"
        )
        recv_x_scale[0].fill_(1.5)
        recv_x_scale[align].fill_(3.0)

        out_x, out_s, mm = expand_to_masked_slab(
            recv_x, recv_x_scale, psum, experts, max_m, align
        )
        torch.cuda.synchronize()

        assert mm[0].item() == 1
        assert bool((mm[1:-1] == 0).all())
        assert mm[32].item() == 1
        torch.testing.assert_close(
            out_x[0, 0].float(), torch.full((hidden,), 1.0, device="cuda")
        )
        torch.testing.assert_close(
            out_x[32, 0].float(), torch.full((hidden,), 2.0, device="cuda")
        )
        torch.testing.assert_close(
            out_s[0, 0], torch.full((scale_hidden,), 1.5, device="cuda")
        )
        torch.testing.assert_close(
            out_s[32, 0], torch.full((scale_hidden,), 3.0, device="cuda")
        )
    finally:
        del psum, recv_x, recv_x_scale, out_x, out_s, mm
        gc.collect()
        torch.cuda.empty_cache()


def test_masked_slab_to_expand_past_int32():
    experts, max_m, align, hidden = 2049, 1_048_576, 128, 1
    req_bytes = experts * max_m * hidden
    _require_free_vram(req_bytes)
    psum = slab = out = None
    try:
        # Valid aligned monotone prefix sum: 1 row in expert 0, 0 in 1..2047, 1 in 2048.
        psum_vals = [1] + [align] * (experts - 2) + [align + 1]
        psum = torch.tensor(psum_vals, dtype=torch.int32, device="cuda")
        slab = torch.zeros(
            (experts, max_m, hidden), dtype=torch.float8_e4m3fn, device="cuda"
        )
        slab[0, 0, 0] = 1.0
        slab[2048, 0, 0] = 4.0

        out = masked_slab_to_expand(slab, psum, 2 * align, align)
        torch.cuda.synchronize()

        assert out[0, 0].float().item() == 1.0
        assert out[align, 0].float().item() == 4.0
    finally:
        del psum, slab, out
        gc.collect()
        torch.cuda.empty_cache()


def test_deepep_permute_and_post_reorder_past_int32():
    num_tokens, hidden_size, topk = 262_145, 8192, 1
    # Permute in fp8 (~4 GiB)
    _require_free_vram(num_tokens * hidden_size * 2)
    inp = out = src2dst = topk_ids = None
    try:
        inp = torch.zeros(
            (num_tokens, hidden_size), dtype=torch.float8_e4m3fn, device="cuda"
        )
        inp[0].fill_(1.0)
        inp[-1].fill_(2.0)
        out = torch.zeros(
            (num_tokens, hidden_size), dtype=torch.float8_e4m3fn, device="cuda"
        )
        src2dst = torch.arange(num_tokens, dtype=torch.int32, device="cuda").unsqueeze(
            1
        )
        topk_ids = torch.zeros((num_tokens, topk), dtype=torch.int32, device="cuda")

        deepep_permute_triton_kernel[(num_tokens,)](
            inp, out, src2dst, topk_ids, None, topk, hidden_size, BLOCK_SIZE=512
        )
        torch.cuda.synchronize()

        torch.testing.assert_close(
            out[0, :8].float(), torch.full((8,), 1.0, device="cuda")
        )
        torch.testing.assert_close(
            out[-1, -8:].float(), torch.full((8,), 2.0, device="cuda")
        )
    finally:
        del inp, out, src2dst, topk_ids
        gc.collect()
        torch.cuda.empty_cache()

    # Post-reorder in bf16 (~8 GiB)
    _require_free_vram(num_tokens * hidden_size * 4)
    down = out = src2dst = topk_ids = topk_w = None
    try:
        down = torch.zeros(
            (num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda"
        )
        down[0].fill_(1.5)
        down[-1].fill_(3.0)
        out = torch.zeros(
            (num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda"
        )
        src2dst = torch.arange(num_tokens, dtype=torch.int32, device="cuda").unsqueeze(
            1
        )
        topk_ids = torch.zeros((num_tokens, topk), dtype=torch.int32, device="cuda")
        topk_w = torch.ones((num_tokens, topk), dtype=torch.float32, device="cuda")

        deepep_post_reorder_triton_kernel[(num_tokens,)](
            down, out, src2dst, topk_ids, topk_w, topk, hidden_size, 1.0, BLOCK_SIZE=512
        )
        torch.cuda.synchronize()

        torch.testing.assert_close(
            out[0, :8].float(), torch.full((8,), 1.5, device="cuda")
        )
        torch.testing.assert_close(
            out[-1, -8:].float(), torch.full((8,), 3.0, device="cuda")
        )
    finally:
        del down, out, src2dst, topk_ids, topk_w
        gc.collect()
        torch.cuda.empty_cache()


def test_tma_align_input_scale_past_int32():
    # k=129 pushes 128 * padded_m past INT32_MAX and exercises masked tail tile.
    m, k = 16_777_217, 129
    _require_free_vram(m * k * 8)
    inp = out = None
    try:
        inp = torch.full((m, k), 7.0, dtype=torch.float32, device="cuda")
        inp[0].fill_(2.0)
        inp[-1, -1] = 9.0
        out = tma_align_input_scale(inp)
        torch.cuda.synchronize()

        torch.testing.assert_close(out[0, :8], torch.full((8,), 2.0, device="cuda"))
        torch.testing.assert_close(out[-1, :8], torch.full((8,), 7.0, device="cuda"))
        assert out[-1, -1].item() == 9.0
    finally:
        del inp, out
        gc.collect()
        torch.cuda.empty_cache()


def test_per_tensor_quant_past_int32():
    experts, tokens, hidden = 33, 8192, 4096
    _require_free_vram(experts * tokens * hidden * 5)
    inp = out = masked_m = scale = None
    try:
        inp = torch.ones(
            (experts, tokens, 2 * hidden), dtype=torch.bfloat16, device="cuda"
        )
        out = torch.zeros(
            (experts, tokens, hidden), dtype=torch.float8_e4m3fn, device="cuda"
        )
        masked_m = torch.zeros((experts,), dtype=torch.int32, device="cuda")
        masked_m[0] = 1
        masked_m[-1] = 1
        scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")

        silu_and_mul_masked_post_per_tensor_quant_fwd(inp, out, masked_m, scale)
        torch.cuda.synchronize()

        expected = torch.tensor(
            torch.sigmoid(torch.tensor(1.0)).item(), dtype=torch.float8_e4m3fn
        ).item()
        torch.testing.assert_close(
            out[0, 0, :8].float(), torch.full((8,), expected, device="cuda")
        )
        torch.testing.assert_close(
            out[-1, 0, -8:].float(), torch.full((8,), expected, device="cuda")
        )
    finally:
        del inp, out, masked_m, scale
        gc.collect()
        torch.cuda.empty_cache()


def test_silu_mul_post_quant_scale_past_int32():
    experts, tokens, hidden, group_size = 33, 16_384, 4096, 1
    # input bf16 (2*hidden) + output fp8 (hidden) + scale fp32 (hidden)
    _require_free_vram(experts * tokens * hidden * 9)
    inp = out = out_scale = masked_m = None
    try:
        inp = torch.ones(
            (experts, tokens, 2 * hidden), dtype=torch.bfloat16, device="cuda"
        )
        out = torch.zeros(
            (experts, tokens, hidden), dtype=torch.float8_e4m3fn, device="cuda"
        )
        out_scale = torch.zeros(
            (experts, tokens, hidden), dtype=torch.float32, device="cuda"
        )
        masked_m = torch.zeros((experts,), dtype=torch.int32, device="cuda")
        masked_m[0] = 1
        masked_m[-1] = 1

        silu_and_mul_masked_post_quant_fwd(inp, out, out_scale, group_size, masked_m)
        torch.cuda.synchronize()

        expected_scale = torch.sigmoid(torch.tensor(1.0)).item() / _FP8_MAX
        torch.testing.assert_close(
            out_scale[0, 0, :8],
            torch.full((8,), expected_scale, device="cuda"),
            rtol=1e-3,
            atol=1e-6,
        )
        torch.testing.assert_close(
            out_scale[-1, 0, -8:],
            torch.full((8,), expected_scale, device="cuda"),
            rtol=1e-3,
            atol=1e-6,
        )
    finally:
        del inp, out, out_scale, masked_m
        gc.collect()
        torch.cuda.empty_cache()


def test_fused_moe_dispatch_index_int32_guard():
    topk_ids = torch.tensor([0, 1, -1, 0], dtype=torch.int32, device="cuda")
    masked_m, src2dst = fused_moe_dispatch_index(topk_ids, num_local_experts=2, m_max=4)
    assert masked_m.tolist() == [2, 1]
    assert src2dst.dtype == torch.int32

    with pytest.raises(ValueError, match=r"2\^31 - 1"):
        fused_moe_dispatch_index(topk_ids, num_local_experts=2, m_max=1 << 30)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
