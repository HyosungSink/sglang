"""SDMA microbatch pipeline for Ascend A2 AllGather MoE prefill.

Overlaps owner-side INT8 pre-quantization, packed AllGather, routed expert
computation, ReduceScatter, and replicated shared experts across two streams
with explicit event-based lifetime management.
"""

from __future__ import annotations

import functools
import os
from typing import Any, Callable, Optional

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.distributed.utils import reduce_scatter_single
from sglang.srt.hardware_backend.npu.moe.routing import INT8_QUANT_MODE
from sglang.srt.hardware_backend.npu.utils import is_npu_a2
from sglang.srt.layers.dp_attention import get_is_extend_in_batch
from sglang.srt.layers.moe.token_dispatcher.ascend_ops import AscendOpsDispatcher
from sglang.srt.layers.moe.topk import TopKOutput, TopKOutputChecker
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import get_exec

# Measured A2 tuning: <=2048 per-rank rows cannot amortize microbatch launch;
# targeting ~4096 rows/chunk (K=2..4) minimizes ReduceScatter launch overhead
# while cutting peak activation HBM roughly in half.
_MIN_MICROBATCH_TOKENS = 2048
_TARGET_CHUNK_TOKENS = 4096
_MAX_MICROBATCH_CHUNKS = 4
_AIV_HCCL_MODES = frozenset(("AIV", "AIV_ONLY"))

_COMM_STREAMS: dict[int, Any] = {}
# Last ReduceScatter completion event per device; synchronizing on the next MoE
# layer caps cross-stream ProcessGroupHCCL tensor pinning to O(1) (1 layer) instead
# of O(num_layers) while the intervening Attention keeps the NPU saturated.
_PREV_RS_EVENTS: dict[int, Any] = {}


class _MicrobatchPlan(msgspec.Struct, frozen=True):
    world_size: int
    k_chunks: int
    q_len: int
    quant_mode: int


def _get_comm_stream(device: torch.device):
    device_idx = 0 if device.index is None else device.index
    stream = _COMM_STREAMS.get(device_idx)
    if stream is None:
        stream = torch.npu.Stream(device=device)
        _COMM_STREAMS[device_idx] = stream
    return stream


def _has_active_hooks(dispatcher: AscendOpsDispatcher) -> bool:
    return any(
        hooks is not None and bool(hooks.hook_dict)
        for hooks in (
            dispatcher._pre_dispatch_hooks,
            dispatcher._post_dispatch_hooks,
            dispatcher._pre_combine_hooks,
            dispatcher._post_combine_hooks,
        )
    )


def _can_run_static(
    layer,
    hidden_states: torch.Tensor,
    pre_quant_input: Optional[tuple],
) -> Optional[tuple[AscendOpsDispatcher, int]]:
    if (
        not is_npu_a2()
        or pre_quant_input is not None
        or os.environ.get("HCCL_OP_EXPANSION_MODE", "") in _AIV_HCCL_MODES
        or not get_is_extend_in_batch()
        or torch.compiler.is_compiling()
        or torch.npu.is_current_stream_capturing()
        or is_in_prefill_graph_scope()
        or is_in_breakable_cuda_graph()
        or is_in_tc_piecewise_cuda_graph()
    ):
        return None

    dispatcher = layer.dispatcher
    if (
        not isinstance(dispatcher, AscendOpsDispatcher)
        or dispatcher.moe_ascend_ops_config.prefill != "allgather"
        or dispatcher.ep_size < 2
        or hidden_states.dtype not in (torch.bfloat16, torch.float16)
        or hidden_states.shape[-1] != dispatcher.hidden_size
        or layer._dwdp_bound
        or layer._has_fused_shared
        or layer.runner is None
        or layer.runner.lora_enabled
        or layer.runner.fused_func is not None
        or layer.runner.runner_core is None
        or layer.moe_runner_config.no_combine
        or layer.moe_runner_config.apply_router_weight_on_input
        or dispatcher.overlap_args is not None
        or _has_active_hooks(dispatcher)
    ):
        return None

    overlap = get_exec().overlap
    if overlap.enable_single_batch_overlap or overlap.enable_two_batch_overlap:
        return None

    quant_mode = dispatcher.resolve_allgather_quant_mode()
    if quant_mode not in (-1, INT8_QUANT_MODE):
        return None
    return dispatcher, quant_mode


def _plan_microbatch(
    layer,
    hidden_states: torch.Tensor,
    pre_quant_input: Optional[tuple],
) -> Optional[tuple[AscendOpsDispatcher, _MicrobatchPlan]]:
    static_ctx = _can_run_static(layer, hidden_states, pre_quant_input)
    if static_ctx is None:
        return None
    dispatcher, quant_mode = static_ctx

    # Gate must use group-wide row_sizes so every rank selects the same path.
    # Require >50% token fill so sparse DP batches keep baseline row compaction.
    row_sizes = dispatcher.resolve_allgather_row_sizes(
        hidden_states.shape[0], hidden_states.device
    )
    stride = max(row_sizes)
    if (
        stride <= _MIN_MICROBATCH_TOKENS
        or sum(row_sizes) * 2 <= len(row_sizes) * stride
    ):
        return None

    k_chunks = max(
        2,
        min(
            _MAX_MICROBATCH_CHUNKS,
            (stride + _TARGET_CHUNK_TOKENS - 1) // _TARGET_CHUNK_TOKENS,
        ),
    )
    q_len = (stride + k_chunks - 1) // k_chunks
    plan = _MicrobatchPlan(
        world_size=len(row_sizes),
        k_chunks=k_chunks,
        q_len=q_len,
        quant_mode=quant_mode,
    )
    return dispatcher, plan


def _slice_pad_2d(
    tensor: torch.Tensor,
    *,
    start: int,
    q_len: int,
    pad_value: int = 0,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    local_n = tensor.shape[0]
    valid = max(0, min(local_n - start, q_len))
    dtype = tensor.dtype if out_dtype is None else out_dtype
    if valid == q_len:
        sliced = tensor[start : start + q_len]
        if sliced.dtype != dtype:
            return sliced.to(dtype).contiguous()
        return sliced.contiguous()

    if pad_value == 0:
        buf = tensor.new_zeros((q_len, tensor.shape[1]), dtype=dtype)
    else:
        buf = tensor.new_full((q_len, tensor.shape[1]), pad_value, dtype=dtype)
    if valid > 0:
        src = tensor[start : start + valid]
        buf[:valid].copy_(src.to(dtype) if src.dtype != dtype else src)
    return buf


def _prep_microbatch(
    *,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    start: int,
    q_len: int,
    num_experts: int,
    quant_mode: int,
    zero_idx: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    valid = max(0, min(hidden_states.shape[0] - start, q_len))
    w_i = _slice_pad_2d(
        topk_weights, start=start, q_len=q_len, pad_value=0, out_dtype=torch.float32
    )
    # Pad IDs with num_experts (outside all [first, last) ranges, and non-NaN in fp32 bit view).
    ids_i = _slice_pad_2d(
        topk_ids,
        start=start,
        q_len=q_len,
        pad_value=num_experts,
        out_dtype=torch.int32,
    )

    if quant_mode == INT8_QUANT_MODE:
        if valid == 0:
            q_i = hidden_states.new_zeros(
                (q_len, hidden_states.shape[1]), dtype=torch.int8
            )
            scale_i = hidden_states.new_zeros((q_len,), dtype=torch.float32)
        else:
            x_i = _slice_pad_2d(hidden_states, start=start, q_len=q_len, pad_value=0)
            # Use npu_moe_init_routing_v2(quant_mode=1) for bit-exact rounding vs baseline routing.
            q_i, _, _, scale_i = torch.ops.npu.npu_moe_init_routing_v2(
                x_i,
                zero_idx,
                expert_num=1,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                row_idx_type=0,
                active_expert_range=[0, 1],
                quant_mode=INT8_QUANT_MODE,
            )
        pack_i = torch.cat(
            (w_i, ids_i.view(torch.float32), scale_i.unsqueeze(-1)), dim=-1
        ).contiguous()
    else:
        q_i = _slice_pad_2d(hidden_states, start=start, q_len=q_len, pad_value=0)
        pack_i = torch.cat((w_i, ids_i.view(torch.float32)), dim=-1).contiguous()
    return q_i, pack_i


def _unpack_meta(
    ag_pack: torch.Tensor,
    *,
    top_k: int,
    quant_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    topk_weights = ag_pack[:, :top_k].contiguous()
    topk_ids = ag_pack[:, top_k : 2 * top_k].contiguous().view(torch.int32)
    scale = (
        ag_pack[:, 2 * top_k].contiguous() if quant_mode == INT8_QUANT_MODE else None
    )
    return topk_weights, topk_ids, scale


def _execute_microbatch_pipeline(
    *,
    layer,
    dispatcher: AscendOpsDispatcher,
    plan: _MicrobatchPlan,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    shared_fn: Optional[Callable[[], Optional[torch.Tensor]]],
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    device = hidden_states.device
    input_dtype = hidden_states.dtype
    local_n, hidden_size = hidden_states.shape
    tp_group = dispatcher.tp_group
    world_size = plan.world_size
    k_chunks = plan.k_chunks
    q_len = plan.q_len
    quant_mode = plan.quant_mode
    top_k = topk_ids.shape[1]
    meta_cols = 2 * top_k + (1 if quant_mode == INT8_QUANT_MODE else 0)
    q_dtype = torch.int8 if quant_mode == INT8_QUANT_MODE else input_dtype
    chunk_row_sizes = [q_len] * world_size
    zero_idx = (
        torch.zeros((q_len, 1), dtype=torch.int32, device=device)
        if quant_mode == INT8_QUANT_MODE
        else None
    )

    device_idx = 0 if device.index is None else device.index
    prev_rs = _PREV_RS_EVENTS.pop(device_idx, None)
    if prev_rs is not None:
        prev_rs.synchronize()

    main_s = torch.npu.current_stream(device)
    comm_s = _get_comm_stream(device)

    # Keep cross-stream tensors alive via explicit lists until consumer events complete;
    # avoid record_stream(), which stalls NPUCachingAllocator under expandable_segments.
    q_list: list[Optional[torch.Tensor]] = [None] * k_chunks
    pack_list: list[Optional[torch.Tensor]] = [None] * k_chunks
    ag_q_list: list[Optional[torch.Tensor]] = [None] * k_chunks
    ag_pack_list: list[Optional[torch.Tensor]] = [None] * k_chunks
    ev_ag: list[Any] = [None] * k_chunks
    routed_full: list[Optional[torch.Tensor]] = [None] * k_chunks
    ev_rs: list[Any] = [None] * k_chunks

    routed_buf: Optional[torch.Tensor] = None
    shared_out: Optional[torch.Tensor] = None

    def _launch_allgather(idx: int) -> None:
        q_i, pack_i = _prep_microbatch(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            start=idx * q_len,
            q_len=q_len,
            num_experts=dispatcher.num_experts,
            quant_mode=quant_mode,
            zero_idx=zero_idx,
        )
        ag_q_i = hidden_states.new_empty(
            (world_size * q_len, hidden_size), dtype=q_dtype
        )
        ag_pack_i = hidden_states.new_empty(
            (world_size * q_len, meta_cols), dtype=torch.float32
        )
        # Pin cross-stream buffers in the outer lists before enqueuing onto comm_s
        # so an exception inside this helper cannot free them before wait_stream.
        q_list[idx] = q_i
        pack_list[idx] = pack_i
        ag_q_list[idx] = ag_q_i
        ag_pack_list[idx] = ag_pack_i
        ev_prep = main_s.record_event()
        with torch.npu.stream(comm_s):
            comm_s.wait_event(ev_prep)
            dist.all_gather_into_tensor(ag_q_i, q_i, group=tp_group)
            dist.all_gather_into_tensor(ag_pack_i, pack_i, group=tp_group)
            ev_ag[idx] = comm_s.record_event()

    try:
        # Interleave comm_s as AG(0), AG(1), RS(0), AG(2), RS(1), ... so RS(i) is
        # never trapped behind later AllGathers and completes before AG(i+2) finishes.
        _launch_allgather(0)
        _launch_allgather(1)

        for i in range(k_chunks):
            main_s.wait_event(ev_ag[i])
            q_list[i] = None
            pack_list[i] = None
            if i >= 2:
                # FIFO on comm_s guarantees RS(i-2) finished before ev_ag[i].
                routed_full[i - 2] = None

            w_i, ids_i, scale_i = _unpack_meta(
                ag_pack_list[i], top_k=top_k, quant_mode=quant_mode
            )
            mb_dispatch = dispatcher.make_allgather_dispatch_output(
                hidden_states=ag_q_list[i],
                hidden_states_scale=scale_i,
                topk_weights=w_i,
                topk_ids=ids_i,
                row_sizes=chunk_row_sizes,
                input_dtype=input_dtype,
                quant_mode=quant_mode,
            )
            rf_i = layer.run_moe_core(dispatch_output=mb_dispatch).hidden_states
            del mb_dispatch, w_i, ids_i, scale_i
            ag_q_list[i] = None
            ag_pack_list[i] = None

            if routed_buf is None:
                routed_buf = rf_i.new_empty((k_chunks * q_len, hidden_size))
            routed_full[i] = rf_i
            ev_routed = main_s.record_event()
            with torch.npu.stream(comm_s):
                comm_s.wait_event(ev_routed)
                reduce_scatter_single(
                    routed_buf[i * q_len : (i + 1) * q_len],
                    rf_i,
                    group=tp_group,
                )
                ev_rs[i] = comm_s.record_event()
            if i + 2 < k_chunks:
                _launch_allgather(i + 2)
        del rf_i

        if shared_fn is not None:
            shared_out = shared_fn()
        main_s.wait_event(ev_rs[-1])
        _PREV_RS_EVENTS[device_idx] = ev_rs[-1]
        routed_full.clear()
    except BaseException:
        _PREV_RS_EVENTS.pop(device_idx, None)
        main_s.wait_stream(comm_s)
        raise

    return routed_buf[:local_n].to(input_dtype), shared_out


def try_run_allgather_microbatch(
    layer,
    hidden_states: torch.Tensor,
    topk_output: TopKOutput,
    *,
    pre_quant_input: Optional[tuple] = None,
) -> Optional[torch.Tensor]:
    """Run A2 AllGather SDMA microbatch MoE for FusedMoE, or return None to fall back."""
    if not TopKOutputChecker.format_is_standard(topk_output):
        return None
    planned = _plan_microbatch(layer, hidden_states, pre_quant_input)
    if planned is None:
        return None
    dispatcher, plan = planned
    topk_weights, topk_ids, _ = topk_output
    routed_out, _ = _execute_microbatch_pipeline(
        layer=layer,
        dispatcher=dispatcher,
        plan=plan,
        hidden_states=hidden_states,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        shared_fn=None,
    )
    return routed_out


def try_allgather_microbatch_forward(
    moe,
    hidden_states: torch.Tensor,
    forward_batch,
) -> Optional[torch.Tensor]:
    """Run A2 AllGather SDMA microbatch MoE with tail shared-expert overlap, or return None."""
    # Require replicated shared experts (_shared_expert_tp1) so Phase 3 issues no tp_group
    # collective while ReduceScatter(K-1) is active on comm_s.
    if (
        moe.is_nextn
        or moe.is_hash
        or moe.num_fused_shared_experts != 0
        or moe._fuse_shared_experts_inside_sbo
        or not moe._shared_expert_tp1
        or moe.shared_experts is None
        or moe.experts.reduce_results
    ):
        return None

    planned = _plan_microbatch(moe.experts, hidden_states, pre_quant_input=None)
    if planned is None:
        return None
    dispatcher, plan = planned

    if hidden_states.shape[0] > 0:
        router_logits = moe.gate(hidden_states, forward_batch=forward_batch)
        topk_output = moe.topk(hidden_states, router_logits)
        shared_fn: Optional[Callable[[], Optional[torch.Tensor]]] = functools.partial(
            moe._forward_shared_experts, hidden_states
        )
    else:
        topk_output = moe.topk.empty_topk_output(hidden_states.device)
        shared_fn = None

    topk_weights, topk_ids, _ = topk_output
    routed_out, shared_out = _execute_microbatch_pipeline(
        layer=moe.experts,
        dispatcher=dispatcher,
        plan=plan,
        hidden_states=hidden_states,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        shared_fn=shared_fn,
    )

    from sglang.srt.models.deepseek_v2 import _scale_routed_and_add_shared

    return _scale_routed_and_add_shared(
        routed_out,
        shared_out,
        routed_scaling_factor=moe.routed_scaling_factor,
        fused_in_topk=moe.routed_scaling_factor_fused_in_topk,
    )
