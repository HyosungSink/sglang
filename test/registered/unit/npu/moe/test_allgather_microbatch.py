"""Invariants for Ascend A2 AllGather SDMA microbatch MoE prefill.

Guards init-static A2 gating, zero-collective planner exclusions, uneven INT8
(with non-trivial routing permutation) and BF16 microbatch numerical parity
against full-batch execution, DeepSeek single-routing veto and nested-hook
isolation, GroupCoordinator teardown cache eviction, and stream-unwind safety.
"""

import os
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.overrides import TorchFunctionMode

from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.hardware_backend.npu.moe import allgather_microbatch as am
from sglang.srt.hardware_backend.npu.moe.routing import INT8_QUANT_MODE
from sglang.srt.layers.moe.token_dispatcher import ascend_ops as disp
from sglang.srt.layers.moe.token_dispatcher.ascend_ops import AscendOpsDispatcher
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.moe.utils import AscendOpsConfig
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_forward,
    get_parallel,
    get_resources,
    reset_context,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")


class _NpuAllocationsOnCpu(TorchFunctionMode):
    """Redirect dispatcher NPU tensor allocations to CPU on CPU-only runners."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if kwargs.get("device") == "npu":
            kwargs["device"] = "cpu"
        return func(*args, **kwargs)


class _FakeEvent:
    def __init__(self, stream):
        self.stream = stream
        self.synced = 0

    def synchronize(self):
        self.synced += 1


class _FakeStream:
    def __init__(self, name: str, *, fail_wait_stream: bool = False):
        self.name = name
        self.fail_wait_stream = fail_wait_stream
        self.waited_events: list[_FakeEvent] = []
        self.joined_streams: list[_FakeStream] = []

    def record_event(self) -> _FakeEvent:
        return _FakeEvent(self)

    def wait_event(self, event: _FakeEvent) -> None:
        self.waited_events.append(event)

    def wait_stream(self, other: "_FakeStream") -> None:
        self.joined_streams.append(other)
        if self.fail_wait_stream:
            raise RuntimeError("join boom")


class _FakeNpu:
    def __init__(
        self,
        *,
        capturing: bool = False,
        fail_wait_stream: bool = False,
    ):
        self.capturing = capturing
        self.main_stream = _FakeStream("main", fail_wait_stream=fail_wait_stream)
        self.comm_streams: list[_FakeStream] = []

    def is_current_stream_capturing(self) -> bool:
        return self.capturing

    def current_stream(self, device=None) -> _FakeStream:
        return self.main_stream

    def Stream(self, device=None) -> _FakeStream:
        s = _FakeStream(f"comm-{len(self.comm_streams)}")
        self.comm_streams.append(s)
        return s

    @contextmanager
    def stream(self, _stream):
        yield


def _parallel(tp_size: int = 2, ep_size: int = 2, tp_group="tp"):
    return SimpleNamespace(
        tp_group=SimpleNamespace(device_group=tp_group),
        moe_ep_group=SimpleNamespace(
            device_group="ep", world_size=ep_size, rank_in_group=0
        ),
        tp_size=tp_size,
        moe_ep_size=ep_size,
    )


def _build_dispatcher(
    *,
    prefill: str = "allgather",
    tp_size: int = 2,
    ep_size: int = 2,
    is_a2: bool = True,
    num_experts: int = 6,
    top_k: int = 2,
    hidden_size: int = 8,
    tp_group="tp",
) -> AscendOpsDispatcher:
    cfg = SimpleNamespace(
        num_experts=num_experts,
        num_local_experts=num_experts // ep_size,
        top_k=top_k,
        hidden_size=hidden_size,
        num_fused_shared_experts=0,
    )
    ops = AscendOpsConfig(prefill=prefill, ll_dispatch_alg="a", ll_combine_alg="b")
    with (
        patch.object(
            disp,
            "get_parallel",
            return_value=_parallel(tp_size=tp_size, ep_size=ep_size, tp_group=tp_group),
        ),
        patch(
            "sglang.srt.hardware_backend.npu.utils.is_npu_a2",
            return_value=is_a2,
        ),
        _NpuAllocationsOnCpu(),
    ):
        return AscendOpsDispatcher(cfg, ops)


class _StubExpertsLayer(torch.nn.Module):
    """Minimal nn.Module layer exercising real nn.Module hooks and run_moe_core."""

    def __init__(self, dispatcher: AscendOpsDispatcher, core_fn):
        super().__init__()
        self.dispatcher = dispatcher
        self._dwdp_bound = False
        self._has_fused_shared = False
        self._use_ascend_fuseep = False
        self.reduce_results = False
        self.runner = SimpleNamespace(
            fused_func=None, runner_core=object(), lora_enabled=False
        )
        self.moe_runner_config = SimpleNamespace(
            no_combine=False, apply_router_weight_on_input=False
        )
        self._core_fn = core_fn

    def run_moe_core(self, *, dispatch_output):
        return SimpleNamespace(hidden_states=self._core_fn(dispatch_output))

    def forward(self, hidden_states, topk_output):
        out = am.try_run_allgather_microbatch(self, hidden_states, topk_output)
        if out is not None:
            return out
        return hidden_states.clone()


def _fake_int8_init_routing_permuted(
    x_i: torch.Tensor,
    zero_idx: torch.Tensor,
    *,
    expert_num: int,
    expert_tokens_num_type: int,
    expert_tokens_num_flag: bool,
    row_idx_type: int,
    active_expert_range: list[int],
    quant_mode: int,
):
    """Quantize rows per-token and reverse row order to verify index_select restoration."""
    n = x_i.shape[0]
    x_f = x_i.float()
    max_abs = x_f.abs().amax(dim=-1).clamp(min=1e-6)
    scale = max_abs / 127.0
    q = torch.round(x_f / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    # Reverse rows so skipping index_select(0, row_idx) produces wrong outputs.
    perm = torch.arange(n - 1, -1, -1, dtype=torch.int64, device=x_i.device)
    inv_perm = torch.argsort(perm)
    return (
        q.index_select(0, perm),
        inv_perm,
        torch.tensor([n], dtype=torch.int32),
        scale.index_select(0, perm),
    )


class TestDispatcherSupportGate(CustomTestCase):
    def test_init_gates_microbatch_support_on_a2_allgather_and_ep(self):
        cases = (
            ("allgather", 2, 2, True, True),
            ("allgather", 2, 2, False, False),
            ("allgather", 1, 1, True, False),
            ("alltoallv", 2, 2, True, False),
        )
        for prefill, tp_size, ep_size, is_a2, expected in cases:
            with self.subTest(
                prefill=prefill, tp_size=tp_size, ep_size=ep_size, is_a2=is_a2
            ):
                dispatcher = _build_dispatcher(
                    prefill=prefill,
                    tp_size=tp_size,
                    ep_size=ep_size,
                    is_a2=is_a2,
                )
                self.assertEqual(dispatcher.allgather_microbatch_supported, expected)


class TestPlannerZeroCollectiveGates(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        ov = get_context().override_server_args()
        ov.install()
        self.addCleanup(reset_context)
        self.addCleanup(ov.restore)

    def test_ineligible_batches_bail_out_without_collectives_and_dense_chunks_plan(
        self,
    ):
        dispatcher = _build_dispatcher(tp_size=4, ep_size=4, is_a2=True, num_experts=8)
        layer = _StubExpertsLayer(dispatcher, core_fn=lambda d: d.hidden_states)
        x = torch.zeros(4096, 8, dtype=torch.bfloat16)

        def _forbid_collective(*args, **kwargs):
            raise AssertionError("unexpected collective on zero-collective gate")

        fake_npu = _FakeNpu(capturing=False)
        with (
            patch.object(am.torch, "npu", fake_npu, create=True),
            patch.object(am.dist, "get_world_size", return_value=4),
            patch.object(am.dist, "all_reduce", side_effect=_forbid_collective),
            patch.object(am, "is_in_prefill_graph_scope", return_value=False),
            patch.object(am, "is_in_breakable_cuda_graph", return_value=False),
            patch.object(am, "is_in_tc_piecewise_cuda_graph", return_value=False),
        ):
            # 1. Decode (not extend)
            with (
                patch.object(am, "get_is_extend_in_batch", return_value=False),
                get_forward().scoped(ascend_allgather_row_sizes=[4096] * 4),
            ):
                self.assertIsNone(am._plan_dense_prefill(layer, x))

            # 2. Stream capture active
            fake_npu.capturing = True
            with (
                patch.object(am, "get_is_extend_in_batch", return_value=True),
                get_forward().scoped(ascend_allgather_row_sizes=[4096] * 4),
            ):
                self.assertIsNone(am._plan_dense_prefill(layer, x))
            fake_npu.capturing = False

            # 3. Unknown row_sizes, short stride (<=2048), sparse fill (<=50%),
            #    unsupported quant_mode (MXFP8=3), and SBO overlap.
            for row_sizes, qmode, sbo in (
                (None, INT8_QUANT_MODE, False),
                ([2048, 2048, 2048, 2048], INT8_QUANT_MODE, False),
                ([4096, 4096, 0, 0], INT8_QUANT_MODE, False),
                ([4096, 4096, 4096, 4096], 3, False),
                ([4096, 4096, 4096, 4096], INT8_QUANT_MODE, True),
            ):
                with (
                    self.subTest(row_sizes=row_sizes, qmode=qmode, sbo=sbo),
                    patch.object(am, "get_is_extend_in_batch", return_value=True),
                    patch.object(
                        dispatcher, "resolve_allgather_quant_mode", return_value=qmode
                    ),
                    get_forward().scoped(ascend_allgather_row_sizes=row_sizes),
                    get_exec().overlap.override(enable_single_batch_overlap=sbo),
                ):
                    self.assertIsNone(am._plan_dense_prefill(layer, x))

        # 4. Dense eligible batches compute expected (k_chunks, q_len) bounds.
        with (
            patch.object(am.torch, "npu", fake_npu, create=True),
            patch.object(am.dist, "get_world_size", return_value=4),
            patch.object(am, "get_is_extend_in_batch", return_value=True),
            patch.object(
                dispatcher, "resolve_allgather_quant_mode", return_value=INT8_QUANT_MODE
            ),
            patch.object(am, "_is_group_sdma_eligible", return_value=True),
            patch.object(am, "is_in_prefill_graph_scope", return_value=False),
            patch.object(am, "is_in_breakable_cuda_graph", return_value=False),
            patch.object(am, "is_in_tc_piecewise_cuda_graph", return_value=False),
        ):
            for row_sizes, expected_k, expected_q in (
                ([4096, 4096, 4096, 1], 2, 2048),
                ([8192, 8192, 8192, 8192], 2, 4096),
                ([12288, 12288, 12288, 12288], 3, 4096),
                ([20000, 20000, 20000, 20000], 4, 5000),
            ):
                with (
                    self.subTest(row_sizes=row_sizes),
                    get_forward().scoped(ascend_allgather_row_sizes=row_sizes),
                ):
                    planned = am._plan_dense_prefill(layer, x)
                    self.assertIsNotNone(planned)
                    _, plan, got_rows = planned
                    self.assertEqual(got_rows, row_sizes)
                    self.assertEqual(
                        (plan.k_chunks, plan.q_len), (expected_k, expected_q)
                    )


class TestMicrobatchPipelineParity(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()

    def tearDown(self):
        reset_context()
        super().tearDown()

    def test_int8_permuted_and_bf16_uneven_chunks_match_full_batch_reference(self):
        # 2 ranks with uneven lengths [5, 2], k_chunks=3, q_len=2:
        # rank 0 has chunks [2, 2, 1+pad], rank 1 has chunks [2, 0+pad, 0+pad].
        num_experts = 6
        top_k = 2
        hidden = 8
        gen = torch.Generator().manual_seed(42)
        expert_scales = torch.linspace(0.5, 2.0, num_experts)

        rank_inputs = [
            (
                torch.randn(5, hidden, generator=gen, dtype=torch.bfloat16),
                torch.tensor(
                    [[0, 3], [1, 4], [2, 5], [5, 0], [3, 2]], dtype=torch.int32
                ),
                torch.tensor(
                    [[0.6, 0.4], [0.7, 0.3], [0.2, 0.8], [0.5, 0.5], [0.9, 0.1]],
                    dtype=torch.float32,
                ),
            ),
            (
                torch.randn(2, hidden, generator=gen, dtype=torch.bfloat16),
                torch.tensor([[4, 1], [2, 0]], dtype=torch.int32),
                torch.tensor([[0.3, 0.7], [0.8, 0.2]], dtype=torch.float32),
            ),
        ]

        def _score_chunk(dispatch_out, rank_idx: int) -> torch.Tensor:
            # Verify pad sentinels stay outside all expert ranges and have zero weight.
            ids = dispatch_out.topk_ids
            weights = dispatch_out.topk_weights
            self.assertEqual(ids.dtype, torch.int32)
            self.assertFalse(torch.isnan(weights).any())
            padded_mask = ids == num_experts
            if padded_mask.any():
                self.assertEqual(float(weights[padded_mask].abs().sum()), 0.0)

            x_val = dispatch_out.hidden_states.float()
            if dispatch_out.quant_mode == INT8_QUANT_MODE:
                self.assertEqual(dispatch_out.hidden_states.dtype, torch.int8)
                x_val = x_val * dispatch_out.hidden_states_scale.unsqueeze(-1)
            else:
                self.assertIsNone(dispatch_out.hidden_states_scale)

            first = rank_idx * (num_experts // 2)
            last = first + (num_experts // 2)
            out = torch.zeros_like(x_val)
            for k in range(top_k):
                ek = ids[:, k]
                owned = (ek >= first) & (ek < last)
                if owned.any():
                    mult = expert_scales[ek[owned].long()].unsqueeze(-1)
                    out[owned] += x_val[owned] * weights[owned, k : k + 1] * mult
            return out.to(dispatch_out.forward_state.input_dtype)

        for quant_mode in (INT8_QUANT_MODE, -1):
            with self.subTest(quant_mode=quant_mode):
                reset_context()
                dispatcher = _build_dispatcher(
                    tp_size=2,
                    ep_size=2,
                    is_a2=True,
                    num_experts=num_experts,
                    top_k=top_k,
                    hidden_size=hidden,
                )
                plan = am._MicrobatchPlan(
                    world_size=2, k_chunks=3, q_len=2, quant_mode=quant_mode
                )

                # Precompute peer rank 1's microbatch payloads once so rank 0's
                # AllGather and ReduceScatter see realistic two-rank data.
                zero_idx = (
                    torch.zeros((2, 1), dtype=torch.int32)
                    if quant_mode == INT8_QUANT_MODE
                    else None
                )
                with patch.object(
                    am.torch.ops.npu,
                    "npu_moe_init_routing_v2",
                    _fake_int8_init_routing_permuted,
                    create=True,
                ):
                    r1_chunks = [
                        am._prep_microbatch(
                            hidden_states=rank_inputs[1][0],
                            topk_weights=rank_inputs[1][2],
                            topk_ids=rank_inputs[1][1],
                            start=i * 2,
                            q_len=2,
                            num_experts=num_experts,
                            quant_mode=quant_mode,
                            zero_idx=zero_idx,
                        )
                        for i in range(3)
                    ]

                ag_q_idx = [0]
                ag_p_idx = [0]
                rs_idx = [0]
                r1_contribs: list[torch.Tensor] = []

                def _fake_all_gather(dst, src, group=None):
                    if dst.dtype == torch.float32 and dst.shape[1] == (
                        2 * top_k + (1 if quant_mode == INT8_QUANT_MODE else 0)
                    ):
                        i = ag_p_idx[0]
                        ag_p_idx[0] += 1
                        peer = r1_chunks[i][1]
                    else:
                        i = ag_q_idx[0]
                        ag_q_idx[0] += 1
                        peer = r1_chunks[i][0]
                    dst[:2].copy_(src)
                    dst[2:].copy_(peer)

                def _fake_reduce_scatter(out, full, group=None):
                    i = rs_idx[0]
                    rs_idx[0] += 1
                    # Sum rank 0's and rank 1's local-expert outputs for rank 0's slice.
                    out.copy_(full[:2] + r1_contribs[i][:2])

                def _core_fn(dispatch_out):
                    # Capture rank 1's local-expert contribution on the same gathered chunk.
                    r1_contribs.append(_score_chunk(dispatch_out, rank_idx=1))
                    return _score_chunk(dispatch_out, rank_idx=0)

                layer = _StubExpertsLayer(dispatcher, core_fn=_core_fn)
                fake_npu = _FakeNpu()
                shared_calls = [0]

                def _shared_fn():
                    shared_calls[0] += 1
                    return torch.ones_like(rank_inputs[0][0])

                with (
                    patch.object(am.torch, "npu", fake_npu, create=True),
                    patch.object(
                        am.torch.ops.npu,
                        "npu_moe_init_routing_v2",
                        _fake_int8_init_routing_permuted,
                        create=True,
                    ),
                    patch.object(
                        am.dist, "all_gather_into_tensor", side_effect=_fake_all_gather
                    ),
                    patch.object(
                        am, "reduce_scatter_single", side_effect=_fake_reduce_scatter
                    ),
                ):
                    got = am._execute_microbatch_pipeline(
                        layer=layer,
                        dispatcher=dispatcher,
                        plan=plan,
                        hidden_states=rank_inputs[0][0],
                        topk_weights=rank_inputs[0][2],
                        topk_ids=rank_inputs[0][1],
                        shared_fn=_shared_fn,
                    )

                    # Full-batch reference on rank 0's 5 tokens (applying the same
                    # quantize->dequantize model when INT8 is active).
                    x0, ids0, w0 = rank_inputs[0]
                    if quant_mode == INT8_QUANT_MODE:
                        max_abs = x0.float().abs().amax(dim=-1).clamp(min=1e-6)
                        s0 = max_abs / 127.0
                        x0_ref = torch.round(x0.float() / s0.unsqueeze(-1)).clamp(
                            -127, 127
                        ).to(torch.int8).float() * s0.unsqueeze(-1)
                    else:
                        x0_ref = x0.float()
                    ref = torch.zeros_like(x0_ref)
                    for k in range(top_k):
                        mult = expert_scales[ids0[:, k].long()].unsqueeze(-1)
                        ref += x0_ref * w0[:, k : k + 1] * mult
                    ref = ref.to(torch.bfloat16)

                    self.assertEqual(tuple(got.shape), (5, hidden))
                    self.assertEqual(got.dtype, torch.bfloat16)
                    self.assertEqual(shared_calls[0], 1)
                    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

                    # Verify prev_rs was recorded and is synchronized on the next layer.
                    prev_ev = am._get_prev_rs_events().get(0)
                    self.assertIsNotNone(prev_ev)
                    self.assertEqual(prev_ev.synced, 0)

                    ag_q_idx[0] = ag_p_idx[0] = rs_idx[0] = 0
                    r1_contribs.clear()
                    am._execute_microbatch_pipeline(
                        layer=layer,
                        dispatcher=dispatcher,
                        plan=plan,
                        hidden_states=rank_inputs[0][0],
                        topk_weights=rank_inputs[0][2],
                        topk_ids=rank_inputs[0][1],
                        shared_fn=None,
                    )
                    self.assertEqual(prev_ev.synced, 1)

    def test_exception_unwind_clears_prev_rs_and_preserves_primary_error_with_note(
        self,
    ):
        dispatcher = _build_dispatcher(tp_size=2, ep_size=2, is_a2=True)
        plan = am._MicrobatchPlan(world_size=2, k_chunks=2, q_len=2, quant_mode=-1)

        def _failing_core(_dispatch_out):
            raise RuntimeError("moe core boom")

        layer = _StubExpertsLayer(dispatcher, core_fn=_failing_core)
        fake_npu = _FakeNpu(fail_wait_stream=True)
        stale_ev = _FakeEvent(fake_npu.main_stream)
        am._get_prev_rs_events()[0] = stale_ev

        x = torch.zeros(4, 8, dtype=torch.bfloat16)
        ids = torch.zeros(4, 2, dtype=torch.int32)
        w = torch.ones(4, 2, dtype=torch.float32)

        with (
            patch.object(am.torch, "npu", fake_npu, create=True),
            patch.object(am.dist, "all_gather_into_tensor"),
        ):
            with self.assertRaisesRegex(RuntimeError, "moe core boom") as ctx:
                am._execute_microbatch_pipeline(
                    layer=layer,
                    dispatcher=dispatcher,
                    plan=plan,
                    hidden_states=x,
                    topk_weights=w,
                    topk_ids=ids,
                    shared_fn=None,
                )

        # prev_rs must be evicted, comm_s must be joined, and primary error keeps secondary note.
        self.assertNotIn(0, am._get_prev_rs_events())
        self.assertEqual(stale_ev.synced, 1)
        self.assertEqual(len(fake_npu.main_stream.joined_streams), 1)
        notes = ctx.exception.__notes__
        self.assertTrue(
            any("join boom" in note for note in notes),
            f"expected secondary join failure note, got {notes}",
        )


class TestSdmaCacheAndContextLifecycle(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()

    def tearDown(self):
        reset_context()
        super().tearDown()

    def test_group_sdma_cache_evicts_on_destroy_and_reset_context_clears_resources(
        self,
    ):
        created_dist = False
        if not dist.is_initialized():
            dist.init_process_group(
                backend="gloo", store=dist.HashStore(), rank=0, world_size=1
            )
            created_dist = True

        coordinator = None
        try:
            with _NpuAllocationsOnCpu():
                coordinator = GroupCoordinator(
                    group_ranks=[[0]],
                    local_rank=0,
                    torch_distributed_backend="gloo",
                    use_pynccl=False,
                    use_mscclpp=False,
                    use_custom_allreduce=False,
                    use_torch_symm_mem_all_reduce=False,
                    use_hpu_communicator=False,
                    use_xpu_communicator=False,
                    group_name="test_allgather_mb_sdma",
                )
            dispatcher = _build_dispatcher(tp_size=2, ep_size=2, is_a2=True)
            dispatcher.tp_coordinator = coordinator
            dispatcher.tp_group = coordinator.device_group

            with patch.dict(os.environ, {"HCCL_OP_EXPANSION_MODE": "AIV"}):
                self.assertFalse(
                    am._is_group_sdma_eligible(dispatcher, torch.device("cpu"))
                )
            cache = get_context().get_buffer(am._SDMA_ELIGIBLE_BUFFER_KEY, dict)
            key = (id(coordinator.device_group), 0)
            self.assertEqual(cache.get(key), False)

            # Cached value persists until coordinator.destroy() evicts it.
            with patch.dict(os.environ, {"HCCL_OP_EXPANSION_MODE": ""}):
                self.assertFalse(
                    am._is_group_sdma_eligible(dispatcher, torch.device("cpu"))
                )

            coordinator.destroy()
            coordinator = None
            self.assertNotIn(key, cache)

            # reset_context() drops cached comm stream and prev_rs events cleanly.
            fake_npu = _FakeNpu()
            with patch.object(am.torch, "npu", fake_npu, create=True):
                comm = am._get_comm_stream(torch.device("cpu"))
                self.assertIs(comm, am._get_comm_stream(torch.device("cpu")))
                am._get_prev_rs_events()[0] = _FakeEvent(comm)
                self.assertIn(f"{am._COMM_STREAM_PREFIX}:0", get_resources().streams)
                reset_context()
                self.assertNotIn(f"{am._COMM_STREAM_PREFIX}:0", get_resources().streams)
                self.assertEqual(am._get_prev_rs_events(), {})
        finally:
            if coordinator is not None:
                coordinator.destroy()
            if created_dist and dist.is_initialized():
                dist.destroy_process_group()


class _CustomTopKSubclass(TopK):
    pass


class _StubGate(torch.nn.Module):
    def __init__(self, num_experts: int):
        super().__init__()
        self.num_experts = num_experts
        self.calls = 0

    def forward(self, hidden_states: torch.Tensor, forward_batch=None) -> torch.Tensor:
        self.calls += 1
        return torch.linspace(0.1, 1.0, self.num_experts, dtype=torch.float32).expand(
            hidden_states.shape[0], -1
        )


class _StubDeepSeekMoE:
    def __init__(
        self,
        *,
        experts: _StubExpertsLayer,
        topk: TopK,
        gate: _StubGate,
        routed_scaling_factor: float = 2.0,
    ):
        self.experts = experts
        self.topk = topk
        self.gate = gate
        self.is_nextn = False
        self.is_hash = False
        self.num_fused_shared_experts = 0
        self._fuse_shared_experts_inside_sbo = False
        self._shared_expert_tp1 = True
        self.shared_experts = object()
        self.routed_scaling_factor = routed_scaling_factor
        self.routed_scaling_factor_fused_in_topk = False
        self.deepep_calls = 0
        self.shared_calls = 0

    def _forward_shared_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self.shared_calls += 1
        return torch.full_like(hidden_states, 3.0)

    def forward_deepep(self, hidden_states, forward_batch, input_ids_global=None):
        self.deepep_calls += 1
        logits = self.gate(hidden_states, forward_batch=forward_batch)
        topk_out = self.topk(hidden_states, logits)
        return self.experts(hidden_states=hidden_states, topk_output=topk_out)


class TestDeepSeekShortcutInvariants(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        ov = get_context().override_server_args()
        ov.install()
        self.addCleanup(reset_context)
        self.addCleanup(ov.restore)

    def _make_topk(self, cls=TopK) -> TopK:
        topk = cls(
            top_k=2,
            layer_id=0,
            output_format=TopKOutputFormat.STANDARD,
        )
        topk.topk_config.torch_native = True
        topk._forward_method = topk.forward_cpu
        return topk

    def test_router_hook_veto_routes_once_and_nested_expert_hook_isolates_shared(self):
        dispatcher = _build_dispatcher(tp_size=2, ep_size=2, is_a2=True, num_experts=6)
        plan = am._MicrobatchPlan(world_size=2, k_chunks=2, q_len=2, quant_mode=-1)
        experts = _StubExpertsLayer(dispatcher, core_fn=lambda d: d.hidden_states)
        gate = _StubGate(num_experts=6)
        topk = self._make_topk(TopK)
        moe = _StubDeepSeekMoE(experts=experts, topk=topk, gate=gate)
        x = torch.full((4, 8), 1.5, dtype=torch.bfloat16)

        # 1. Custom TopK subclass must return None before any planner/collective call.
        sub_moe = _StubDeepSeekMoE(
            experts=experts, topk=self._make_topk(_CustomTopKSubclass), gate=gate
        )
        with (
            patch.object(am, "get_is_extend_in_batch", return_value=True),
            patch.object(
                am,
                "_plan_dense_prefill",
                side_effect=AssertionError("planner must not run for TopK subclass"),
            ),
        ):
            self.assertIsNone(am.try_allgather_microbatch_forward(sub_moe, x, None))

        # 2. A hook on moe.topk vetoes via single pre-routing vote, routes once in
        #    forward_deepep, and suppresses a redundant planner pass inside FusedMoE.
        planner_calls = [0]

        def _counting_plan(layer, hs):
            planner_calls[0] += 1
            return dispatcher, plan, [4, 4]

        hook_handle = topk.register_forward_pre_hook(lambda _m, inp: inp)
        try:
            with (
                patch.object(am, "get_is_extend_in_batch", return_value=True),
                patch.object(am, "_plan_dense_prefill", side_effect=_counting_plan),
                patch.object(am.dist, "get_rank", return_value=0),
                patch.object(
                    am, "_all_ranks_agree", side_effect=lambda ok, _d, _dev: ok
                ),
            ):
                veto_out = am.try_allgather_microbatch_forward(moe, x, None)
        finally:
            hook_handle.remove()

        self.assertIsNotNone(veto_out)
        self.assertTrue(torch.equal(veto_out, x))
        self.assertEqual(moe.deepep_calls, 1)
        self.assertEqual(gate.calls, 1)
        self.assertEqual(planner_calls[0], 1)

        # 3. Active rank executes moe.experts(...) with nn.Module hook intact; a nested
        #    try_run_allgather_microbatch inside the hook cannot steal outer shared_fn.
        gate.calls = 0
        moe.deepep_calls = 0
        nested_seen = []

        def _pipeline_stub(*, hidden_states, shared_fn, **kwargs):
            if shared_fn is not None:
                shared_fn()
            return torch.full_like(hidden_states, 2.0)

        def _experts_hook(_mod, inp, out):
            # Nested re-entry must see consumed=True and fall through cleanly.
            nested_seen.append(
                am.try_run_allgather_microbatch(
                    experts, x, topk.empty_topk_output(x.device)
                )
            )
            return out

        exp_handle = experts.register_forward_hook(_experts_hook)
        try:
            with (
                get_parallel().override(tp_group=SimpleNamespace(device_group="tp")),
                patch.object(am, "get_is_extend_in_batch", return_value=True),
                patch.object(
                    am,
                    "_plan_dense_prefill",
                    side_effect=[
                        (dispatcher, plan, [4, 4]),
                        None,  # nested re-entry falls back cleanly
                    ],
                ),
                patch.object(am.dist, "get_rank", return_value=0),
                patch.object(
                    am, "_all_ranks_agree", side_effect=lambda ok, _d, _dev: ok
                ),
                patch.object(
                    am, "_execute_microbatch_pipeline", side_effect=_pipeline_stub
                ),
            ):
                out = am.try_allgather_microbatch_forward(moe, x, None)
        finally:
            exp_handle.remove()

        # routed(2.0) * routed_scaling_factor(2.0) + shared(3.0) == 7.0
        self.assertEqual(moe.shared_calls, 1)
        self.assertEqual(nested_seen, [None])
        torch.testing.assert_close(out, torch.full_like(x, 7.0))

        # 4. Idle rank (0 rows) skips gate/shared_experts and returns empty tensor.
        gate.calls = 0
        moe.shared_calls = 0
        empty_x = torch.empty((0, 8), dtype=torch.bfloat16)
        with (
            get_parallel().override(tp_group=SimpleNamespace(device_group="tp")),
            patch.object(am, "get_is_extend_in_batch", return_value=True),
            patch.object(
                am,
                "_plan_dense_prefill",
                return_value=(dispatcher, plan, [0, 4]),
            ),
            patch.object(am.dist, "get_rank", return_value=0),
            patch.object(am, "_all_ranks_agree", side_effect=lambda ok, _d, _dev: ok),
            patch.object(
                am, "_execute_microbatch_pipeline", side_effect=_pipeline_stub
            ),
        ):
            idle_out = am.try_allgather_microbatch_forward(moe, empty_x, None)

        self.assertEqual(tuple(idle_out.shape), (0, 8))
        self.assertEqual(gate.calls, 0)
        self.assertEqual(moe.shared_calls, 0)


if __name__ == "__main__":
    unittest.main()
