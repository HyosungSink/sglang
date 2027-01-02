"""Baichuan ALiBi Triton score_mod parity, CUDA-graph replay, and CUDA backend/spec guards."""

import json
import math
import os
import tempfile
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention import score_mod as score_mod_module
from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
from sglang.kernels.ops.attention.extend_attention import (
    extend_attention_fwd,
    extend_attention_fwd_unified,
)
from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
)
from sglang.srt.arg_groups.overrides import (
    collect_model_override_declarations,
    validate_declarations,
)
from sglang.srt.arg_groups.pipeline import run_resolution_pipeline
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
    ResolvedAttentionBackendStr,
    _require_alibi_triton_backend,
    get_attention_backend,
    resolve_attention_backend_strs,
)
from sglang.srt.models.baichuan import BaiChuanAttention, _get_alibi_slopes
from sglang.srt.runtime_context import (
    SpawnRanks,
    create_context,
    override_platform,
    use_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.layer_ut_utils import setup_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _alibi_attention_ref(q, k, v, slopes, scale, *, prefix_len=0, causal=True):
    """Compute ALiBi attention in FP32 and cast output to q.dtype."""
    if q.shape[1] != k.shape[1]:
        group = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
    q_pos = prefix_len + torch.arange(q.shape[0], device=q.device, dtype=torch.float32)
    kv_pos = torch.arange(k.shape[0], device=q.device, dtype=torch.float32)
    scores = (
        torch.matmul(
            q.float().transpose(0, 1), k.float().transpose(0, 1).transpose(-2, -1)
        )
        * scale
    )
    if slopes is not None:
        scores = (
            scores
            - slopes.float()[:, None, None]
            * (q_pos[:, None] - kv_pos[None, :]).abs()[None]
        )
    if causal:
        scores = scores.masked_fill(
            ~(kv_pos[None, :] <= q_pos[:, None])[None], float("-inf")
        )
    return (
        torch.matmul(F.softmax(scores, dim=-1), v.float().transpose(0, 1))
        .transpose(0, 1)
        .to(q.dtype)
    )


def _alibi_decode_ref(q, k_buf, v_buf, kv_indptr, kv_indices, slopes, scale):
    out = torch.empty_like(q)
    for b in range(q.shape[0]):
        s, e = int(kv_indptr[b].item()), int(kv_indptr[b + 1].item())
        idx = kv_indices[s:e]
        out[b : b + 1] = _alibi_attention_ref(
            q[b : b + 1],
            k_buf[idx],
            v_buf[idx],
            slopes,
            scale,
            prefix_len=e - s - 1,
            causal=False,
        )
    return out


def _make_decode_state(bsz, h_q, h_kv, head_dim, pool_slots=256, max_kv_splits=4):
    q = torch.randn((bsz, h_q, head_dim), dtype=torch.bfloat16, device="cuda")
    k_buf = torch.randn(
        (pool_slots, h_kv, head_dim), dtype=torch.bfloat16, device="cuda"
    )
    v_buf = torch.randn(
        (pool_slots, h_kv, head_dim), dtype=torch.bfloat16, device="cuda"
    )
    splits = torch.full((bsz,), max_kv_splits, dtype=torch.int32, device="cuda")
    logits = torch.empty(
        (bsz, h_q, max_kv_splits, head_dim), dtype=torch.float32, device="cuda"
    )
    lse = torch.empty((bsz, h_q, max_kv_splits), dtype=torch.float32, device="cuda")
    return q, k_buf, v_buf, splits, logits, lse, torch.empty_like(q)


class _TritonExtendAdapter:
    def forward(self, q, k, v, layer, forward_batch, save_kv_cache, **kwargs):
        n = q.shape[0]
        q3 = q.view(n, layer.tp_q_head_num, layer.qk_head_dim)
        k3 = k.view(n, layer.tp_k_head_num, layer.qk_head_dim).contiguous()
        v3 = v.view(n, layer.tp_v_head_num, layer.v_head_dim).contiguous()
        o3 = torch.empty_like(q3)
        extend_attention_fwd(
            q3,
            k3,
            v3,
            o3,
            k3,
            v3,
            torch.tensor([0, n], dtype=torch.int32, device=q.device),
            torch.tensor([0, 0], dtype=torch.int32, device=q.device),
            torch.empty((0,), dtype=torch.int32, device=q.device),
            None,
            True,
            None,
            n,
            1.0,
            1.0,
            sm_scale=layer.scaling,
            **kwargs,
        )
        return o3.view(n, -1)


@unittest.skipUnless(is_cuda(), "Requires NVIDIA CUDA")
class TestBaichuanAlibiCuda(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        setup_single_process_dist(cls)
        cls.ranks = SpawnRanks(world_rank=0, gpu_id=0)

    def test_alibi_score_mod_prefill_and_chunked_prefix_parity(self):
        """Standard prefill, chunked prefix, unified extend, and paged KV match ALiBi reference."""
        torch.manual_seed(101)
        alibi_score_mod = score_mod_module.alibi_score_mod
        num_heads, head_dim, pool_slots = 40, 128, 256
        scale = 1.0 / math.sqrt(head_dim)
        slopes = _get_alibi_slopes(num_heads).to(dtype=torch.float32, device="cuda")
        aux = [slopes.view(1, 1, -1)]
        prefix_lens, extend_lens = [0, 37], [45, 29]
        total_prefix, total_extend = sum(prefix_lens), sum(extend_lens)
        total_tokens, max_len_extend = total_prefix + total_extend, max(extend_lens)

        q_ext = torch.randn(
            (total_extend, num_heads, head_dim), dtype=torch.bfloat16, device="cuda"
        )
        k_ext, v_ext = torch.randn_like(q_ext), torch.randn_like(q_ext)
        k_buf = torch.zeros(
            (pool_slots, num_heads, head_dim), dtype=torch.bfloat16, device="cuda"
        )
        v_buf = torch.zeros_like(k_buf)
        perm = torch.randperm(pool_slots, device="cuda", dtype=torch.int32)[
            :total_tokens
        ]

        prefix_idx_list, unified_idx_list, refs_alibi, refs_no_alibi = [], [], [], []
        cursor = q_cursor = 0
        for p_len, e_len in zip(prefix_lens, extend_lens):
            p_slots, e_slots = (
                perm[cursor : cursor + p_len],
                perm[cursor + p_len : cursor + p_len + e_len],
            )
            cursor += p_len + e_len
            kp = torch.randn(
                (p_len, num_heads, head_dim), dtype=torch.bfloat16, device="cuda"
            )
            vp = torch.randn_like(kp)
            qe, ke, ve = (
                q_ext[q_cursor : q_cursor + e_len],
                k_ext[q_cursor : q_cursor + e_len],
                v_ext[q_cursor : q_cursor + e_len],
            )
            q_cursor += e_len
            k_buf[p_slots], v_buf[p_slots] = kp, vp
            k_buf[e_slots], v_buf[e_slots] = ke, ve
            prefix_idx_list.append(p_slots)
            unified_idx_list.append(torch.cat([p_slots, e_slots]))
            k_full, v_full = torch.cat([kp, ke], dim=0), torch.cat([vp, ve], dim=0)
            refs_alibi.append(
                _alibi_attention_ref(
                    qe, k_full, v_full, slopes, scale, prefix_len=p_len
                )
            )
            refs_no_alibi.append(
                _alibi_attention_ref(qe, k_full, v_full, None, scale, prefix_len=p_len)
            )

        ref_alibi = torch.cat(refs_alibi, dim=0)
        self.assertGreater(
            (ref_alibi - torch.cat(refs_no_alibi, dim=0)).abs().max().item(), 0.25
        )

        qo_indptr = torch.tensor(
            [0, extend_lens[0], total_extend], dtype=torch.int32, device="cuda"
        )
        prefix_indptr = torch.tensor(
            [0, prefix_lens[0], total_prefix], dtype=torch.int32, device="cuda"
        )
        prefix_indices = torch.cat(prefix_idx_list)
        unified_indptr = torch.tensor(
            [0, prefix_lens[0] + extend_lens[0], total_tokens],
            dtype=torch.int32,
            device="cuda",
        )
        unified_indices = torch.cat(unified_idx_list)
        prefix_lens_t = torch.tensor(prefix_lens, dtype=torch.int32, device="cuda")

        for page_size in (1, 16):
            o_ext, o_uni = torch.empty_like(q_ext), torch.empty_like(q_ext)
            extend_attention_fwd(
                q_ext,
                k_ext,
                v_ext,
                o_ext,
                k_buf,
                v_buf,
                qo_indptr,
                prefix_indptr,
                prefix_indices,
                None,
                True,
                None,
                max_len_extend,
                1.0,
                1.0,
                sm_scale=scale,
                page_size=page_size,
                score_mod=alibi_score_mod,
                aux_tensors=aux,
            )
            extend_attention_fwd_unified(
                q_ext,
                o_uni,
                k_buf,
                v_buf,
                1.0,
                1.0,
                qo_indptr,
                unified_indptr,
                unified_indices,
                prefix_lens_t,
                max_len_extend,
                sm_scale=scale,
                is_causal=True,
                page_size=page_size,
                score_mod=alibi_score_mod,
                aux_tensors=aux,
            )
            torch.testing.assert_close(o_ext, ref_alibi, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(o_uni, ref_alibi, atol=2e-2, rtol=2e-2)

    def test_alibi_score_mod_decode_mha_gqa_and_sliced_slopes(self):
        """Decode attention matches ALiBi reference across MHA, padded-lane GQA, paged KV, and sliced slopes."""
        torch.manual_seed(202)
        alibi_score_mod = score_mod_module.alibi_score_mod
        head_dim, scale, seq_lens, max_kv_splits = (
            128,
            1.0 / math.sqrt(128),
            [19, 131],
            4,
        )
        total_kv = sum(seq_lens)
        for h_q, h_kv, slopes_cpu, page_size in (
            (40, 40, _get_alibi_slopes(40), 1),
            (40, 40, _get_alibi_slopes(40), 16),
            (20, 5, _get_alibi_slopes(40)[20:40], 1),
        ):
            slopes = slopes_cpu.to(dtype=torch.float32, device="cuda")
            q, k_buf, v_buf, splits, logits, lse, o = _make_decode_state(
                len(seq_lens), h_q, h_kv, head_dim
            )
            kv_indices = torch.randperm(256, device="cuda", dtype=torch.int32)[
                :total_kv
            ]
            kv_indptr = torch.tensor(
                [0, seq_lens[0], total_kv], dtype=torch.int32, device="cuda"
            )
            decode_attention_fwd(
                q,
                k_buf,
                v_buf,
                o,
                kv_indptr,
                kv_indices,
                logits,
                lse,
                splits,
                max_kv_splits,
                scale,
                1.0,
                1.0,
                page_size=page_size,
                score_mod=alibi_score_mod,
                aux_tensors=[slopes.view(1, 1, -1)],
            )
            ref = _alibi_decode_ref(
                q, k_buf, v_buf, kv_indptr, kv_indices, slopes, scale
            )
            self.assertGreater(
                (
                    ref
                    - _alibi_decode_ref(
                        q, k_buf, v_buf, kv_indptr, kv_indices, None, scale
                    )
                )
                .abs()
                .max()
                .item(),
                0.25,
            )
            torch.testing.assert_close(o, ref, atol=2e-2, rtol=2e-2)

    def test_alibi_score_mod_decode_cuda_graph_capture_and_replay(self):
        """Captured decode CUDA graph tracks updated replay sequence lengths dynamically."""
        torch.manual_seed(303)
        alibi_score_mod = score_mod_module.alibi_score_mod
        bsz, num_heads, head_dim, pool_slots, max_kv_splits = 2, 40, 128, 256, 4
        scale = 1.0 / math.sqrt(head_dim)
        slopes = _get_alibi_slopes(num_heads).to(dtype=torch.float32, device="cuda")
        aux = [slopes.view(1, 1, -1)]
        q, k_buf, v_buf, splits, logits, lse, o = _make_decode_state(
            bsz, num_heads, num_heads, head_dim
        )
        kv_indptr = torch.tensor([0, 16, 40], dtype=torch.int32, device="cuda")
        kv_indices = torch.zeros((pool_slots,), dtype=torch.int32, device="cuda")
        kv_indices[:40].copy_(
            torch.randperm(pool_slots, device="cuda", dtype=torch.int32)[:40]
        )

        def run_decode():
            decode_attention_fwd(
                q,
                k_buf,
                v_buf,
                o,
                kv_indptr,
                kv_indices,
                logits,
                lse,
                splits,
                max_kv_splits,
                scale,
                1.0,
                1.0,
                score_mod=alibi_score_mod,
                aux_tensors=aux,
            )

        run_decode()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_decode()

        q.copy_(torch.randn_like(q))
        new_lens = [48, 97]
        total_new = sum(new_lens)
        kv_indptr.copy_(
            torch.tensor([0, new_lens[0], total_new], dtype=torch.int32, device="cuda")
        )
        kv_indices[:total_new].copy_(
            torch.randperm(pool_slots, device="cuda", dtype=torch.int32)[:total_new]
        )
        o.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            o,
            _alibi_decode_ref(
                q, k_buf, v_buf, kv_indptr, kv_indices[:total_new], slopes, scale
            ),
            atol=2e-2,
            rtol=2e-2,
        )

    def test_baichuan_attention_forward_and_cuda_guards(self):
        """BaiChuanAttention.forward applies FP32 ALiBi on CUDA Triton and enforces device/backend/spec guards."""
        torch.manual_seed(404)
        hidden_size, num_heads, head_dim, seq_len = 1280, 10, 128, 64
        ctx_triton = create_context(
            ServerArgs(model_path="dummy", attention_backend="triton"),
            role="test",
            ranks=self.ranks,
        )
        with use_context(ctx_triton):
            attn = BaiChuanAttention(hidden_size, num_heads, "ALIBI", layer_id=0).to(
                device="cuda", dtype=torch.bfloat16
            )
        self.assertEqual(attn.alibi_slopes.dtype, torch.float32)
        self.assertTrue(attn.alibi_slopes.is_cuda)
        with torch.no_grad():
            attn.W_pack.weight.normal_(std=0.05)
            attn.o_proj.weight.normal_(std=1.0 / math.sqrt(hidden_size))
            hidden_states = torch.randn(
                (seq_len, hidden_size), dtype=torch.bfloat16, device="cuda"
            )
            positions = torch.arange(seq_len, device="cuda", dtype=torch.int64)
            batch = SimpleNamespace(
                forward_mode=SimpleNamespace(
                    is_extend=lambda: True, is_target_verify=lambda: False
                ),
                global_num_token_non_padded_cpu=None,
                _attn_output=None,
                mha_return_lse=False,
            )
            with forward_context(ForwardContext(_TritonExtendAdapter())):
                actual = attn(positions, hidden_states, batch)
            qkv, _ = attn.W_pack(hidden_states)
            q, k, v = [
                t.view(seq_len, num_heads, head_dim)
                for t in qkv.chunk(chunks=3, dim=-1)
            ]
            scale = 1.0 / math.sqrt(head_dim)
            ref_out, _ = attn.o_proj(
                _alibi_attention_ref(q, k, v, attn.alibi_slopes, scale).reshape(
                    seq_len, hidden_size
                )
            )
            blind_out, _ = attn.o_proj(
                _alibi_attention_ref(q, k, v, None, scale).reshape(seq_len, hidden_size)
            )
        self.assertGreater((actual - blind_out).abs().max().item(), 0.25)
        torch.testing.assert_close(actual, ref_out, atol=2e-2, rtol=2e-2)

        for bad_kwargs in (
            {"attention_backend": "triton", "speculative_algorithm": "NGRAM"},
            {"attention_backend": "triton", "speculative_algorithm": "EAGLE"},
            {
                "attention_backend": "triton",
                "speculative_algorithm": "EAGLE",
                "speculative_eagle_topk": 2,
            },
        ):
            with use_context(
                create_context(
                    ServerArgs(model_path="dummy", **bad_kwargs),
                    role="test",
                    ranks=self.ranks,
                )
            ):
                with self.assertRaises(NotImplementedError):
                    BaiChuanAttention(hidden_size, num_heads, "ALIBI", layer_id=0)

        # Allowed speculative configs, including explicit NONE and a Triton ALiBi draft
        # coexisting with a non-ALiBi FlashInfer target.
        for ok_kwargs in (
            {
                "attention_backend": "triton",
                "speculative_algorithm": "EAGLE",
                "speculative_eagle_topk": 1,
            },
            {"attention_backend": "triton", "speculative_algorithm": "NONE"},
            {
                "attention_backend": "flashinfer",
                "speculative_algorithm": "STANDALONE",
                "speculative_eagle_topk": 1,
                "speculative_draft_attention_backend": "triton",
            },
        ):
            with use_context(
                create_context(
                    ServerArgs(model_path="dummy", **ok_kwargs),
                    role="test",
                    ranks=self.ranks,
                )
            ):
                attn_ok = BaiChuanAttention(hidden_size, num_heads, "ALIBI", layer_id=0)
            self.assertIs(
                attn_ok.attn_kwargs["score_mod"], score_mod_module.alibi_score_mod
            )

        with use_context(
            create_context(
                ServerArgs(
                    model_path="dummy", device="cpu", attention_backend="torch_native"
                ),
                role="test",
                ranks=self.ranks,
            )
        ):
            attn_cpu = BaiChuanAttention(hidden_size, num_heads, "ALIBI", layer_id=0)
        self.assertEqual(attn_cpu.alibi_slopes.device.type, "cpu")
        self.assertEqual(attn_cpu.attn_kwargs, {})

        with use_context(
            create_context(
                ServerArgs(model_path="dummy", attention_backend="flashinfer"),
                role="test",
                ranks=self.ranks,
            )
        ):
            self.assertEqual(
                BaiChuanAttention(
                    hidden_size, num_heads, "ROPE", layer_id=0
                ).attn_kwargs,
                {},
            )

    def test_baichuan_model_overrides_backends_precedence_and_spec_guards(self):
        """Baichuan2-13B selects triton on CUDA, honors split-backend precedence, and guards branched speculation."""
        cfg_13b = SimpleNamespace(
            architectures=["BaichuanForCausalLM"], hidden_size=5120
        )
        cfg_7b = SimpleNamespace(
            architectures=["BaichuanForCausalLM"], hidden_size=4096
        )

        with override_platform(is_cuda=True):
            sa_default = ServerArgs(model_path="dummy")
            decls = collect_model_override_declarations(
                "BaichuanForCausalLM", sa_default, cfg_13b
            )
            validate_declarations(sa_default, decls)
            self.assertEqual(
                decls, [("_baichuan_overrides", {"attention_backend": "triton"})]
            )

            for ok_kwargs, expected in (
                ({"attention_backend": "triton"}, []),
                (
                    {
                        "attention_backend": "flashinfer",
                        "prefill_attention_backend": "triton",
                        "decode_attention_backend": "triton",
                    },
                    [],
                ),
                (
                    {"prefill_attention_backend": "triton"},
                    [("_baichuan_overrides", {"attention_backend": "triton"})],
                ),
                (
                    {
                        "attention_backend": "triton",
                        "speculative_algorithm": "EAGLE",
                        "speculative_eagle_topk": 1,
                    },
                    [],
                ),
                (
                    {"speculative_algorithm": "EAGLE"},
                    [("_baichuan_overrides", {"attention_backend": "triton"})],
                ),
                (
                    {"speculative_algorithm": "NONE"},
                    [("_baichuan_overrides", {"attention_backend": "triton"})],
                ),
            ):
                self.assertEqual(
                    collect_model_override_declarations(
                        "BaichuanForCausalLM",
                        ServerArgs(model_path="dummy", **ok_kwargs),
                        cfg_13b,
                    ),
                    expected,
                )

            for bad_kwargs in (
                {"attention_backend": "flashinfer"},
                {
                    "attention_backend": "flashinfer",
                    "prefill_attention_backend": "triton",
                },
                {"decode_attention_backend": "flashinfer"},
                {"speculative_algorithm": "NGRAM"},
                {"speculative_algorithm": "EAGLE", "speculative_eagle_topk": 2},
                {"speculative_algorithm": "UNO", "speculative_eagle_topk": 2},
            ):
                with self.assertRaises(ValueError):
                    collect_model_override_declarations(
                        "BaichuanForCausalLM",
                        ServerArgs(model_path="dummy", **bad_kwargs),
                        cfg_13b,
                    )

            for untouched_sa, cfg in (
                (ServerArgs(model_path="dummy"), cfg_7b),
                (
                    ServerArgs(model_path="dummy", attention_backend="flashinfer"),
                    cfg_7b,
                ),
                (
                    ServerArgs(
                        model_path="dummy", device="cpu", attention_backend="intel_amx"
                    ),
                    cfg_13b,
                ),
            ):
                self.assertEqual(
                    collect_model_override_declarations(
                        "BaichuanForCausalLM", untouched_sa, cfg
                    ),
                    [],
                )

            # Unset EAGLE topk reaches speculative resolution and resolves linearly (topk=1).
            with tempfile.TemporaryDirectory() as tmp:
                cfg_path = os.path.join(tmp, "config.json")
                with open(cfg_path, "w") as f:
                    json.dump(
                        {
                            "architectures": ["BaichuanForCausalLM"],
                            "model_type": "llama",
                            "hidden_size": 5120,
                            "intermediate_size": 13696,
                            "num_attention_heads": 40,
                            "num_key_value_heads": 40,
                            "num_hidden_layers": 40,
                            "vocab_size": 125696,
                            "max_position_embeddings": 4096,
                            "torch_dtype": "bfloat16",
                        },
                        f,
                    )
                sa_auto_eagle = ServerArgs(
                    model_path=tmp,
                    speculative_algorithm="EAGLE",
                    speculative_draft_model_path=tmp,
                )
                run_resolution_pipeline(sa_auto_eagle)
                view = resolved_view(sa_auto_eagle)
                self.assertEqual(attention_backends_of(view), ("triton", "triton"))
                self.assertEqual(view.speculative_eagle_topk, 1)

            # Runner backend guard: validate both target/draft roles and windowed draft KV compaction.
            def _runner(*, is_draft=True, backend="triton", device="cuda", alibi=True):
                return SimpleNamespace(
                    is_draft_worker=is_draft,
                    draft_attention_backend=backend if is_draft else None,
                    device=device,
                    model_config=SimpleNamespace(use_alibi=alibi),
                )

            with use_context(
                create_context(
                    ServerArgs(model_path="dummy", attention_backend="triton"),
                    role="test",
                    ranks=self.ranks,
                )
            ):
                # Triton target + FlashInfer ALiBi draft fails before backend construction.
                with self.assertRaises(NotImplementedError):
                    get_attention_backend(model_runner=_runner(backend="flashinfer"))
                # Non-triton target on CUDA ALiBi also fails when resolved directly.
                with self.assertRaises(NotImplementedError):
                    _require_alibi_triton_backend(
                        _runner(is_draft=False),
                        ResolvedAttentionBackendStr(
                            prefill="triton", decode="flashinfer"
                        ),
                    )
                for ok_runner in (
                    _runner(backend="triton", device="cuda", alibi=True),
                    _runner(backend="flashinfer", device="cuda", alibi=False),
                    _runner(backend="torch_native", device="cpu", alibi=True),
                ):
                    _require_alibi_triton_backend(
                        ok_runner,
                        resolve_attention_backend_strs(model_runner=ok_runner),
                    )

            # FlashInfer target + Triton ALiBi draft is accepted by the runner guard.
            with use_context(
                create_context(
                    ServerArgs(
                        model_path="dummy",
                        attention_backend="flashinfer",
                        speculative_algorithm="STANDALONE",
                        speculative_eagle_topk=1,
                        speculative_draft_attention_backend="triton",
                    ),
                    role="test",
                    ranks=self.ranks,
                )
            ):
                draft_triton = _runner(backend="triton")
                _require_alibi_triton_backend(
                    draft_triton,
                    resolve_attention_backend_strs(model_runner=draft_triton),
                )

            # Compacted sink+window draft KV indices lose logical ALiBi distances.
            with use_context(
                create_context(
                    ServerArgs(
                        model_path="dummy",
                        attention_backend="triton",
                        speculative_algorithm="STANDALONE",
                        speculative_eagle_topk=1,
                        speculative_draft_window_size=4,
                        speculative_draft_sink_size=1,
                    ),
                    role="test",
                    ranks=self.ranks,
                )
            ):
                with self.assertRaises(NotImplementedError):
                    get_attention_backend(model_runner=_runner(backend="triton"))
                # Target ALiBi runner and RoPE drafts remain allowed with draft windowing.
                for ok_runner in (
                    _runner(is_draft=False, alibi=True),
                    _runner(is_draft=True, backend="flashinfer", alibi=False),
                ):
                    _require_alibi_triton_backend(
                        ok_runner,
                        resolve_attention_backend_strs(model_runner=ok_runner),
                    )

        with override_platform(is_cuda=False):
            self.assertEqual(
                collect_model_override_declarations(
                    "BaichuanForCausalLM", ServerArgs(model_path="dummy"), cfg_13b
                ),
                [],
            )


if __name__ == "__main__":
    unittest.main()
