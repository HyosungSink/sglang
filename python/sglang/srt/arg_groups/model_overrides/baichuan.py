"""Config-time override declarations for baichuan."""

from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    attention_backends_of,
    resolving_view,
)
from sglang.srt.runtime_context import get_platform


@_register_for("BaichuanForCausalLM")
def _baichuan_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    # Baichuan-7B / Baichuan2-7B (hidden_size == 4096) use RoPE; only 13B uses ALiBi.
    if (
        hf_config.hidden_size == 4096
        or (cfg.device is not None and not cfg.device.startswith("cuda"))
        or not get_platform().is_cuda
    ):
        return {}

    prefill, decode = attention_backends_of(cfg)
    if prefill not in (None, "triton") or decode not in (None, "triton"):
        raise ValueError(
            "Baichuan ALiBi on CUDA only supports the 'triton' attention backend; "
            f"got prefill={prefill!r}, decode={decode!r}."
        )

    algo = (cfg.speculative_algorithm or "").upper()
    if algo == "NGRAM":
        raise ValueError(
            "Baichuan ALiBi on CUDA does not support NGRAM speculative decoding."
        )
    if algo not in ("", "NONE") and cfg.speculative_eagle_topk not in (None, 1):
        raise ValueError(
            "Baichuan ALiBi on CUDA does not support branched speculative "
            f"verification (speculative_algorithm={cfg.speculative_algorithm!r}, "
            f"speculative_eagle_topk={cfg.speculative_eagle_topk!r}); "
            "use linear verification (speculative_eagle_topk=1)."
        )

    return (
        {"attention_backend": "triton"} if (prefill is None or decode is None) else {}
    )
