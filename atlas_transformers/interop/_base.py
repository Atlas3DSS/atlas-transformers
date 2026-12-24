"""Shared 4-op ExecutionBackend base for lazy serving-runtime interop adapters.

Zero import cost when optional serving engines (``vllm``, ``sglang``) or
``torch`` are not installed.
"""

from __future__ import annotations

import importlib
import pathlib
from typing import Any, Callable

CAUSAL_ARCHITECTURE_MAP: dict[str, str] = {
    "llama": "LlamaForCausalLM",
    "mistral": "MistralForCausalLM",
    "qwen2": "Qwen2ForCausalLM",
    "qwen3": "Qwen3ForCausalLM",
    "qwen3_moe": "Qwen3MoeForCausalLM",
    "mixtral": "MixtralForCausalLM",
    "gemma2": "Gemma2ForCausalLM",
    "phi3": "Phi3ForCausalLM",
    "deepseek_v3": "DeepseekV3ForCausalLM",
    "gpt2": "GPT2LMHeadModel",
    "gpt_neox": "GPTNeoXForCausalLM",
}


class _InteropBackendBase:
    """Shared base providing ``linear``, ``all_reduce``, ``load_weights``, and lazy attention dispatch."""

    name: str = "interop_base"
    _default_module: str = ""
    _default_attr_chain: tuple[str, ...] = ()
    _missing_msg: str = "Optional serving runtime is not installed."
    _all_reduce_fn: Callable[[Any], Any] | None = None

    def _resolve_attention(self, override_fn: Callable[..., Any] | None) -> Callable[..., Any]:
        if override_fn is not None:
            return override_fn
        try:
            obj: Any = importlib.import_module(self._default_module)
            for attr in self._default_attr_chain:
                obj = getattr(obj, attr)
            return obj
        except Exception as exc:
            raise RuntimeError(self._missing_msg) from exc

    def _dispatch_attention(
        self,
        override_fn: Callable[..., Any] | None,
        q: Any,
        k: Any,
        v: Any,
        *,
        attn_mask: Any = None,
        is_causal: bool = False,
        scale: float | None = None,
        sliding_window: int | None = None,
        softcap: float | None = None,
        past_len: int = 0,
        layer_idx: int | None = None,
    ) -> Any:
        fn = self._resolve_attention(override_fn)
        return fn(
            q,
            k,
            v,
            attn_mask=attn_mask,
            is_causal=is_causal,
            scale=scale,
            sliding_window=sliding_window,
            softcap=softcap,
            past_len=past_len,
            layer_idx=layer_idx,
        )

    def linear(
        self,
        x: Any,
        weight: Any,
        bias: Any = None,
        *,
        transposed: bool = False,
    ) -> Any:
        from ..primitives import linear_op

        return linear_op(x, weight, bias, transposed=transposed)

    def all_reduce(self, x: Any) -> Any:
        if self._all_reduce_fn is not None:
            return self._all_reduce_fn(x)
        return x

    def load_weights(
        self,
        source: str | pathlib.Path,
        *,
        device: str = "cpu",
        dtype: Any = None,
    ) -> dict[str, Any]:
        from ..primitives import safe_safetensors_loader

        return safe_safetensors_loader(source, device=device, dtype=dtype)
