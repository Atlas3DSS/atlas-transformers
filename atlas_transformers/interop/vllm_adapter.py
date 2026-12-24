"""Lazy-imported vLLM ModelRegistry plugin & PagedAttention ExecutionBackend bridge.

Zero import cost when ``vllm`` is not installed: neither ``vllm`` nor ``torch``
is imported at module import time.
"""

from __future__ import annotations

import importlib
import pathlib
from typing import Any, Callable

VLLM_ARCHITECTURE_MAP: dict[str, str] = {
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


class VLLMPagedAttentionBackend:
    """4-op ExecutionBackend bridging atlas-transformers into vLLM PagedAttention."""

    name: str = "vllm_paged_attention"

    def __init__(
        self,
        *,
        paged_attention_fn: Callable[..., Any] | None = None,
        all_reduce_fn: Callable[[Any], Any] | None = None,
    ) -> None:
        self._paged_attention_fn = paged_attention_fn
        self._all_reduce_fn = all_reduce_fn

    def _resolve_paged_attention(self) -> Callable[..., Any]:
        if self._paged_attention_fn is not None:
            return self._paged_attention_fn
        try:
            mod = importlib.import_module("vllm.attention.ops.paged_attn")
            return getattr(mod, "PagedAttention").forward_decode
        except Exception as exc:
            raise RuntimeError(
                "vLLM is not installed; install optional extra 'vllm' or pass paged_attention_fn."
            ) from exc

    def attention(
        self,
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
        fn = self._resolve_paged_attention()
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


def register_with_vllm(
    registry: Any | None = None,
    *,
    families: list[str] | None = None,
    model_factory: Any | None = None,
) -> list[str]:
    """Register atlas-transformers causal architectures with vLLM's ModelRegistry."""
    if registry is None:
        try:
            mod = importlib.import_module("vllm.model_executor.models")
            registry = getattr(mod, "ModelRegistry")
        except Exception as exc:
            raise RuntimeError(
                "vLLM ModelRegistry unavailable; install 'vllm' or supply a registry object."
            ) from exc

    target_families = families if families is not None else sorted(VLLM_ARCHITECTURE_MAP.keys())
    factory = model_factory if model_factory is not None else "atlas_transformers.bridge:AutoModelForCausalLM"
    registered: list[str] = []
    for fam in target_families:
        arch = VLLM_ARCHITECTURE_MAP.get(fam)
        if arch is None:
            raise KeyError(f"No vLLM architecture mapping for family {fam!r}")
        registry.register_model(arch, factory)
        registered.append(arch)
    return registered
