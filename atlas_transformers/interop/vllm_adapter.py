"""Lazy-imported vLLM ModelRegistry plugin & PagedAttention ExecutionBackend bridge.

Zero import cost when ``vllm`` is not installed: neither ``vllm`` nor ``torch``
is imported at module import time.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable

from ._base import CAUSAL_ARCHITECTURE_MAP, _InteropBackendBase

VLLM_ARCHITECTURE_MAP: dict[str, str] = dict(CAUSAL_ARCHITECTURE_MAP)


class VLLMPagedAttentionBackend(_InteropBackendBase):
    """4-op ExecutionBackend bridging atlas-transformers into vLLM PagedAttention."""

    name: str = "vllm_paged_attention"
    _default_module: str = "vllm.attention.ops.paged_attn"
    _default_attr_chain: tuple[str, ...] = ("PagedAttention", "forward_decode")
    _missing_msg: str = (
        "vLLM is not installed; install optional extra 'vllm' or pass paged_attention_fn."
    )

    def __init__(
        self,
        *,
        paged_attention_fn: Callable[..., Any] | None = None,
        all_reduce_fn: Callable[[Any], Any] | None = None,
    ) -> None:
        self._paged_attention_fn = paged_attention_fn
        self._all_reduce_fn = all_reduce_fn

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
        return self._dispatch_attention(
            self._paged_attention_fn,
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
