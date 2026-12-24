"""Lazy-imported SGLang ModelRegistry plugin & RadixAttention ExecutionBackend bridge.

Zero import cost when ``sglang`` is not installed: neither ``sglang`` nor
``torch`` is imported at module import time.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable

from ._base import CAUSAL_ARCHITECTURE_MAP, _InteropBackendBase

SGLANG_ARCHITECTURE_MAP: dict[str, str] = dict(CAUSAL_ARCHITECTURE_MAP)


class SGLangRadixAttentionBackend(_InteropBackendBase):
    """4-op ExecutionBackend bridging atlas-transformers into SGLang RadixAttention."""

    name: str = "sglang_radix_attention"
    _default_module: str = "sglang.srt.layers.radix_attention"
    _default_attr_chain: tuple[str, ...] = ("RadixAttention",)
    _missing_msg: str = (
        "SGLang is not installed; install optional extra 'sglang' or pass radix_attention_fn."
    )

    def __init__(
        self,
        *,
        radix_attention_fn: Callable[..., Any] | None = None,
        all_reduce_fn: Callable[[Any], Any] | None = None,
    ) -> None:
        self._radix_attention_fn = radix_attention_fn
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
            self._radix_attention_fn,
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


def register_with_sglang(
    registry: Any | None = None,
    *,
    families: list[str] | None = None,
    model_factory: Any | None = None,
) -> list[str]:
    """Register atlas-transformers causal architectures with SGLang's ModelRegistry."""
    if registry is None:
        try:
            mod = importlib.import_module("sglang.srt.models.registry")
            registry = getattr(mod, "ModelRegistry")
        except Exception as exc:
            raise RuntimeError(
                "SGLang ModelRegistry unavailable; install 'sglang' or supply a registry object."
            ) from exc

    target_families = families if families is not None else sorted(SGLANG_ARCHITECTURE_MAP.keys())
    factory = model_factory if model_factory is not None else "atlas_transformers.bridge:AutoModelForCausalLM"
    registered: list[str] = []
    for fam in target_families:
        arch = SGLANG_ARCHITECTURE_MAP.get(fam)
        if arch is None:
            raise KeyError(f"No SGLang architecture mapping for family {fam!r}")
        if hasattr(registry, "register_model"):
            registry.register_model(arch, factory)
        elif hasattr(registry, "models") and isinstance(registry.models, dict):
            registry.models[arch] = factory
        else:
            raise TypeError("Registry object must expose register_model(arch, cls) or a .models dict.")
        registered.append(arch)
    return registered
