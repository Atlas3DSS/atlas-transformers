"""Universal Atlas Extension Seam (Toggle-OFF == 0.0 bit-exact identity).

Provides ONE uniform hook registry across every architecture in
``specs/registry.json`` without importing ``torch``. When ``enabled=False``
(the default), execution engines skip hook dispatch with a single boolean
check, introducing zero tensor allocations and bit-exact ``max_abs_diff == 0.0``
relative to an unhooked forward pass.

When enabled, compatible research modules (Molt/Bolt dynamic compression,
T0 Verified Ledger injection, T1 N-Gram/Trie caches, T2 ternary kernels,
LFG (Language Falsification Generator) seams, or Stanford Hazy Research
Plato's Key residual adapters) attach through the six canonical hook points.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

HOOK_POINTS: tuple[str, ...] = (
    "pre_norm",
    "post_rope",
    "kv_cache",
    "post_attn",
    "mlp_or_moe_residual",
    "pre_lm_head",
)


@dataclasses.dataclass(frozen=True)
class HookContext:
    """Metadata passed to an active seam callback."""

    family: str
    hook_point: str
    layer_idx: int | None = None
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)


HookFn = Callable[[Any, HookContext], Any]


class AtlasSeam:
    """Opt-in universal extension seam; strictly disabled by default."""

    def __init__(self, *, enabled: bool = False) -> None:
        self._enabled: bool = bool(enabled)
        self._hooks: dict[str, list[tuple[str, HookFn]]] = {hp: [] for hp in HOOK_POINTS}

    @property
    def enabled(self) -> bool:
        return self._enabled

    def enable(self) -> None:
        self._enabled = True

    def disable(self) -> None:
        self._enabled = False

    def register(self, hook_point: str, fn: HookFn, *, name: str | None = None) -> str:
        """Attach ``fn(value, ctx) -> value`` to a canonical hook point."""
        if hook_point not in self._hooks:
            raise ValueError(
                f"Unknown hook_point {hook_point!r}. Expected one of {HOOK_POINTS}."
            )
        hook_id = name or f"{hook_point}:{len(self._hooks[hook_point])}"
        self._hooks[hook_point].append((hook_id, fn))
        return hook_id

    def unregister(self, hook_point: str, name: str) -> bool:
        """Remove a registered hook by name. Returns True if removed."""
        if hook_point not in self._hooks:
            return False
        before = len(self._hooks[hook_point])
        self._hooks[hook_point] = [(n, fn) for n, fn in self._hooks[hook_point] if n != name]
        return len(self._hooks[hook_point]) < before

    def clear(self, hook_point: str | None = None) -> None:
        if hook_point is None:
            for hp in HOOK_POINTS:
                self._hooks[hp].clear()
        elif hook_point in self._hooks:
            self._hooks[hook_point].clear()
        else:
            raise ValueError(f"Unknown hook_point {hook_point!r}.")

    def has_hooks(self, hook_point: str) -> bool:
        return self._enabled and bool(self._hooks.get(hook_point))

    def apply(
        self,
        hook_point: str,
        value: Any,
        *,
        family: str,
        layer_idx: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Any:
        """Run all callbacks on ``hook_point`` if enabled; otherwise return ``value`` untouched."""
        if not self._enabled:
            return value
        callbacks = self._hooks.get(hook_point)
        if not callbacks:
            return value
        ctx = HookContext(
            family=family,
            hook_point=hook_point,
            layer_idx=layer_idx,
            extra=extra or {},
        )
        out = value
        for _, fn in callbacks:
            out = fn(out, ctx)
        return out
