"""T2 Pluggable 4-Op ExecutionBackend contract.

All model engines route tensor compute and weight loading through four
operations: ``attention``, ``linear``, ``all_reduce``, and ``load_weights``.
Default execution uses ``PyTorchSDPABackend``; serving runtimes (vLLM
PagedAttention, SGLang RadixAttention, or custom C/CUDA/ternary kernels) plug
in by implementing the same 4-op contract.
"""

from __future__ import annotations

import pathlib
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ExecutionBackend(Protocol):
    """Minimal 4-op execution backend contract."""

    name: str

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
        ...

    def linear(
        self,
        x: Any,
        weight: Any,
        bias: Any = None,
        *,
        transposed: bool = False,
    ) -> Any:
        ...

    def all_reduce(self, x: Any) -> Any:
        ...

    def load_weights(
        self,
        source: str | pathlib.Path,
        *,
        device: str = "cpu",
        dtype: Any = None,
    ) -> dict[str, Any]:
        ...


class PyTorchSDPABackend:
    """Default pure PyTorch SDPA execution backend."""

    name: str = "pytorch_sdpa"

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
        from .primitives import sdpa_attention

        return sdpa_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            is_causal=is_causal,
            scale=scale,
            sliding_window=sliding_window,
            softcap=softcap,
            past_len=past_len,
        )

    def linear(
        self,
        x: Any,
        weight: Any,
        bias: Any = None,
        *,
        transposed: bool = False,
    ) -> Any:
        from .primitives import linear_op

        return linear_op(x, weight, bias, transposed=transposed)

    def all_reduce(self, x: Any) -> Any:
        return x

    def load_weights(
        self,
        source: str | pathlib.Path,
        *,
        device: str = "cpu",
        dtype: Any = None,
    ) -> dict[str, Any]:
        from .primitives import safe_safetensors_loader

        return safe_safetensors_loader(source, device=device, dtype=dtype)
