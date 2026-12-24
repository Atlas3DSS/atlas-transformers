"""Lazy serving-runtime interop adapters (vLLM PagedAttention & SGLang RadixAttention)."""

from .sglang_adapter import SGLangRadixAttentionBackend, register_with_sglang
from .vllm_adapter import VLLMPagedAttentionBackend, register_with_vllm

__all__ = [
    "VLLMPagedAttentionBackend",
    "register_with_vllm",
    "SGLangRadixAttentionBackend",
    "register_with_sglang",
]
