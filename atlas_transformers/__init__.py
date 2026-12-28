"""atlas-transformers: from-zero declarative transformer runtime.

Top-level import is pure Python stdlib (<15 ms cold import) and never eagerly
imports ``torch``, ``vllm``, or ``sglang``. Execution modules load lazily on
first attribute access.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .seam import HOOK_POINTS, AtlasSeam, HookContext, HookFn
from .specs import get_family_spec, list_families, load_registry

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ExecutionBackend": (".backend", "ExecutionBackend"),
    "PyTorchSDPABackend": (".backend", "PyTorchSDPABackend"),
    "AtomicCausalLM": (".engine", "AtomicCausalLM"),
    "AtomicEncoder": (".engine", "AtomicEncoder"),
    "AtomicVisionEncoder": (".engine", "AtomicVisionEncoder"),
    "AtomicWhisper": (".engine", "AtomicWhisper"),
    "AutoModel": (".bridge", "AutoModel"),
    "AutoModelForCausalLM": (".bridge", "AutoModelForCausalLM"),
    "from_hf_model": (".bridge", "from_hf_model"),
    "from_hf_state_dict": (".bridge", "from_hf_state_dict"),
    "KVCache": (".primitives", "KVCache"),
    "safe_safetensors_loader": (".primitives", "safe_safetensors_loader"),
    "VLLMPagedAttentionBackend": (".interop.vllm_adapter", "VLLMPagedAttentionBackend"),
    "register_with_vllm": (".interop.vllm_adapter", "register_with_vllm"),
    "SGLangRadixAttentionBackend": (".interop.sglang_adapter", "SGLangRadixAttentionBackend"),
    "register_with_sglang": (".interop.sglang_adapter", "register_with_sglang"),
    "StickState": (".speculative", "StickState"),
    "StickAction": (".speculative", "StickAction"),
    "StickConfig": (".speculative", "StickConfig"),
    "StickDecision": (".speculative", "StickDecision"),
    "SuffixMatch": (".speculative", "SuffixMatch"),
    "SpeculativeResult": (".speculative", "SpeculativeResult"),
    "NogoodTable": (".speculative", "NogoodTable"),
    "SuffixNGramDrafter": (".speculative", "SuffixNGramDrafter"),
    "FourStateStickController": (".speculative", "FourStateStickController"),
    "mask_and_renormalize_proposal": (".speculative", "mask_and_renormalize_proposal"),
    "leviathan_accept_probability": (".speculative", "leviathan_accept_probability"),
    "leviathan_residual_distribution": (".speculative", "leviathan_residual_distribution"),
    "speculative_generate": (".speculative", "speculative_generate"),
    "StackOptConfig": (".stack_opt", "StackOptConfig"),
    "StackOptBackend": (".stack_opt", "StackOptBackend"),
    "lookup_kernel_hint": (".stack_opt", "lookup_kernel_hint"),
    "yarn_mscale": (".stack_opt", "yarn_mscale"),
    "build_swa_window_pyramid": (".stack_opt", "build_swa_window_pyramid"),
    "validate_jepa_decision": (".stack_opt", "validate_jepa_decision"),
}

__all__ = [
    "__version__",
    "HOOK_POINTS",
    "AtlasSeam",
    "HookContext",
    "HookFn",
    "get_family_spec",
    "list_families",
    "load_registry",
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
