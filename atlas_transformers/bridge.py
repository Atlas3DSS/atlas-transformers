"""Zero-friction Hugging Face Base Bridge (strictly zero-pickle).

Loads standard Hugging Face ``config.json`` + ``*.safetensors`` directories or
in-memory ``(config_dict, state_dict)`` / live ``transformers`` model instances
into the matching atomic engine.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

from .backend import ExecutionBackend, PyTorchSDPABackend
from .engine import AtomicCausalLM, AtomicEncoder, AtomicVisionEncoder, AtomicWhisper
from .seam import AtlasSeam
from .specs import get_family_spec

AtomicModel = AtomicCausalLM | AtomicEncoder | AtomicVisionEncoder | AtomicWhisper

_ENGINE_MAP: dict[str, type] = {
    "causal_lm": AtomicCausalLM,
    "encoder": AtomicEncoder,
    "vision_encoder": AtomicVisionEncoder,
    "whisper": AtomicWhisper,
}


def from_hf_state_dict(
    config_dict: dict[str, Any],
    state_dict: dict[str, Any],
    *,
    backend: ExecutionBackend | None = None,
    seam: AtlasSeam | None = None,
) -> AtomicModel:
    """Instantiate an atomic engine directly from a config dict and in-memory tensor dict."""
    if "model_type" not in config_dict:
        raise ValueError("config_dict must define 'model_type'.")
    spec = get_family_spec(config_dict["model_type"])
    engine_cls = _ENGINE_MAP[spec["engine"]]
    return engine_cls(config_dict, state_dict, backend=backend, seam=seam)


def from_hf_model(
    hf_model: Any,
    *,
    backend: ExecutionBackend | None = None,
    seam: AtlasSeam | None = None,
) -> AtomicModel:
    """Wrap an instantiated Hugging Face model's config and tensor state_dict directly."""
    cfg = hf_model.config.to_dict() if hasattr(hf_model.config, "to_dict") else dict(hf_model.config)
    sd = {k: v.detach() for k, v in hf_model.state_dict().items()}
    return from_hf_state_dict(cfg, sd, backend=backend, seam=seam)


def _load_dir_config_and_weights(
    model_dir: str | pathlib.Path,
    *,
    backend: ExecutionBackend,
    device: str = "cpu",
    dtype: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    path = pathlib.Path(model_dir)
    cfg_path = path / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Expected Hugging Face config.json in {path}")
    config_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
    weights = backend.load_weights(path, device=device, dtype=dtype)
    return config_dict, weights


class AutoModel:
    """Drop-in zero-pickle loader dispatching across all families in registry.json."""

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_dir: str | pathlib.Path,
        *,
        backend: ExecutionBackend | None = None,
        seam: AtlasSeam | None = None,
        device: str = "cpu",
        dtype: Any = None,
    ) -> AtomicModel:
        exec_backend = backend or PyTorchSDPABackend()
        config_dict, weights = _load_dir_config_and_weights(
            pretrained_model_dir,
            backend=exec_backend,
            device=device,
            dtype=dtype,
        )
        return from_hf_state_dict(config_dict, weights, backend=exec_backend, seam=seam)


class AutoModelForCausalLM:
    """Drop-in zero-pickle loader for causal LM checkpoints (config.json + *.safetensors)."""

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_dir: str | pathlib.Path,
        *,
        backend: ExecutionBackend | None = None,
        seam: AtlasSeam | None = None,
        device: str = "cpu",
        dtype: Any = None,
    ) -> AtomicCausalLM:
        exec_backend = backend or PyTorchSDPABackend()
        config_dict, weights = _load_dir_config_and_weights(
            pretrained_model_dir,
            backend=exec_backend,
            device=device,
            dtype=dtype,
        )
        model = from_hf_state_dict(config_dict, weights, backend=exec_backend, seam=seam)
        if not isinstance(model, AtomicCausalLM):
            raise TypeError(
                f"Model type {config_dict.get('model_type')!r} resolved to {type(model).__name__}, not AtomicCausalLM."
            )
        return model
