"""Fail-closed v1.1 stack optimizations, YaRN SWA pyramid, and private JEPA seam for atlas-transformers.

General inference stack optimization rollout:
  1. Fail-closed exact-(arch, op) kernel hints matching remediated v1.1 (sm89/sm120 clean <=0.06 err,
     >=1.0x only; unmeasured arches sm70/sm75/sm80/sm86 strictly return None; confounded ops blocked).
  2. Opt-in YaRN RoPE attention mscale + monotonic per-layer SWA pyramid with hard guard blocking
     silent lossy SWA overrides on full-attention checkpoints.
  3. Toggle-OFF=0.0 reversible ExecutionBackend wrapper (`StackOptBackend`).
  4. Isolated read-only private JEPA wire validator (`atlas.jepa.v1` / `atlas.jepa.context.v1` /
     `atlas.jepa.prediction.v1`; default-OFF identity; zero raw tensors on telemetry).
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
from dataclasses import dataclass
from typing import Any

from .backend import ExecutionBackend, PyTorchSDPABackend

_ASCII_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_SUPPORTED_ARCHES = frozenset({"sm89", "sm120"})

# Exact 11 clean SM89 + 11 clean SM120 unconfounded compile/tile hints (v1.1 strict gate:
# speedup_x >= 1.0, max_abs_err <= 0.06, confound_status == "clean_microbench_hint").
_CLEAN_V11_HINTS: dict[str, dict[str, dict[str, Any]]] = {
    "sm89": {
        "fused_rmsnorm_res": {"backend": "triton", "speedup_x": 7.6702, "max_abs_err": 0.03125, "config": "BN=8192 s4 w16"},
        "kb_l2_causal_ce_chunk": {"backend": "pytorch", "speedup_x": 7.4309, "max_abs_err": 0.0, "config": "inductor_split_red_coord"},
        "fused_online_ce": {"backend": "triton", "speedup_x": 6.4161, "max_abs_err": 1e-6, "config": "BLOCK_V=8192 s1 w16"},
        "w8a16_row_dequant_gemm": {"backend": "triton", "speedup_x": 2.4622, "max_abs_err": 0.015625, "config": "64x128x32 s4 w4"},
        "kb_l2_conv2d_silu": {"backend": "pytorch", "speedup_x": 1.4150, "max_abs_err": 0.0, "config": "inductor_aggressive_fuse_nocg"},
        "e2e_block_transfer_gate": {"backend": "triton", "speedup_x": 1.3893, "max_abs_err": 0.03125, "config": "BLOCK=4096 w8"},
        "kb_l1_bmm_strided": {"backend": "pytorch", "speedup_x": 1.3750, "max_abs_err": 0.0, "config": "inductor_max_autotune_nocg"},
        "kb_l2_moe_top2_dispatch": {"backend": "pytorch", "speedup_x": 1.3200, "max_abs_err": 0.003906, "config": "inductor_max_coord_pad"},
        "kb_l2_conv2d_gn_silu": {"backend": "pytorch", "speedup_x": 1.2507, "max_abs_err": 0.0, "config": "inductor_max_autotune_nocg"},
        "gemm_swizzle": {"backend": "triton", "speedup_x": 1.2013, "max_abs_err": 0.0, "config": "64x256x32 GROUP_M=8 s3 w4"},
        "fa_causal_4k_d64_gqa1": {"backend": "flashattn", "speedup_x": 1.0926, "max_abs_err": 0.000488, "config": "BM=64 BN=32 s1 w4"},
    },
    "sm120": {
        "fused_online_ce": {"backend": "triton", "speedup_x": 7.4969, "max_abs_err": 1e-6, "config": "BLOCK_V=8192 s1 w16"},
        "kb_l2_causal_ce_chunk": {"backend": "pytorch", "speedup_x": 7.3796, "max_abs_err": 1e-6, "config": "inductor_max_autotune_nocg"},
        "fused_rmsnorm_res": {"backend": "triton", "speedup_x": 5.9487, "max_abs_err": 0.03125, "config": "BN=2048 s4 w2"},
        "kb_l1_bmm_strided": {"backend": "pytorch", "speedup_x": 2.2273, "max_abs_err": 0.0, "config": "inductor_max_autotune_nocg"},
        "kb_l2_conv2d_silu": {"backend": "pytorch", "speedup_x": 1.5281, "max_abs_err": 0.046875, "config": "inductor_split_red_coord"},
        "w8a16_row_dequant_gemm": {"backend": "triton", "speedup_x": 1.3866, "max_abs_err": 0.015625, "config": "128x128x64 s3 w8"},
        "kb_l2_moe_top2_dispatch": {"backend": "pytorch", "speedup_x": 1.2941, "max_abs_err": 0.003906, "config": "inductor_max_coord_pad"},
        "kb_l3_gqa_layer_fwd": {"backend": "pytorch", "speedup_x": 1.0809, "max_abs_err": 0.0, "config": "eager_tf32_on"},
        "e2e_transformer_train_fwdbwd": {"backend": "pytorch", "speedup_x": 1.0260, "max_abs_err": 0.0, "config": "eager_tf32_off"},
        "fa_causal_4k_d128_gqa4": {"backend": "flashattn", "speedup_x": 1.0043, "max_abs_err": 0.000488, "config": "BM=128 BN=64 s3 w8"},
        "kb_l2_rms_swiglu_mlp": {"backend": "pytorch", "speedup_x": 1.0009, "max_abs_err": 0.0, "config": "eager_tf32_off"},
    },
}


def _norm_arch(arch: str) -> str:
    return arch.lower().strip().replace("sm_", "sm").rstrip("a")


def lookup_kernel_hint(arch: str, op: str, *, enabled: bool = False) -> dict[str, Any] | None:
    """Fail-closed exact-(arch, op) compile/tile hint lookup (returns None if OFF or unmeasured)."""
    if not enabled:
        return None
    norm = _norm_arch(arch)
    if norm not in _SUPPORTED_ARCHES:
        return None
    rec = _CLEAN_V11_HINTS[norm].get(op)
    if rec is None:
        return None
    return {"arch": norm, "op": op, "confound_status": "clean_microbench_hint", **rec}


def yarn_mscale(scale_factor: float) -> float:
    """YaRN attention temperature scaling factor (Peng et al., 2023)."""
    if scale_factor <= 1.0:
        return 1.0
    return 0.1 * math.log(scale_factor) + 1.0


def build_swa_window_pyramid(n_layers: int, base_window: int = 4096, max_window: int = 32768) -> list[int]:
    """Monotonic per-layer sliding window schedule progressing toward max_window in deeper layers."""
    if n_layers <= 0 or base_window <= 0 or max_window < base_window:
        raise ValueError("invalid SWA pyramid geometry")
    windows: list[int] = []
    for i in range(n_layers):
        frac = i / max(1, n_layers - 1)
        exp = round(frac * math.log2(max_window / base_window))
        windows.append(int(min(max_window, base_window * (1 << exp))))
    return windows


@dataclass(frozen=True)
class StackOptConfig:
    enabled: bool = False
    arch: str = "cpu"
    checkpoint_is_full_attn: bool = True
    allow_lossy_swa_override: bool = False
    n_layers: int = 32
    swa_base_window: int = 4096
    swa_max_window: int = 32768
    yarn_scale_factor: float = 1.0


class StackOptBackend:
    """Toggle-OFF=0.0 reversible ExecutionBackend wrapper for opt-in YaRN SWA & v1.1 hints."""

    name: str = "atlas_stack_opt"

    def __init__(self, base: ExecutionBackend | None = None, config: StackOptConfig | None = None) -> None:
        self.base: ExecutionBackend = base if base is not None else PyTorchSDPABackend()
        self.config: StackOptConfig = config if config is not None else StackOptConfig()
        self._layer_windows: list[int] | None = None
        if self.config.enabled and (not self.config.checkpoint_is_full_attn or self.config.allow_lossy_swa_override):
            self._layer_windows = build_swa_window_pyramid(
                self.config.n_layers, self.config.swa_base_window, self.config.swa_max_window
            )

    def resolved_layer_window(self, layer_idx: int | None, explicit_window: int | None) -> int | None:
        if not self.config.enabled or explicit_window is not None or self._layer_windows is None or layer_idx is None:
            return explicit_window
        if 0 <= layer_idx < len(self._layer_windows):
            return self._layer_windows[layer_idx]
        return explicit_window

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
        if not self.config.enabled:
            return self.base.attention(
                q, k, v,
                attn_mask=attn_mask, is_causal=is_causal, scale=scale,
                sliding_window=sliding_window, softcap=softcap,
                past_len=past_len, layer_idx=layer_idx,
            )
        eff_window = self.resolved_layer_window(layer_idx, sliding_window)
        eff_scale = scale
        mscale = yarn_mscale(self.config.yarn_scale_factor)
        if mscale > 1.0:
            head_dim = int(q.shape[-1])
            base_scale = (head_dim ** -0.5) if scale is None else scale
            eff_scale = base_scale * (mscale * mscale)
        return self.base.attention(
            q, k, v,
            attn_mask=attn_mask, is_causal=is_causal, scale=eff_scale,
            sliding_window=eff_window, softcap=softcap,
            past_len=past_len, layer_idx=layer_idx,
        )

    def linear(self, x: Any, weight: Any, bias: Any = None, *, transposed: bool = False) -> Any:
        return self.base.linear(x, weight, bias, transposed=transposed)

    def all_reduce(self, x: Any) -> Any:
        return self.base.all_reduce(x)

    def load_weights(self, source: str | pathlib.Path, *, device: str = "cpu", dtype: Any = None) -> dict[str, Any]:
        return self.base.load_weights(source, device=device, dtype=dtype)


def validate_jepa_decision(
    decision: dict[str, Any],
    *,
    trusted_model_sha256: frozenset[str] | None = None,
    trusted_decision_pins: frozenset[str] | None = None,
    private_eval_enabled: bool = False,
) -> str:
    """Validate exact 11-key atlas.jepa.v1 decision; default OFF always returns reference."""
    required = {
        "schema", "modality", "architecture", "task", "reference", "challenger",
        "evidence", "selected", "model_sha256", "receipt_sha256", "live_activation",
    }
    if not isinstance(decision, dict) or set(decision.keys()) != required:
        raise ValueError("atlas.jepa.v1 requires exact 11-key set")
    if decision["schema"] != "atlas.jepa.v1" or decision["task"] != "masked_prediction":
        raise ValueError("invalid schema or task")
    if decision["live_activation"] is not False:
        raise ValueError("live_activation must be literal False")
    if (decision["modality"], decision["architecture"]) not in (
        ("image", "dense"), ("image", "looped_ternary"), ("speech", "speech16")
    ):
        raise ValueError("invalid (modality, architecture) pair")
    for k in ("reference", "challenger", "selected"):
        if not isinstance(decision[k], str) or not _ASCII_ID_RE.fullmatch(decision[k]):
            raise ValueError(f"invalid ASCII id for {k}")
    if decision["reference"] == decision["challenger"]:
        raise ValueError("reference and challenger must differ")
    ev = decision["evidence"]
    if ev not in ("T", "F", "B", "U"):
        raise ValueError("invalid evidence")
    expected_sel = decision["challenger"] if ev == "T" else decision["reference"]
    if decision["selected"] != expected_sel:
        raise ValueError("selected does not match evidence invariant")
    for k in ("model_sha256", "receipt_sha256"):
        if not isinstance(decision[k], str) or not _SHA256_RE.fullmatch(decision[k]):
            raise ValueError(f"invalid sha256 for {k}")
    if not private_eval_enabled:
        return decision["reference"]
    if trusted_model_sha256 is not None and decision["model_sha256"] not in trusted_model_sha256:
        return decision["reference"]
    canon = json.dumps(decision, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if trusted_decision_pins is not None and hashlib.sha256(canon).hexdigest() not in trusted_decision_pins:
        return decision["reference"]
    return decision["selected"]
