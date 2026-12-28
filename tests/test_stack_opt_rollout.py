"""Tests for fail-closed v1.1 stack optimizations, YaRN SWA guardrails, and JEPA seam."""

from __future__ import annotations

import hashlib
import json
import math
import unittest

import torch

from atlas_transformers.backend import PyTorchSDPABackend
from atlas_transformers.stack_opt import (
    StackOptBackend,
    StackOptConfig,
    build_swa_window_pyramid,
    lookup_kernel_hint,
    validate_jepa_decision,
    yarn_mscale,
)


class TestStackOptRollout(unittest.TestCase):
    def test_fail_closed_unmeasured_arches_and_toggle_off(self) -> None:
        self.assertIsNone(lookup_kernel_hint("sm89", "fused_online_ce", enabled=False))
        for arch in ("sm70", "sm_70", "sm75", "sm80", "sm86", "sm90", "cpu"):
            self.assertIsNone(lookup_kernel_hint(arch, "fused_online_ce", enabled=True))
        for confounded in ("fa_swa_w4k_t16k_d64_gqa4", "flash_decode_splitkv_65536_d128", "kb_l2_fused_adamw_step"):
            self.assertIsNone(lookup_kernel_hint("sm89", confounded, enabled=True))
            self.assertIsNone(lookup_kernel_hint("sm120", confounded, enabled=True))
        h = lookup_kernel_hint("sm89", "fused_online_ce", enabled=True)
        self.assertIsNotNone(h)
        assert h is not None
        self.assertLessEqual(h["max_abs_err"], 0.06)
        self.assertGreaterEqual(h["speedup_x"], 1.0)

    def test_toggle_off_exact_bit_identity(self) -> None:
        torch.manual_seed(0)
        q = torch.randn(1, 4, 16, 32)
        k = torch.randn(1, 4, 16, 32)
        v = torch.randn(1, 4, 16, 32)
        base = PyTorchSDPABackend()
        wrapped = StackOptBackend(base, StackOptConfig(enabled=False))
        out_base = base.attention(q, k, v, is_causal=True, layer_idx=0)
        out_wrap = wrapped.attention(q, k, v, is_causal=True, layer_idx=0)
        self.assertTrue(torch.equal(out_base, out_wrap))

    def test_full_attn_checkpoint_blocks_lossy_swa_override(self) -> None:
        wrapped = StackOptBackend(
            config=StackOptConfig(
                enabled=True,
                checkpoint_is_full_attn=True,
                allow_lossy_swa_override=False,
                n_layers=4,
                swa_base_window=8192,
                swa_max_window=32768,
            )
        )
        self.assertIsNone(wrapped.resolved_layer_window(0, None))
        swa_native = StackOptBackend(
            config=StackOptConfig(
                enabled=True,
                checkpoint_is_full_attn=False,
                n_layers=4,
                swa_base_window=8192,
                swa_max_window=32768,
            )
        )
        self.assertEqual(swa_native.resolved_layer_window(0, None), 8192)
        self.assertEqual(swa_native.resolved_layer_window(3, None), 32768)
        self.assertAlmostEqual(yarn_mscale(8.0), 0.1 * math.log(8.0) + 1.0, places=12)
        self.assertEqual(build_swa_window_pyramid(4, 8192, 32768), [8192, 16384, 16384, 32768])

    def test_jepa_decision_default_off_and_pinning(self) -> None:
        dec = {
            "schema": "atlas.jepa.v1",
            "modality": "image",
            "architecture": "dense",
            "task": "masked_prediction",
            "reference": "recompute",
            "challenger": "exact_reuse",
            "evidence": "T",
            "selected": "exact_reuse",
            "model_sha256": "a" * 64,
            "receipt_sha256": "b" * 64,
            "live_activation": False,
        }
        pin = hashlib.sha256(json.dumps(dec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(validate_jepa_decision(dec, private_eval_enabled=False), "recompute")
        self.assertEqual(
            validate_jepa_decision(
                dec,
                trusted_model_sha256=frozenset({"a" * 64}),
                trusted_decision_pins=frozenset({pin}),
                private_eval_enabled=True,
            ),
            "exact_reuse",
        )
        self.assertEqual(
            validate_jepa_decision(
                dec,
                trusted_model_sha256=frozenset({"f" * 64}),
                trusted_decision_pins=frozenset({pin}),
                private_eval_enabled=True,
            ),
            "recompute",
        )
        with self.assertRaises(ValueError):
            validate_jepa_decision(dict(dec, live_activation=True))


if __name__ == "__main__":
    unittest.main()
