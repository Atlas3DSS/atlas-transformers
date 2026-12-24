"""Unit tests for the 4-State Dynamical Speculative Decode Stick (K1, K2, states, lazy import)."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import unittest

import torch

_REPO_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from atlas_transformers import (
    AtomicCausalLM,
    FourStateStickController,
    KVCache,
    NogoodTable,
    StickAction,
    StickConfig,
    StickState,
    SuffixNGramDrafter,
    from_hf_model,
    leviathan_accept_probability,
    leviathan_residual_distribution,
    mask_and_renormalize_proposal,
    speculative_generate,
)


def _make_tiny_llama_and_qwen3() -> tuple[AtomicCausalLM, AtomicCausalLM, AtomicCausalLM]:
    """Construct tiny deterministic fp32 Llama & Qwen3 target models + a perturbed Llama draft."""
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(20261224)
    llama_hf = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=128,
            hidden_size=48,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    ).eval()
    llama_target = from_hf_model(llama_hf)
    # Sharpen lm_head weights so tiny random-init models produce realistic peaked/mixed LM probabilities.
    llama_target.weights["lm_head.weight"] = llama_target.weights["lm_head.weight"] * 12.0

    # Perturbed draft model with partial agreement + deliberate rejections to exercise KV rollback & nogood.
    g = torch.Generator().manual_seed(777)
    draft_weights = {
        k: (v + 0.08 * torch.randn(v.shape, generator=g, dtype=v.dtype)) if v.is_floating_point() else v.clone()
        for k, v in llama_target.weights.items()
    }
    llama_draft = AtomicCausalLM(llama_target.config, draft_weights)

    qwen3_hf = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=128,
            hidden_size=48,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=12,
        )
    ).eval()
    qwen3_target = from_hf_model(qwen3_hf)
    qwen3_target.weights["lm_head.weight"] = qwen3_target.weights["lm_head.weight"] * 12.0
    return llama_target, llama_draft, qwen3_target


class TestSpeculativeStick(unittest.TestCase):
    """K1 greedy exactness, K2 stochastic distribution identity, 4-state transitions, lazy import."""

    def test_kv_cache_crop(self) -> None:
        cache = KVCache()
        k = torch.randn(1, 2, 7, 8)
        v = torch.randn(1, 2, 7, 8)
        cache.update(0, k, v)
        self.assertEqual(cache.seq_len(0), 7)

        cache.crop(4)
        self.assertEqual(cache.seq_len(0), 4)
        self.assertTrue(torch.equal(cache._keys[0], k[:, :, :4, :]))
        self.assertTrue(torch.equal(cache._values[0], v[:, :, :4, :]))

        cache.crop(0)
        self.assertEqual(cache.seq_len(0), 0)

        with self.assertRaises(ValueError):
            cache.crop(-1)

    def test_k1_exact_greedy_identity_neural_and_t1_drafters(self) -> None:
        llama_target, llama_draft, qwen3_target = _make_tiny_llama_and_qwen3()

        # Prompt with repeated n-grams to trigger T1 SuffixNGram matches AND rejections.
        prompt = torch.tensor([[5, 12, 19, 27, 33, 41, 5, 12, 19, 27, 99, 5, 12, 19]], dtype=torch.long)
        max_new = 24

        # 1) Llama: neural draft + T1-only across plain, static K=4, static K=8, 4state_stick
        plain_llama = speculative_generate(llama_target, prompt, max_new_tokens=max_new, policy="plain")
        self.assertEqual(len(plain_llama.token_ids), max_new)

        for label, kwargs in [
            ("static_k4_neural", dict(policy="static", static_k=4, draft_model=llama_draft)),
            ("static_k8_neural", dict(policy="static", static_k=8, draft_model=llama_draft)),
            ("4state_neural", dict(policy="4state_stick", draft_model=llama_draft)),
            ("static_k4_t1", dict(policy="static", static_k=4, draft_model=None)),
            ("static_k8_t1", dict(policy="static", static_k=8, draft_model=None)),
            ("4state_t1", dict(policy="4state_stick", draft_model=None)),
        ]:
            res = speculative_generate(llama_target, prompt, max_new_tokens=max_new, **kwargs)
            self.assertEqual(
                res.token_ids,
                plain_llama.token_ids,
                f"K1 greedy mismatch on Llama ({label})",
            )
            if "t1" in label:
                self.assertEqual(res.draft_forward_passes, 0)
            if label == "4state_neural":
                self.assertGreater(res.total_draft_tokens, 0)

        # 2) Qwen3: exact greedy match with T1 drafter + self-identical draft (100% accept streak) + perturbed draft
        plain_qwen3 = speculative_generate(qwen3_target, prompt, max_new_tokens=max_new, policy="plain")
        g = torch.Generator().manual_seed(999)
        qwen3_draft = AtomicCausalLM(
            qwen3_target.config,
            {
                k: (v + 0.06 * torch.randn(v.shape, generator=g, dtype=v.dtype)) if v.is_floating_point() else v.clone()
                for k, v in qwen3_target.weights.items()
            },
        )
        for label, kwargs in [
            ("static_k4_neural", dict(policy="static", static_k=4, draft_model=qwen3_draft)),
            ("static_k8_neural", dict(policy="static", static_k=8, draft_model=qwen3_draft)),
            ("4state_neural", dict(policy="4state_stick", draft_model=qwen3_draft)),
            ("4state_exact_self", dict(policy="4state_stick", draft_model=qwen3_target)),
            ("static_k4_t1", dict(policy="static", static_k=4, draft_model=None)),
            ("4state_t1", dict(policy="4state_stick", draft_model=None)),
        ]:
            res = speculative_generate(qwen3_target, prompt, max_new_tokens=max_new, **kwargs)
            self.assertEqual(
                res.token_ids,
                plain_qwen3.token_ids,
                f"K1 greedy mismatch on Qwen3 ({label})",
            )
            if label == "4state_exact_self":
                self.assertGreater(res.accepted_draft_tokens, 0)
                self.assertEqual(res.wasted_verify_tokens, 0)

    def test_k2_exact_stochastic_distribution_with_nogood_masking(self) -> None:
        """Exact analytical proof (zero Monte Carlo noise) that NO_GOOD masking q->q' preserves p(x)."""
        g = torch.Generator().manual_seed(20261224)
        test_cases = [
            # (vocab_size, nogood_set) including masking high-mass target tokens
            (8, {0}),
            (8, {0, 1, 2}),
            (16, {3, 7, 11, 15}),
            (32, {0, 5, 10, 15, 20, 25}),
        ]

        max_tv_diff = 0.0
        for vocab_size, nogood_set in test_cases:
            p = torch.softmax(torch.randn(vocab_size, generator=g, dtype=torch.float64) * 1.5, dim=-1)
            q_raw = torch.softmax(torch.randn(vocab_size, generator=g, dtype=torch.float64) * 1.5, dim=-1)

            q_prime, has_support = mask_and_renormalize_proposal(q_raw, nogood_set)
            self.assertTrue(has_support)
            self.assertAlmostEqual(float(q_prime.sum().item()), 1.0, places=12)
            for ng in nogood_set:
                self.assertEqual(float(q_prime[ng].item()), 0.0)

            # Exact analytical marginal output distribution over all proposed outcomes x in supp(q')
            accept_marginal = torch.zeros(vocab_size, dtype=torch.float64)
            total_reject_prob = 0.0
            for x in range(vocab_size):
                qx = float(q_prime[x].item())
                if qx <= 0.0:
                    continue
                alpha = leviathan_accept_probability(p, q_prime, x)
                accept_marginal[x] = qx * alpha
                total_reject_prob += qx * (1.0 - alpha)

            residual = leviathan_residual_distribution(p, q_prime)
            exact_out = accept_marginal + total_reject_prob * residual

            tv_diff = float(0.5 * (exact_out - p).abs().sum().item())
            max_tv_diff = max(max_tv_diff, tv_diff)
            self.assertLess(tv_diff, 1e-6)
            self.assertLess(float((exact_out - p).abs().max().item()), 1e-12)

            # Also verify exactness for T1 one-hot proposal q'(x) = 1[x == d]
            d = 2
            q_onehot = torch.zeros(vocab_size, dtype=torch.float64)
            q_onehot[d] = 1.0
            alpha_d = leviathan_accept_probability(p, q_onehot, d)
            res_oh = leviathan_residual_distribution(p, q_onehot)
            out_oh = torch.zeros(vocab_size, dtype=torch.float64)
            out_oh[d] = alpha_d
            out_oh = out_oh + (1.0 - alpha_d) * res_oh
            self.assertLess(float(0.5 * (out_oh - p).abs().sum().item()), 1e-12)

        self.assertLess(max_tv_diff, 1e-6)

        # All-support masked returns has_support=False cleanly
        q_small = torch.tensor([0.6, 0.4], dtype=torch.float64)
        _, has_support = mask_and_renormalize_proposal(q_small, {0, 1})
        self.assertFalse(has_support)

        # End-to-end stochastic speculative_generate smoke test (temperature > 0)
        llama_target, llama_draft, _ = _make_tiny_llama_and_qwen3()
        prompt = torch.tensor([[3, 7, 11, 15, 3, 7, 11]], dtype=torch.long)
        res = speculative_generate(
            llama_target,
            prompt,
            max_new_tokens=12,
            policy="4state_stick",
            draft_model=llama_draft,
            temperature=0.8,
            seed=1234,
        )
        self.assertEqual(len(res.token_ids), 12)
        self.assertTrue(all(0 <= t < 128 for t in res.token_ids))

    def test_stick_state_transitions_and_nogood_pruning(self) -> None:
        cfg = StickConfig(
            tau_nogood=0.05,
            tau_low=0.35,
            tau_high=0.75,
            h_high=2.0,
            k_likely_nogood=1,
            k_maybe_good=4,
            k_probably_good=16,
            t1_min_order=2,
            t1_max_order=6,
            t1_confident_order=3,
        )
        ctrl = FourStateStickController(cfg)

        # 1) NO_GOOD via T0 nogood hit (T1-only -> HALT_AND_FLUSH; neural -> MASK_AND_RESAMPLE)
        d_ng_t1 = ctrl.decide(nogood_hit=True, suffix_match_len=5, has_neural_proposal=False)
        self.assertEqual(d_ng_t1.state, StickState.NO_GOOD)
        self.assertEqual(d_ng_t1.action, StickAction.HALT_AND_FLUSH)
        self.assertEqual(d_ng_t1.horizon_cap, 0)

        d_ng_neu = ctrl.decide(nogood_hit=True, has_neural_proposal=True)
        self.assertEqual(d_ng_neu.state, StickState.NO_GOOD)
        self.assertEqual(d_ng_neu.action, StickAction.MASK_AND_RESAMPLE)
        self.assertEqual(d_ng_neu.horizon_cap, 0)

        d_ng_prob = ctrl.decide(nogood_hit=False, draft_prob=0.01, draft_entropy=1.0, has_neural_proposal=True)
        self.assertEqual(d_ng_prob.state, StickState.NO_GOOD)
        self.assertEqual(d_ng_prob.action, StickAction.HALT_AND_FLUSH)

        # 2) LIKELY_NO_GOOD via high entropy, low prob, ambiguous T1, or no T1 match
        d_lng_ent = ctrl.decide(draft_prob=0.50, draft_entropy=2.6, has_neural_proposal=True)
        self.assertEqual(d_lng_ent.state, StickState.LIKELY_NO_GOOD)
        self.assertEqual(d_lng_ent.horizon_cap, 1)

        d_lng_low = ctrl.decide(draft_prob=0.20, draft_entropy=1.2, has_neural_proposal=True)
        self.assertEqual(d_lng_low.state, StickState.LIKELY_NO_GOOD)
        self.assertEqual(d_lng_low.horizon_cap, 1)

        d_lng_t1_miss = ctrl.decide(suffix_match_len=0, has_neural_proposal=False)
        self.assertEqual(d_lng_t1_miss.state, StickState.LIKELY_NO_GOOD)
        self.assertEqual(d_lng_t1_miss.horizon_cap, 0)

        d_lng_t1_ambig = ctrl.decide(suffix_match_len=3, suffix_ambiguous=True, has_neural_proposal=False)
        self.assertEqual(d_lng_t1_ambig.state, StickState.LIKELY_NO_GOOD)
        self.assertEqual(d_lng_t1_ambig.horizon_cap, 1)

        # 3) MAYBE_GOOD via moderate neural prob or order-2 deterministic T1 match
        d_mg_neu = ctrl.decide(draft_prob=0.55, draft_entropy=1.2, has_neural_proposal=True)
        self.assertEqual(d_mg_neu.state, StickState.MAYBE_GOOD)
        self.assertEqual(d_mg_neu.action, StickAction.MEDIUM_HORIZON)
        self.assertEqual(d_mg_neu.horizon_cap, 4)

        d_mg_t1 = ctrl.decide(suffix_match_len=2, suffix_ambiguous=False, has_neural_proposal=False)
        self.assertEqual(d_mg_t1.state, StickState.MAYBE_GOOD)
        self.assertEqual(d_mg_t1.horizon_cap, 4)

        # 4) PROBABLY_GOOD via high neural prob or order >= 3 deterministic T1 suffix match
        d_pg_neu = ctrl.decide(draft_prob=0.90, draft_entropy=0.4, has_neural_proposal=True)
        self.assertEqual(d_pg_neu.state, StickState.PROBABLY_GOOD)
        self.assertEqual(d_pg_neu.action, StickAction.STRETCH_HORIZON)
        self.assertEqual(d_pg_neu.horizon_cap, 16)

        d_pg_t1 = ctrl.decide(suffix_match_len=4, suffix_ambiguous=False, has_neural_proposal=False)
        self.assertEqual(d_pg_t1.state, StickState.PROBABLY_GOOD)
        self.assertEqual(d_pg_t1.action, StickAction.STRETCH_HORIZON)
        self.assertEqual(d_pg_t1.horizon_cap, 16)

        # NogoodTable deterministic FIFO eviction and pruning
        ng = NogoodTable(prefix_window=3, max_entries=2)
        ng.record([1, 2, 3], 99)
        ng.record([2, 3, 4], 88)
        self.assertTrue(ng.is_nogood([0, 1, 2, 3], 99))
        self.assertFalse(ng.is_nogood([0, 1, 2, 3], 77))
        self.assertEqual(len(ng), 2)
        ng.record([3, 4, 5], 66)
        self.assertEqual(len(ng), 2)
        self.assertEqual(ng.evicted_count, 1)
        self.assertFalse(ng.is_nogood([1, 2, 3], 99))  # oldest deterministically evicted
        self.assertTrue(ng.is_nogood([2, 3, 4], 88))
        self.assertTrue(ng.is_nogood([3, 4, 5], 66))

        # SuffixNGramDrafter longest-match + ambiguity detection
        drafter = SuffixNGramDrafter(min_order=2, max_order=5)
        drafter.update([10, 20, 30, 40, 50, 10, 20, 99, 10, 20, 30])
        m3 = drafter.match_next([10, 20, 30])
        self.assertIsNotNone(m3)
        assert m3 is not None
        self.assertEqual(m3.match_len, 3)
        self.assertEqual(m3.token_id, 40)
        self.assertFalse(m3.ambiguous)

        m2 = drafter.match_next([7, 10, 20])
        self.assertIsNotNone(m2)
        assert m2 is not None
        self.assertEqual(m2.match_len, 2)
        self.assertTrue(m2.ambiguous)

        # End-to-end Nogood pruning during generation:
        # Target deterministically cycles 1 -> 2 -> 3 -> 4 -> 1.
        # Stubborn neural draft always puts top mass on 99 (bad) and 2nd mass on 4 (good) after token 3.
        # First pass at [1, 2, 3]: draft proposes 99 -> target rejects -> Nogood records ([1, 2, 3], 99).
        # Subsequent passes at [1, 2, 3]: Nogood fires NO_GOOD, masks 99 from q->q', proposes 4 -> ACCEPTED!
        class _CycleModel:
            def __init__(self, *, stubborn_bad_after_3: bool = False, vocab: int = 128) -> None:
                self.stubborn_bad_after_3 = stubborn_bad_after_3
                self.vocab = vocab

            def __call__(self, input_ids: torch.Tensor, *, past_key_values=None, use_cache: bool = False):
                bsz, slen = input_ids.shape
                if past_key_values is not None:
                    dummy = torch.zeros(bsz, 1, slen, 1)
                    past_key_values.update(0, dummy, dummy)
                logits = torch.full((bsz, slen, self.vocab), -10.0)
                for idx in range(slen):
                    tok = int(input_ids[0, idx].item())
                    nxt = {1: 2, 2: 3, 3: 4, 4: 1}.get(tok, 1)
                    if self.stubborn_bad_after_3 and tok == 3:
                        logits[0, idx, 99] = 8.0
                        logits[0, idx, 4] = 6.0
                    else:
                        logits[0, idx, nxt] = 10.0
                return type("Out", (), {"logits": logits})()

        mock_target = _CycleModel(stubborn_bad_after_3=False)
        mock_draft = _CycleModel(stubborn_bad_after_3=True)
        # Prompt ends in [1, 2] so prefill emits 3 -> seq ends in [1, 2, 3] with zero prior [1, 2, 3] match.
        prompt = torch.tensor([[8, 9, 1, 2]], dtype=torch.long)
        res_plain = speculative_generate(mock_target, prompt, max_new_tokens=16, policy="plain")
        res_stick = speculative_generate(
            mock_target,
            prompt,
            max_new_tokens=16,
            policy="4state_stick",
            draft_model=mock_draft,
            stick_config=StickConfig(nogood_prefix_window=3, t1_min_order=6, t1_max_order=6, t1_confident_order=6),
        )
        self.assertEqual(res_stick.token_ids, res_plain.token_ids)
        self.assertGreaterEqual(res_stick.nogood_recorded, 1)
        self.assertGreaterEqual(res_stick.nogood_hits, 1)
        self.assertGreaterEqual(res_stick.state_histogram[StickState.NO_GOOD.value], 1)

    def test_k2_end_to_end_speculative_generate_zero_selection_bias(self) -> None:
        """End-to-end stochastic regression test reproducing BA_SPECULATIVE Case A (step=0 tau_nogood)
        and Case B (step=1 horizon_cap <= step): verifies speculative_generate(policy='4state_stick',
        temperature=1.0) preserves exact target marginal P(y=1) == 0.50 with zero selection bias."""
        import math

        class _Const2TokModel:
            def __init__(self, probs: list[float]) -> None:
                self._logits = torch.tensor([math.log(probs[0]), math.log(probs[1])], dtype=torch.float32)

            def __call__(self, input_ids: torch.Tensor, use_cache: bool = False, past_key_values=None):
                b, s = input_ids.shape
                logits = self._logits.view(1, 1, 2).expand(b, s, 2).clone()
                return type("Out", (), {"logits": logits})()

        prompt = torch.tensor([[0]], dtype=torch.long)
        # Case A: q=[0.18, 0.82], p=[0.5, 0.5], tau_nogood=0.20 (previously biased to 0.59, z=16.6).
        # max_new_tokens=3 ensures prefill (1 tok) leaves remaining=2 -> max_draft_budget=1 (drafts step=0).
        target_a = _Const2TokModel([0.5, 0.5])
        draft_a = _Const2TokModel([0.18, 0.82])
        cfg_a = StickConfig(tau_nogood=0.20, tau_low=0.35, tau_high=0.75, h_high=2.0, k_likely_nogood=1, t1_min_order=6, t1_max_order=6, t1_confident_order=6)
        n_a = 2000
        ones_a = 0
        drafted_a = 0
        for i in range(n_a):
            res = speculative_generate(
                target_a, prompt, max_new_tokens=3, policy="4state_stick",
                draft_model=draft_a, temperature=1.0, stick_config=cfg_a, seed=1000 + i,
            )
            ones_a += int(res.token_ids[1] == 1)
            drafted_a += res.neural_draft_tokens
        self.assertGreater(drafted_a, 0, "Case A must actually draft tokens at step=0")
        p_hat_a = ones_a / n_a
        z_a = abs(p_hat_a - 0.5) / math.sqrt(0.25 / n_a)
        self.assertLess(z_a, 3.5, f"Case A stochastic bias detected: p_hat={p_hat_a:.4f}, z={z_a:.2f}")

        # Case B: q=[0.30, 0.70], p=[0.5, 0.5], default StickConfig at step=1 (previously biased to 0.65, z=21.2).
        # max_new_tokens=4 ensures prefill (1 tok) leaves remaining=3 -> max_draft_budget=2 (reaches step=1).
        target_b = _Const2TokModel([0.5, 0.5])
        draft_b = _Const2TokModel([0.30, 0.70])
        cfg_b = StickConfig(tau_nogood=0.05, tau_low=0.35, tau_high=0.75, h_high=2.0, k_likely_nogood=1, t1_min_order=6, t1_max_order=6, t1_confident_order=6)
        n_b = 2000
        ones_b = 0
        drafted_b = 0
        for i in range(n_b):
            res = speculative_generate(
                target_b, prompt, max_new_tokens=4, policy="4state_stick",
                draft_model=draft_b, temperature=1.0, stick_config=cfg_b, seed=5000 + i,
            )
            ones_b += int(res.token_ids[2] == 1)
            drafted_b += res.neural_draft_tokens
        self.assertGreater(drafted_b, n_b, "Case B must actually draft tokens at step=1 (>1 draft/trial)")
        p_hat_b = ones_b / n_b
        z_b = abs(p_hat_b - 0.5) / math.sqrt(0.25 / n_b)
        self.assertLess(z_b, 3.5, f"Case B stochastic bias detected: p_hat={p_hat_b:.4f}, z={z_b:.2f}")

    def test_lazy_import_unaffected(self) -> None:
        code = (
            "import sys, atlas_transformers; "
            "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
            "assert 'speculative_generate' in atlas_transformers.__all__; "
            "assert 'StickState' in atlas_transformers.__all__; "
            "print('OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "OK")


if __name__ == "__main__":
    unittest.main()
