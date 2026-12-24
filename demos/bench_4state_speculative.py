"""Live Falsification Benchmark: 4-State Dynamical Speculative Decode Stick.

Runs two empirical falsification suites and writes ``evidence/speculative_4state_benchmark.json``:
  1. Real ``Qwen/Qwen3-4B`` (4.02B params, bfloat16, CPU, read-only local HF cache)
     comparing ``plain_target``, ``static_k4``, ``static_k8``, and ``4state_stick``
     using zero-extra-weight ``T1 SuffixNGram + T0 Nogood`` across all 3 preregistered
     prompt classes:
       - ``high_redundancy_code_edit``
       - ``math_formula_continuation``
       - ``high_entropy_novel_branching``
  2. Neural-draft-vs-target pair on small ``AtomicCausalLM`` checkpoints across 3
     controlled entropy/agreement regimes comparing the exact same 4 arms.

Never hardcodes operator home directories or stores local filesystem paths in output JSON.
"""

from __future__ import annotations

import argparse
import gc
import json
import pathlib
import sys
import time
from typing import Any

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atlas_transformers import (
    AtomicCausalLM,
    AutoModelForCausalLM,
    SpeculativeResult,
    StickConfig,
    StickState,
    from_hf_model,
    speculative_generate,
)
from demos.run_family_demos import DEFAULT_CHECKPOINTS, _count_params, _resolve_snapshot
from scripts.measure_receipt import _collect_hardware_info

PROMPT_SUITE: list[dict[str, str]] = [
    {
        "workload": "high_redundancy_code_edit",
        "prompt": (
            "Rewrite the following Python function identically, changing only the variable name "
            "`result` to `output`:\n\n"
            "```python\n"
            "def normalize_vector(values, eps=1e-8):\n"
            "    total = 0.0\n"
            "    for item in values:\n"
            "        total += item * item\n"
            "    scale = (total ** 0.5) + eps\n"
            "    result = [item / scale for item in values]\n"
            "    return result\n"
            "```\n\n"
            "Updated function:\n"
            "```python\n"
            "def normalize_vector(values, eps=1e-8):\n"
        ),
    },
    {
        "workload": "math_formula_continuation",
        "prompt": (
            "Binomial expansion table:\n"
            "(a + b)^2 = a^2 + 2*a*b + b^2\n"
            "(a + b)^3 = a^3 + 3*a^2*b + 3*a*b^2 + b^3\n"
            "(a + b)^4 = a^4 + 4*a^3*b + 6*a^2*b^2 + 4*a*b^3 + b^4\n"
            "(a + b)^5 ="
        ),
    },
    {
        "workload": "high_entropy_novel_branching",
        "prompt": (
            "In the winter of 1843, the harbor master of Bergen recorded an unusual tide in the "
            "northern channel, and the sailors of the merchant fleet noticed that the barometer "
            "fell sharply before dawn. Switching topics completely to modern deep-sea hydrothermal "
            "vent biology in the Pacific Ocean, a marine biologist explains the main mechanism:"
        ),
    },
]

ARMS: list[tuple[str, str, int]] = [
    ("plain_target", "plain", 0),
    ("static_k4", "static", 4),
    ("static_k8", "static", 8),
    ("4state_stick", "4state_stick", 0),
]


def _serialize_arm(
    arm_name: str,
    res: SpeculativeResult,
    ref_tokens: list[int],
    decoded_text: str | None = None,
) -> dict[str, Any]:
    matches = sum(1 for a, b in zip(res.token_ids, ref_tokens) if a == b)
    exact_match = res.token_ids == ref_tokens
    row: dict[str, Any] = {
        "arm": arm_name,
        "policy": res.policy,
        "exact_match_vs_plain": exact_match,
        "token_match_count": matches,
        "total_generated_tokens": res.total_generated_tokens,
        "token_match_rate": round(float(matches) / float(max(1, len(ref_tokens))), 6),
        "target_forward_passes": res.target_forward_passes,
        "decode_target_passes": res.decode_target_passes,
        "draft_forward_passes": res.draft_forward_passes,
        "t1_draft_tokens": res.t1_draft_tokens,
        "neural_draft_tokens": res.neural_draft_tokens,
        "total_draft_tokens": res.total_draft_tokens,
        "accepted_draft_tokens": res.accepted_draft_tokens,
        "decode_verify_tokens_processed": res.decode_verify_tokens_processed,
        "decode_accepted_tokens": res.decode_accepted_tokens,
        "wasted_verify_tokens": res.wasted_verify_tokens,
        "verify_efficiency": round(res.verify_efficiency, 6),
        "accepted_per_target_step": round(res.accepted_per_target_step, 6),
        "decode_accepted_per_target_step": round(res.decode_accepted_per_target_step, 6),
        "state_histogram": dict(res.state_histogram),
        "nogood_hits": res.nogood_hits,
        "nogood_recorded": res.nogood_recorded,
        "wall_time_s": round(res.wall_time_s, 4),
    }
    if decoded_text is not None:
        row["decoded_text"] = decoded_text
    return row


def _aggregate_suite(workloads_out: list[dict[str, Any]]) -> dict[str, Any]:
    by_arm: dict[str, dict[str, Any]] = {}
    for arm_name, _, _ in ARMS:
        rows = [w["arms"][arm_name] for w in workloads_out]
        tot_dec_acc = sum(r["decode_accepted_tokens"] for r in rows)
        tot_dec_proc = sum(r["decode_verify_tokens_processed"] for r in rows)
        tot_wasted = sum(r["wasted_verify_tokens"] for r in rows)
        tot_gen = sum(r["total_generated_tokens"] for r in rows)
        tot_tgt_passes = sum(r["target_forward_passes"] for r in rows)
        tot_dec_passes = sum(r["decode_target_passes"] for r in rows)
        tot_draft_passes = sum(r["draft_forward_passes"] for r in rows)
        tot_wall = sum(r["wall_time_s"] for r in rows)
        tot_matches = sum(r["token_match_count"] for r in rows)
        all_exact = all(r["exact_match_vs_plain"] for r in rows)
        agg_hist = {s.value: sum(r["state_histogram"].get(s.value, 0) for r in rows) for s in StickState}
        by_arm[arm_name] = {
            "exact_match_all_workloads": all_exact,
            "total_token_matches": tot_matches,
            "total_generated_tokens": tot_gen,
            "token_match_rate": round(float(tot_matches) / float(max(1, tot_gen)), 6),
            "total_target_forward_passes": tot_tgt_passes,
            "total_decode_target_passes": tot_dec_passes,
            "total_draft_forward_passes": tot_draft_passes,
            "total_decode_verify_tokens_processed": tot_dec_proc,
            "total_decode_accepted_tokens": tot_dec_acc,
            "total_wasted_verify_tokens": tot_wasted,
            "pooled_verify_efficiency": round(float(tot_dec_acc) / float(max(1, tot_dec_proc)), 6),
            "mean_verify_efficiency": round(sum(r["verify_efficiency"] for r in rows) / float(len(rows)), 6),
            "pooled_accepted_per_target_step": round(float(tot_gen) / float(max(1, tot_tgt_passes)), 6),
            "pooled_decode_accepted_per_target_step": round(float(tot_dec_acc) / float(max(1, tot_dec_passes)), 6),
            "total_wall_time_s": round(tot_wall, 4),
            "mean_wall_time_s": round(tot_wall / float(len(rows)), 4),
            "state_histogram": agg_hist,
            "total_nogood_hits": sum(r["nogood_hits"] for r in rows),
            "total_nogood_recorded": sum(r["nogood_recorded"] for r in rows),
        }

    k4 = by_arm["static_k4"]
    k8 = by_arm["static_k8"]
    s4 = by_arm["4state_stick"]

    k1_pass = all(by_arm[a]["exact_match_all_workloads"] for a, _, _ in ARMS)
    beats_eff = (
        s4["pooled_verify_efficiency"] > k4["pooled_verify_efficiency"]
        and s4["pooled_verify_efficiency"] > k8["pooled_verify_efficiency"]
    )
    beats_wall = (
        s4["mean_wall_time_s"] < k4["mean_wall_time_s"]
        and s4["mean_wall_time_s"] < k8["mean_wall_time_s"]
    )
    beats_steps = (
        s4["pooled_accepted_per_target_step"] > k4["pooled_accepted_per_target_step"]
        and s4["pooled_accepted_per_target_step"] > k8["pooled_accepted_per_target_step"]
    )
    k3_pass = bool(beats_eff or beats_wall)

    per_workload_winners: dict[str, dict[str, str]] = {}
    for w in workloads_out:
        spec_arms = ["static_k4", "static_k8", "4state_stick"]
        best_wall_arm = min(spec_arms, key=lambda a: w["arms"][a]["wall_time_s"])
        best_eff_arm = max(spec_arms, key=lambda a: w["arms"][a]["verify_efficiency"])
        best_step_arm = max(spec_arms, key=lambda a: w["arms"][a]["accepted_per_target_step"])
        per_workload_winners[w["workload"]] = {
            "fastest_spec_arm": best_wall_arm,
            "highest_verify_efficiency_arm": best_eff_arm,
            "highest_accepted_per_target_step_arm": best_step_arm,
        }

    return {
        "by_arm": by_arm,
        "per_workload_winners": per_workload_winners,
        "verdicts": {
            "K1_EXACT_GREEDY_IDENTITY": "PASS" if k1_pass else "01_FAIL_BRINE",
            "K3_BEATS_BOTH_STATIC_K_ON_MIXED_WORKLOAD": "PASS" if k3_pass else "01_FAIL_BRINE",
            "k3_beats_both_on_verify_efficiency": beats_eff,
            "k3_beats_both_on_wall_time": beats_wall,
            "k3_beats_both_on_accepted_per_target_step": beats_steps,
        },
    }


def run_qwen3_4b_t1_suite(
    *,
    model_dir: str | None = None,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    """Run real Qwen/Qwen3-4B (bfloat16, CPU) T1 SuffixNGram + T0 Nogood falsification."""
    from transformers import AutoTokenizer

    meta = DEFAULT_CHECKPOINTS["qwen3"]
    snap = _resolve_snapshot(meta["repo_id"], meta["revision"], model_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)

    t_load = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.bfloat16, device="cpu")
    load_s = round(time.perf_counter() - t_load, 3)
    num_params = _count_params(model.weights)

    stick_cfg = StickConfig(
        k_likely_nogood=1,
        k_maybe_good=4,
        k_probably_good=16,
        t1_min_order=2,
        t1_max_order=6,
        t1_confident_order=3,
    )

    # Warm up CPU kernels with a single tiny forward pass so timing isn't skewed by arm order.
    _ = model(torch.tensor([[1, 2, 3, 4]], dtype=torch.long), use_cache=False)

    workloads_out: list[dict[str, Any]] = []
    for spec in PROMPT_SUITE:
        input_ids = tokenizer(spec["prompt"], return_tensors="pt")["input_ids"]
        prompt_len = int(input_ids.shape[1])

        arm_results: dict[str, Any] = {}
        ref_tokens: list[int] = []
        for arm_name, policy, static_k in ARMS:
            res = speculative_generate(
                model,
                input_ids,
                max_new_tokens=max_new_tokens,
                policy=policy,
                draft_model=None,
                static_k=static_k,
                temperature=0.0,
                stick_config=stick_cfg,
            )
            if arm_name == "plain_target":
                ref_tokens = list(res.token_ids)
            decoded = tokenizer.decode(res.token_ids, skip_special_tokens=False)
            arm_results[arm_name] = _serialize_arm(arm_name, res, ref_tokens, decoded_text=decoded)
            print(
                f"[Qwen3-4B | {spec['workload']} | {arm_name}] "
                f"match={arm_results[arm_name]['token_match_count']}/{max_new_tokens} "
                f"tgt_passes={res.target_forward_passes} "
                f"eff={res.verify_efficiency:.3f} "
                f"acc/step={res.accepted_per_target_step:.2f} "
                f"wall={res.wall_time_s:.2f}s",
                flush=True,
            )

        workloads_out.append(
            {
                "workload": spec["workload"],
                "prompt_token_count": prompt_len,
                "max_new_tokens": max_new_tokens,
                "arms": arm_results,
            }
        )

    del model
    gc.collect()

    return {
        "suite": "qwen3_4b_real_weights_t1_t0",
        "repo_id": meta["repo_id"],
        "snapshot_revision": meta["revision"],
        "dtype": "bfloat16",
        "device": "cpu",
        "num_parameters": num_params,
        "load_time_s": load_s,
        "drafter_mode": "zero_extra_weight_T1_SuffixNGram_plus_T0_Nogood",
        "max_new_tokens": max_new_tokens,
        "workloads": workloads_out,
        "summary": _aggregate_suite(workloads_out),
    }


def run_neural_draft_pair_suite(*, max_new_tokens: int = 40) -> dict[str, Any]:
    """Run small AtomicCausalLM target vs perturbed neural draft across 3 regimes."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(20261224)
    target_hf = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
        )
    ).eval()
    target_base = from_hf_model(target_hf)

    regimes = [
        {
            "workload": "high_redundancy_code_edit",
            "lm_head_scale": 18.0,
            "draft_noise_std": 0.008,
            "prompt_ids": [11, 22, 33, 44, 55, 66, 77, 11, 22, 33, 44, 55, 66, 77],
        },
        {
            "workload": "math_formula_continuation",
            "lm_head_scale": 10.0,
            "draft_noise_std": 0.045,
            "prompt_ids": [5, 10, 15, 20, 25, 30, 5, 10, 15, 42, 43, 5, 10],
        },
        {
            "workload": "high_entropy_novel_branching",
            "lm_head_scale": 3.0,
            "draft_noise_std": 0.25,
            "prompt_ids": [1, 7, 13, 29, 53, 89, 101, 127, 149, 173, 199, 211],
        },
    ]

    stick_cfg = StickConfig(
        tau_nogood=0.05,
        tau_low=0.35,
        tau_high=0.75,
        h_high=2.0,
        k_likely_nogood=1,
        k_maybe_good=4,
        k_probably_good=12,
        t1_min_order=2,
        t1_max_order=6,
        t1_confident_order=3,
    )

    workloads_out: list[dict[str, Any]] = []
    for idx, reg in enumerate(regimes):
        tgt_w = {
            k: (v * reg["lm_head_scale"] if k == "lm_head.weight" else v.clone())
            for k, v in target_base.weights.items()
        }
        target_m = AtomicCausalLM(target_base.config, tgt_w)

        g = torch.Generator().manual_seed(5000 + idx)
        noise = float(reg["draft_noise_std"])
        drf_w = {
            k: (v + noise * torch.randn(v.shape, generator=g, dtype=v.dtype)) if v.is_floating_point() else v.clone()
            for k, v in tgt_w.items()
        }
        draft_m = AtomicCausalLM(target_base.config, drf_w)

        input_ids = torch.tensor([reg["prompt_ids"]], dtype=torch.long)
        arm_results: dict[str, Any] = {}
        ref_tokens: list[int] = []
        for arm_name, policy, static_k in ARMS:
            res = speculative_generate(
                target_m,
                input_ids,
                max_new_tokens=max_new_tokens,
                policy=policy,
                draft_model=None if policy == "plain" else draft_m,
                static_k=static_k,
                temperature=0.0,
                stick_config=stick_cfg,
            )
            if arm_name == "plain_target":
                ref_tokens = list(res.token_ids)
            arm_results[arm_name] = _serialize_arm(arm_name, res, ref_tokens)

        workloads_out.append(
            {
                "workload": reg["workload"],
                "lm_head_scale": reg["lm_head_scale"],
                "draft_noise_std": reg["draft_noise_std"],
                "prompt_token_count": len(reg["prompt_ids"]),
                "max_new_tokens": max_new_tokens,
                "arms": arm_results,
            }
        )

    return {
        "suite": "small_qwen3_neural_draft_vs_target",
        "family": "qwen3",
        "dtype": "float32",
        "device": "cpu",
        "target_config": {
            "vocab_size": 256,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
        },
        "max_new_tokens": max_new_tokens,
        "workloads": workloads_out,
        "summary": _aggregate_suite(workloads_out),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Live 4-state speculative stick falsification benchmark.")
    parser.add_argument("--qwen3-dir", default=None, help="Optional override directory for Qwen/Qwen3-4B snapshot")
    parser.add_argument("--qwen3-tokens", type=int, default=32, help="Tokens to generate per prompt on Qwen3-4B")
    parser.add_argument("--neural-tokens", type=int, default=40, help="Tokens per regime on small neural-draft suite")
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "evidence" / "speculative_4state_benchmark.json"),
        help="Output JSON receipt path",
    )
    args = parser.parse_args()

    qwen3_suite = run_qwen3_4b_t1_suite(model_dir=args.qwen3_dir, max_new_tokens=args.qwen3_tokens)
    neural_suite = run_neural_draft_pair_suite(max_new_tokens=args.neural_tokens)

    payload = {
        "schema": "atlas_4state_speculative_benchmark/v1",
        "certifies_zero_unknowns": False,
        "zero_pickle": True,
        "hardware": _collect_hardware_info(),
        "qwen3_4b_suite": qwen3_suite,
        "neural_draft_suite": neural_suite,
        "overall_verdicts": {
            "K1_EXACT_GREEDY_IDENTITY": (
                "PASS"
                if (
                    qwen3_suite["summary"]["verdicts"]["K1_EXACT_GREEDY_IDENTITY"] == "PASS"
                    and neural_suite["summary"]["verdicts"]["K1_EXACT_GREEDY_IDENTITY"] == "PASS"
                )
                else "01_FAIL_BRINE"
            ),
            "K3_QWEN3_4B_T1_T0": qwen3_suite["summary"]["verdicts"]["K3_BEATS_BOTH_STATIC_K_ON_MIXED_WORKLOAD"],
            "K3_NEURAL_DRAFT_PAIR": neural_suite["summary"]["verdicts"]["K3_BEATS_BOTH_STATIC_K_ON_MIXED_WORKLOAD"],
        },
    }

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote benchmark receipt: {out_path}")
    print("Overall verdicts:", json.dumps(payload["overall_verdicts"], indent=2))


if __name__ == "__main__":
    main()
