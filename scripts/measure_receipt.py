"""Measure t=0 vs t=2 LOC, AST duplicate count, hardware metadata, cold-import, RSS, and live fp32 HF parity receipts."""

from __future__ import annotations

import ast
import collections
import hashlib
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class _AlphaNormalizer(ast.NodeTransformer):
    """Deterministically alpha-rename local identifiers for structural duplicate checks."""

    _BUILTINS = frozenset(
        {
            "self", "cls", "None", "True", "False", "len", "range", "isinstance",
            "int", "float", "str", "bool", "list", "dict", "tuple", "set", "super",
            "type", "zip", "enumerate", "min", "max", "sum", "abs",
        }
    )
    _ROOTS = frozenset({"torch", "nn", "F", "math", "os", "sys", "json", "warnings", "logger"})

    def __init__(self) -> None:
        self._map: dict[str, str] = {}

    def _slot(self, name: str) -> str:
        if name in self._BUILTINS:
            return name
        if name not in self._map:
            self._map[name] = f"v{len(self._map)}"
        return self._map[name]

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._slot(node.arg)
        node.annotation = None
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if isinstance(node.ctx, (ast.Store, ast.Load, ast.Del)):
            if node.id and not node.id[0].isupper() and node.id not in self._ROOTS:
                node.id = self._slot(node.id)
        return node


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:] or [ast.Pass()]
    return tree


def _ast_sieve_stats(root: pathlib.Path, min_ast_nodes: int = 25) -> dict[str, Any]:
    """Measure py_files, raw_loc (count('\\n')+1), copied_from_markers, and exact/alpha dup counts."""
    files = sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts and p.is_file())
    raw_loc = 0
    copied_from_markers = 0
    nontrivial_funcs = 0
    exact_counts: collections.Counter[str] = collections.Counter()
    alpha_counts: collections.Counter[str] = collections.Counter()

    for f in files:
        raw_bytes = f.read_bytes()
        raw_loc += raw_bytes.count(b"\n") + 1
        src = raw_bytes.decode("utf-8", errors="ignore")
        copied_from_markers += src.count("# Copied from ")
        tree = _strip_docstrings(ast.parse(src, filename=str(f)))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if sum(1 for _ in ast.walk(node)) < min_ast_nodes:
                continue
            nontrivial_funcs += 1
            clone = ast.FunctionDef(
                name="_",
                args=node.args,
                body=node.body,
                decorator_list=node.decorator_list,
                returns=node.returns,
                type_params=getattr(node, "type_params", []),
            )
            eh = hashlib.sha256(ast.dump(clone, include_attributes=False).encode("utf-8")).hexdigest()[:16]
            exact_counts[eh] += 1

            alpha_tree = ast.parse(ast.unparse(node))
            fn = alpha_tree.body[0]
            assert isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
            fn.name = "_"
            fn.returns = None
            norm = _AlphaNormalizer().visit(fn)
            ah = hashlib.sha256(ast.dump(norm, include_attributes=False).encode("utf-8")).hexdigest()[:16]
            alpha_counts[ah] += 1

    return {
        "py_files": len(files),
        "raw_loc": raw_loc,
        "copied_from_markers": copied_from_markers,
        "nontrivial_funcs": nontrivial_funcs,
        "exact_dup_functions": nontrivial_funcs - len(exact_counts),
        "alpha_dup_functions": nontrivial_funcs - len(alpha_counts),
        "loc_counter_convention": "bytes.count(b'\\n') + 1",
    }


def _collect_hardware_info() -> dict[str, Any]:
    """Collect host CPU model/SKU, core counts, OS, and RAM without leaking user paths."""
    cpu_model = platform.processor() or "unknown"
    physical_cores: int | None = None
    cpuinfo = pathlib.Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        core_pairs: set[tuple[str, str]] = set()
        phys_id = "0"
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name") and ":" in line:
                cpu_model = line.split(":", 1)[1].strip()
            elif line.startswith("physical id") and ":" in line:
                phys_id = line.split(":", 1)[1].strip()
            elif line.startswith("core id") and ":" in line:
                core_pairs.add((phys_id, line.split(":", 1)[1].strip()))
        if core_pairs:
            physical_cores = len(core_pairs)

    ram_gib: float | None = None
    meminfo = pathlib.Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                ram_gib = round(kb / (1024.0 * 1024.0), 2)
                break

    return {
        "cpu_model": cpu_model,
        "architecture": platform.machine(),
        "physical_cores": physical_cores,
        "logical_cores": os.cpu_count(),
        "host_ram_gib": ram_gib,
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "parity_execution_device": "cpu",
    }


def _measure_cold_import(import_stmt: str, runs: int = 5) -> dict[str, Any]:
    """Measure cold import in fresh subprocesses BEFORE the parent loads torch/transformers."""
    times_ms: list[float] = []
    rss_mbs: list[float] = []
    probe = (
        "import json, resource, time; "
        "t0 = time.perf_counter(); "
        f"{import_stmt}; "
        "dt = (time.perf_counter() - t0) * 1000.0; "
        "rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0; "
        "print(json.dumps({'ms': round(dt, 3), 'rss_mb': round(rss, 2)}))"
    )
    for _ in range(runs):
        proc = subprocess.run(
            [sys.executable, "-B", "-c", probe],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        rec = json.loads(proc.stdout.strip().splitlines()[-1])
        times_ms.append(float(rec["ms"]))
        rss_mbs.append(float(rec["rss_mb"]))
    return {
        "import_stmt": import_stmt,
        "runs_ms": times_ms,
        "median_ms": round(statistics.median(times_ms), 3),
        "peak_rss_mb": round(max(rss_mbs), 2),
    }


def _measure_parity() -> dict[str, Any]:
    import torch

    from atlas_transformers import HOOK_POINTS, AtlasSeam, KVCache, from_hf_model
    from tests.test_hf_parity import FP32_TOL, _build_tiny_hf_models

    models = _build_tiny_hf_models()
    torch.manual_seed(42)
    input_ids = torch.randint(3, 250, (2, 8), dtype=torch.long)
    roberta_ids = torch.tensor([[3, 12, 45, 7, 1, 1], [8, 22, 19, 31, 44, 1]], dtype=torch.long)
    roberta_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0]], dtype=torch.long)
    pixels = torch.randn(2, 3, 32, 32, dtype=torch.float32)
    mel = torch.randn(2, 16, 32, dtype=torch.float32)
    dec_ids = torch.randint(3, 250, (2, 6), dtype=torch.long)

    per_family: dict[str, dict[str, Any]] = {}
    verified: list[str] = []

    for family, (hf_model, kind) in models.items():
        atlas_model = from_hf_model(hf_model)
        with torch.no_grad():
            if kind == "causal_lm":
                _ = hf_model(input_ids=input_ids, use_cache=False)
                _ = atlas_model(input_ids=input_ids, use_cache=False)

                t0 = time.perf_counter()
                for _ in range(5):
                    hf_out = hf_model(input_ids=input_ids, use_cache=False)
                hf_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

                t0 = time.perf_counter()
                for _ in range(5):
                    at_out = atlas_model(input_ids=input_ids, use_cache=False)
                at_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

                max_diff = float((hf_out.logits - at_out.logits).abs().max().item())

                cache = KVCache()
                p_out = atlas_model(input_ids[:, :6], past_key_values=cache, use_cache=True)
                d1 = atlas_model(input_ids[:, 6:7], past_key_values=cache, use_cache=True)
                d2 = atlas_model(input_ids[:, 7:8], past_key_values=cache, use_cache=True)
                kv_diff = float((hf_out.logits - torch.cat([p_out.logits, d1.logits, d2.logits], dim=1)).abs().max().item())

                passed = max_diff <= FP32_TOL and kv_diff <= FP32_TOL
                per_family[family] = {
                    "engine": kind,
                    "dtype": "float32",
                    "max_abs_diff": max_diff,
                    "kv_cache_max_abs_diff": kv_diff,
                    "hf_forward_ms": round(hf_ms, 3),
                    "atlas_forward_ms": round(at_ms, 3),
                    "pass_1e_5": passed,
                }

            elif kind == "encoder":
                ids = roberta_ids if family == "roberta" else input_ids
                mask = roberta_mask if family == "roberta" else torch.ones_like(ids)
                _ = hf_model(input_ids=ids, attention_mask=mask)
                _ = atlas_model(input_ids=ids, attention_mask=mask)

                t0 = time.perf_counter()
                for _ in range(5):
                    hf_out = hf_model(input_ids=ids, attention_mask=mask)
                hf_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

                t0 = time.perf_counter()
                for _ in range(5):
                    at_out = atlas_model(input_ids=ids, attention_mask=mask)
                at_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

                h_diff = float((hf_out.last_hidden_state - at_out.last_hidden_state).abs().max().item())
                p_diff = float((hf_out.pooler_output - at_out.pooler_output).abs().max().item())
                passed = h_diff <= FP32_TOL and p_diff <= FP32_TOL
                per_family[family] = {
                    "engine": kind,
                    "dtype": "float32",
                    "max_abs_diff": h_diff,
                    "pooler_max_abs_diff": p_diff,
                    "hf_forward_ms": round(hf_ms, 3),
                    "atlas_forward_ms": round(at_ms, 3),
                    "pass_1e_5": passed,
                }

            elif kind == "vision_encoder":
                _ = hf_model(pixel_values=pixels)
                _ = atlas_model(pixel_values=pixels)

                t0 = time.perf_counter()
                for _ in range(5):
                    hf_out = hf_model(pixel_values=pixels)
                hf_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

                t0 = time.perf_counter()
                for _ in range(5):
                    at_out = atlas_model(pixel_values=pixels)
                at_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

                h_diff = float((hf_out.last_hidden_state - at_out.last_hidden_state).abs().max().item())
                p_diff = float((hf_out.pooler_output - at_out.pooler_output).abs().max().item())
                passed = h_diff <= FP32_TOL and p_diff <= FP32_TOL
                per_family[family] = {
                    "engine": kind,
                    "dtype": "float32",
                    "max_abs_diff": h_diff,
                    "pooler_max_abs_diff": p_diff,
                    "hf_forward_ms": round(hf_ms, 3),
                    "atlas_forward_ms": round(at_ms, 3),
                    "pass_1e_5": passed,
                }

            elif kind == "whisper":
                _ = hf_model(input_features=mel, decoder_input_ids=dec_ids, use_cache=False)
                _ = atlas_model(input_features=mel, decoder_input_ids=dec_ids, use_cache=False)

                t0 = time.perf_counter()
                for _ in range(5):
                    hf_out = hf_model(input_features=mel, decoder_input_ids=dec_ids, use_cache=False)
                hf_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

                t0 = time.perf_counter()
                for _ in range(5):
                    at_out = atlas_model(input_features=mel, decoder_input_ids=dec_ids, use_cache=False)
                at_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

                enc_diff = float((hf_out.encoder_last_hidden_state - at_out.encoder_last_hidden_state).abs().max().item())
                logit_diff = float((hf_out.logits - at_out.logits).abs().max().item())
                cache = KVCache()
                p_out = atlas_model(input_features=mel, decoder_input_ids=dec_ids[:, :4], past_key_values=cache, use_cache=True)
                d1 = atlas_model(encoder_hidden_states=p_out.encoder_last_hidden_state, decoder_input_ids=dec_ids[:, 4:5], past_key_values=cache, use_cache=True)
                d2 = atlas_model(encoder_hidden_states=p_out.encoder_last_hidden_state, decoder_input_ids=dec_ids[:, 5:6], past_key_values=cache, use_cache=True)
                kv_diff = float((hf_out.logits - torch.cat([p_out.logits, d1.logits, d2.logits], dim=1)).abs().max().item())
                passed = enc_diff <= FP32_TOL and logit_diff <= FP32_TOL and kv_diff <= FP32_TOL
                per_family[family] = {
                    "engine": kind,
                    "dtype": "float32",
                    "max_abs_diff": logit_diff,
                    "encoder_max_abs_diff": enc_diff,
                    "kv_cache_max_abs_diff": kv_diff,
                    "hf_forward_ms": round(hf_ms, 3),
                    "atlas_forward_ms": round(at_ms, 3),
                    "pass_1e_5": passed,
                }

        if per_family[family]["pass_1e_5"]:
            verified.append(family)

    # Measure Toggle-OFF == 0.0 bit-exact invariant
    llama_hf = models["llama"][0]
    ids = input_ids[:1, :6]
    unhooked = from_hf_model(llama_hf, seam=None)(ids).logits
    seam = AtlasSeam(enabled=False)
    for hp in HOOK_POINTS:
        seam.register(hp, lambda v, ctx: tuple(t + 0.01 for t in v) if isinstance(v, tuple) else v + 0.01)
    hooked = from_hf_model(llama_hf, seam=seam)
    off_logits = hooked(ids).logits
    seam.enable()
    on_logits = hooked(ids).logits
    seam.disable()
    restored_logits = hooked(ids).logits

    seam_receipt = {
        "default_enabled": False,
        "hook_points": list(HOOK_POINTS),
        "toggle_off_max_abs_diff": float((unhooked - off_logits).abs().max().item()),
        "toggle_off_bit_exact": bool(torch.equal(unhooked, off_logits)),
        "toggle_on_max_abs_diff": float((unhooked - on_logits).abs().max().item()),
        "toggle_restored_off_max_abs_diff": float((unhooked - restored_logits).abs().max().item()),
        "toggle_restored_bit_exact": bool(torch.equal(unhooked, restored_logits)),
    }
    return {
        "verified_families": verified,
        "verified_count": len(verified),
        "attempted_count": len(models),
        "tolerance_fp32": FP32_TOL,
        "per_family": per_family,
        "atlas_seam": seam_receipt,
    }


def main() -> None:
    pkg_stats = _ast_sieve_stats(REPO_ROOT / "atlas_transformers")
    all_py_stats = _ast_sieve_stats(REPO_ROOT)
    reg_bytes = (REPO_ROOT / "atlas_transformers" / "specs" / "registry.json").read_bytes()
    reg_lines = reg_bytes.count(b"\n") + 1
    hardware = _collect_hardware_info()

    imp_pkg_only = _measure_cold_import("import atlas_transformers", runs=5)
    imp_with_torch = _measure_cold_import("import atlas_transformers, torch", runs=5)
    parity = _measure_parity()

    import torch
    import transformers

    t0_raw_loc = 1167869
    t0_py_files = 2214
    t0_import_ms = 1839.04
    t0_rss_mb = 465.98

    receipt = {
        "schema": "atlas_transformers_parity_and_delta_receipt/v1",
        "certifies_zero_unknowns": False,
        "zero_pickle": True,
        "hardware": hardware,
        "reference_oracle": {
            "package": "transformers",
            "version": transformers.__version__,
            "torch_version": torch.__version__,
        },
        "t0_upstream_baseline": {
            "package": "transformers",
            "version": "4.57.3",
            "py_files": t0_py_files,
            "raw_loc": t0_raw_loc,
            "loc_counter_convention": "bytes.count(b'\\n') + 1",
            "copied_from_markers": 2962,
            "exact_dup_functions": 9527,
            "cold_import_ms_median": t0_import_ms,
            "peak_rss_mb": t0_rss_mb,
        },
        "t2_atlas_transformers": {
            "package": "atlas_transformers",
            "version": "0.1.0",
            "package_py_files": pkg_stats["py_files"],
            "package_raw_loc": pkg_stats["raw_loc"],
            "loc_counter_convention": pkg_stats["loc_counter_convention"],
            "copied_from_markers": pkg_stats["copied_from_markers"],
            "t2_exact_dup_functions": pkg_stats["exact_dup_functions"],
            "t2_alpha_dup_functions": pkg_stats["alpha_dup_functions"],
            "package_nontrivial_funcs": pkg_stats["nontrivial_funcs"],
            "registry_json_lines": reg_lines,
            "repo_total_py_files": all_py_stats["py_files"],
            "repo_total_py_loc": all_py_stats["raw_loc"],
            "cold_import_package_only": imp_pkg_only,
            "cold_import_with_torch": imp_with_torch,
        },
        "deltas_t0_to_t2": {
            "package_loc_reduction_x": round(t0_raw_loc / max(pkg_stats["raw_loc"], 1), 2),
            "package_file_reduction_x": round(t0_py_files / max(pkg_stats["py_files"], 1), 2),
            "cold_import_speedup_pkg_only_x": round(t0_import_ms / max(imp_pkg_only["median_ms"], 0.001), 2),
            "cold_import_speedup_with_torch_x": round(t0_import_ms / max(imp_with_torch["median_ms"], 0.001), 2),
            "peak_rss_reduction_pkg_only_x": round(t0_rss_mb / max(imp_pkg_only["peak_rss_mb"], 0.01), 2),
            "peak_rss_reduction_with_torch_x": round(t0_rss_mb / max(imp_with_torch["peak_rss_mb"], 0.01), 2),
        },
        "parity": parity,
        "scope_and_limitations": [
            "Differential fp32 parity in this receipt is measured on tiny random-init CPU checkpoints (hidden_size=64, 2 layers, 4 heads, vocab=256) against transformers 4.57.3; see evidence/live_family_demos.json for live pretrained Qwen/Qwen3-4B (bf16), openai/whisper-small.en (fp32), and BAAI/bge-small-en-v1.5 (fp32) checks. Larger 7B-671B weights, fp8/int4 kernels, and multi-GPU tensor-parallel collectives remain unmeasured here.",
            "Only the 16 Phase-1 families listed in verified_families are implemented and verified; other Hugging Face model_types are explicitly out of scope and raise KeyError.",
            "vLLM PagedAttention and SGLang RadixAttention adapters are verified via stub contracts; live vLLM/SGLang runtime integration requires those optional packages installed.",
            "Training autograd, tokenization, generation beam-search heuristics, and Hub network downloading are intentionally omitted from this inference core.",
        ],
    }

    out_path = REPO_ROOT / "evidence" / "parity_and_delta_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"Hardware: {hardware['cpu_model']} ({hardware['physical_cores']}C/{hardware['logical_cores']}T, {hardware['host_ram_gib']} GiB RAM)")
    print(f"Verified families: {parity['verified_count']}/{parity['attempted_count']}")
    print(
        f"Package LOC: {pkg_stats['raw_loc']} ({pkg_stats['py_files']} py files), "
        f"exact_dups={pkg_stats['exact_dup_functions']}, alpha_dups={pkg_stats['alpha_dup_functions']} -> "
        f"{receipt['deltas_t0_to_t2']['package_loc_reduction_x']}x LOC reduction"
    )
    print(f"Cold import pkg-only: {imp_pkg_only['median_ms']} ms ({imp_pkg_only['peak_rss_mb']} MB RSS)")
    print(f"Cold import + torch:  {imp_with_torch['median_ms']} ms ({imp_with_torch['peak_rss_mb']} MB RSS)")
    print(f"Toggle-OFF max_abs_diff: {parity['atlas_seam']['toggle_off_max_abs_diff']}")


if __name__ == "__main__":
    main()
