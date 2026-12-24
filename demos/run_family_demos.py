"""Show, Not Tell: Real Pretrained Family Generation & Live AtlasSeam Demo Suite.

Runs read-only local Hugging Face snapshots side-by-side against pinned
``transformers`` without copying weights into the repository or hardcoding
operator home directories:
  - Demo 1: Real 4B Causal LM multi-token greedy generation (Qwen/Qwen3-4B, bf16, 3 sharded SafeTensors)
  - Demo 2: Real Speech Recognition encoder-decoder generation (openai/whisper-small.en, fp32)
  - Demo 3: Real Semantic Embeddings + cosine ranking (BAAI/bge-small-en-v1.5, fp32)
  - Demo 4: All-16-Family unified greedy generation/forward + single-class AtlasSeam matrix

Outputs ``evidence/live_family_demos.json`` storing only HF repo IDs and
snapshot revision SHAs (never local filesystem paths).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atlas_transformers import (
    HOOK_POINTS,
    AtlasSeam,
    AutoModel,
    AutoModelForCausalLM,
    KVCache,
    from_hf_model,
)
from scripts.measure_receipt import _collect_hardware_info

DEFAULT_CHECKPOINTS = {
    "qwen3": {
        "repo_id": "Qwen/Qwen3-4B",
        "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
    },
    "whisper": {
        "repo_id": "openai/whisper-small.en",
        "revision": "e8727524f962ee844a7319d92be39ac1bd25655a",
    },
    "bge": {
        "repo_id": "BAAI/bge-small-en-v1.5",
        "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    },
}


def _default_hf_hub_cache() -> pathlib.Path:
    env_hub = os.environ.get("HF_HUB_CACHE")
    if env_hub:
        return pathlib.Path(env_hub)
    env_home = os.environ.get("HF_HOME")
    if env_home:
        return pathlib.Path(env_home) / "hub"
    return pathlib.Path(os.path.expanduser("~/.cache/huggingface/hub"))


def _resolve_snapshot(repo_id: str, revision: str, override_dir: str | None = None) -> pathlib.Path:
    if override_dir:
        snap = pathlib.Path(override_dir)
    else:
        cache_dir = _default_hf_hub_cache()
        folder = f"models--{repo_id.replace('/', '--')}"
        snap = cache_dir / folder / "snapshots" / revision
    if not snap.is_dir():
        raise FileNotFoundError(
            f"Cached snapshot not found for {repo_id}@{revision}. "
            "Set HF_HUB_CACHE or pass an explicit --*-dir override."
        )
    return snap


def _count_params(weights: dict[str, torch.Tensor]) -> int:
    return int(sum(t.numel() for t in weights.values()))


class UnifiedProbeSeam:
    """Single reusable AtlasSeam adapter that attaches cleanly across all 16 families."""

    def __init__(self, delta: float = 0.01, target_layer: int | None = None) -> None:
        self.delta = float(delta)
        self.target_layer = target_layer
        self.seam = AtlasSeam(enabled=False)
        self.fired_points: list[str] = []
        self.fire_count: int = 0
        for hp in HOOK_POINTS:
            self.seam.register(hp, self._make_hook(hp))

    def _make_hook(self, point_name: str):
        def _hook(value: Any, ctx: Any) -> Any:
            if self.target_layer is not None and ctx.layer_idx is not None and ctx.layer_idx != self.target_layer:
                return value
            if point_name not in self.fired_points:
                self.fired_points.append(point_name)
            self.fire_count += 1
            if isinstance(value, tuple):
                return tuple(t + self.delta for t in value)
            return value + self.delta

        return _hook

    def reset_stats(self) -> None:
        self.fired_points.clear()
        self.fire_count = 0


def _greedy_causal_hf(hf_model: Any, input_ids: torch.Tensor, max_new_tokens: int) -> tuple[list[int], list[torch.Tensor], float]:
    t0 = time.perf_counter()
    generated: list[int] = []
    step_logits: list[torch.Tensor] = []
    past_key_values = None
    cur_ids = input_ids
    with torch.no_grad():
        for _ in range(max_new_tokens):
            out = hf_model(input_ids=cur_ids, past_key_values=past_key_values, use_cache=True)
            past_key_values = out.past_key_values
            last_logits = out.logits[:, -1, :].detach().to(torch.float32).clone()
            step_logits.append(last_logits)
            next_tok = int(last_logits.argmax(dim=-1).item())
            generated.append(next_tok)
            cur_ids = torch.tensor([[next_tok]], dtype=torch.long)
    return generated, step_logits, time.perf_counter() - t0


def _greedy_causal_atlas(atlas_model: Any, input_ids: torch.Tensor, max_new_tokens: int) -> tuple[list[int], list[torch.Tensor], float]:
    t0 = time.perf_counter()
    generated: list[int] = []
    step_logits: list[torch.Tensor] = []
    cache = KVCache()
    cur_ids = input_ids
    with torch.no_grad():
        for _ in range(max_new_tokens):
            out = atlas_model(cur_ids, past_key_values=cache, use_cache=True)
            last_logits = out.logits[:, -1, :].detach().to(torch.float32).clone()
            step_logits.append(last_logits)
            next_tok = int(last_logits.argmax(dim=-1).item())
            generated.append(next_tok)
            cur_ids = torch.tensor([[next_tok]], dtype=torch.long)
    return generated, step_logits, time.perf_counter() - t0


def run_demo1_qwen3_4b(model_dir: str | None = None, max_new_tokens: int = 16) -> dict[str, Any]:
    """Demo 1: Real Qwen/Qwen3-4B (bf16, 3 sharded SafeTensors) 16-token greedy generation + live AtlasSeam."""
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    meta = DEFAULT_CHECKPOINTS["qwen3"]
    snap = _resolve_snapshot(meta["repo_id"], meta["revision"], model_dir)
    prompt = "The Pythagorean theorem states that in a right triangle,"

    tokenizer = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    prompt_token_ids = [int(x) for x in input_ids[0].tolist()]

    # Step 1: Upstream transformers 4.57.3 in bf16 on CPU
    t_load_hf = time.perf_counter()
    hf_model = Qwen3ForCausalLM.from_pretrained(
        str(snap),
        dtype=torch.bfloat16,
        device_map="cpu",
        local_files_only=True,
    ).eval()
    hf_load_s = round(time.perf_counter() - t_load_hf, 3)

    hf_tokens, hf_step_logits, hf_gen_s = _greedy_causal_hf(hf_model, input_ids, max_new_tokens)
    hf_text = tokenizer.decode(hf_tokens, skip_special_tokens=False)

    del hf_model
    gc.collect()

    # Step 2: atlas-transformers zero-pickle sharded SafeTensors loader in bf16 on CPU
    t_load_at = time.perf_counter()
    atlas_model = AutoModelForCausalLM.from_pretrained(
        snap,
        dtype=torch.bfloat16,
        device="cpu",
    )
    at_load_s = round(time.perf_counter() - t_load_at, 3)
    num_params = _count_params(atlas_model.weights)
    shard_count = len(sorted(snap.glob("model-*-of-*.safetensors")))

    at_tokens, at_step_logits, at_gen_s = _greedy_causal_atlas(atlas_model, input_ids, max_new_tokens)
    at_text = tokenizer.decode(at_tokens, skip_special_tokens=False)

    token_matches = sum(1 for a, b in zip(hf_tokens, at_tokens) if a == b)
    first_step_diff = float((hf_step_logits[0] - at_step_logits[0]).abs().max().item())
    all_steps_diff = float(max((h - a).abs().max().item() for h, a in zip(hf_step_logits, at_step_logits)))

    # Step 3: Live AtlasSeam Toggle-OFF == 0.0 vs Toggle-ON deterministic logit steering on real 4B weights
    last_layer = atlas_model.num_layers - 1
    seam = AtlasSeam(enabled=False)
    fired: list[str] = []

    def _make_steering_hook(point_name: str, delta: float):
        def _hook(val: Any, ctx: Any) -> Any:
            if ctx.layer_idx is None or ctx.layer_idx == last_layer:
                fired.append(f"{point_name}:{ctx.layer_idx}")
                return val + delta
            return val
        return _hook

    seam.register("post_attn", _make_steering_hook("post_attn", 0.05))
    seam.register("mlp_or_moe_residual", _make_steering_hook("mlp_or_moe_residual", 0.05))
    seam.register("pre_lm_head", _make_steering_hook("pre_lm_head", 0.25))

    base_logits = atlas_model(input_ids, use_cache=False).logits[:, -1, :]
    atlas_model.seam = seam

    off_logits = atlas_model(input_ids, use_cache=False).logits[:, -1, :]
    off_diff = float((base_logits.float() - off_logits.float()).abs().max().item())
    off_bit_exact = bool(torch.equal(base_logits, off_logits))
    off_fired_count = len(fired)

    seam.enable()
    on_logits = atlas_model(input_ids, use_cache=False).logits[:, -1, :]
    on_diff = float((base_logits.float() - on_logits.float()).abs().max().item())
    on_fired = list(fired)
    base_top1 = int(base_logits.argmax(dim=-1).item())
    on_top1 = int(on_logits.argmax(dim=-1).item())

    fired.clear()
    seam.disable()
    restored_logits = atlas_model(input_ids, use_cache=False).logits[:, -1, :]
    restored_diff = float((base_logits.float() - restored_logits.float()).abs().max().item())
    restored_bit_exact = bool(torch.equal(base_logits, restored_logits))
    restored_fired_count = len(fired)

    del atlas_model
    gc.collect()

    return {
        "demo": "demo_1_qwen3_4b_real_generation",
        "family": "qwen3",
        "repo_id": meta["repo_id"],
        "snapshot_revision": meta["revision"],
        "dtype": "bfloat16",
        "device": "cpu",
        "sharded_safetensors_files": shard_count,
        "num_parameters": num_params,
        "prompt": prompt,
        "prompt_token_ids": prompt_token_ids,
        "max_new_tokens": max_new_tokens,
        "hf_generated_token_ids": hf_tokens,
        "atlas_generated_token_ids": at_tokens,
        "hf_generated_text": hf_text,
        "atlas_generated_text": at_text,
        "token_match_count": token_matches,
        "token_exact_match_rate": round(token_matches / max_new_tokens, 6),
        "first_step_logit_max_abs_diff": first_step_diff,
        "all_steps_logit_max_abs_diff": all_steps_diff,
        "hf_load_s": hf_load_s,
        "atlas_load_s": at_load_s,
        "hf_generate_wall_s": round(hf_gen_s, 3),
        "atlas_generate_wall_s": round(at_gen_s, 3),
        "atlas_seam_live_demo": {
            "hook_points_registered": ["post_attn", "mlp_or_moe_residual", "pre_lm_head"],
            "target_layer_idx": last_layer,
            "toggle_off_max_abs_diff": off_diff,
            "toggle_off_bit_exact": off_bit_exact,
            "toggle_off_hooks_fired": off_fired_count,
            "toggle_on_max_abs_diff": on_diff,
            "toggle_on_hooks_fired": on_fired,
            "baseline_top1_token_id": base_top1,
            "baseline_top1_token_text": tokenizer.decode([base_top1]),
            "toggle_on_top1_token_id": on_top1,
            "toggle_on_top1_token_text": tokenizer.decode([on_top1]),
            "toggle_restored_off_max_abs_diff": restored_diff,
            "toggle_restored_bit_exact": restored_bit_exact,
            "toggle_restored_hooks_fired": restored_fired_count,
        },
    }


def _build_synthetic_speech_waveform(sample_rate: int = 16000, duration_s: float = 2.0) -> list[float]:
    """Deterministic synthetic speech-like formant + AM envelope waveform (explicitly synthetic)."""
    n = int(sample_rate * duration_s)
    t = torch.arange(n, dtype=torch.float32) / float(sample_rate)
    # 3 voiced syllable pulses with time-varying formant frequencies (F0=135Hz, F1~550Hz, F2~1650Hz)
    env = (
        torch.exp(-((t - 0.35) / 0.14) ** 2)
        + 0.9 * torch.exp(-((t - 0.95) / 0.16) ** 2)
        + 0.85 * torch.exp(-((t - 1.55) / 0.15) ** 2)
    )
    f0 = 135.0 + 18.0 * torch.sin(2.0 * math.pi * 1.2 * t)
    phase0 = 2.0 * math.pi * torch.cumsum(f0, dim=0) / float(sample_rate)
    wave = env * (
        0.45 * torch.sin(phase0)
        + 0.35 * torch.sin(2.0 * math.pi * (550.0 + 120.0 * torch.sin(2.0 * math.pi * 0.8 * t)) * t)
        + 0.20 * torch.sin(2.0 * math.pi * (1650.0 + 200.0 * torch.cos(2.0 * math.pi * 0.6 * t)) * t)
    )
    wave = 0.5 * wave / (wave.abs().max() + 1e-8)
    return wave.numpy()


def run_demo2_whisper_small_en(model_dir: str | None = None, max_new_tokens: int = 8) -> dict[str, Any]:
    """Demo 2: Real openai/whisper-small.en (fp32) encoder-decoder greedy generation + AtlasSeam."""
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer

    meta = DEFAULT_CHECKPOINTS["whisper"]
    snap = _resolve_snapshot(meta["repo_id"], meta["revision"], model_dir)

    feat_ext = WhisperFeatureExtractor.from_pretrained(str(snap), local_files_only=True)
    tokenizer = WhisperTokenizer.from_pretrained(str(snap), local_files_only=True)
    waveform = _build_synthetic_speech_waveform(sample_rate=16000, duration_s=2.0)
    input_features = feat_ext(waveform, sampling_rate=16000, return_tensors="pt").input_features.to(torch.float32)

    # Standard Whisper .en non-timestamped prefix: [<|startoftranscript|>, <|notimestamps|>]
    prefix_ids = [50257, 50362]
    prefix_tensor = torch.tensor([prefix_ids], dtype=torch.long)

    hf_model = WhisperForConditionalGeneration.from_pretrained(
        str(snap),
        dtype=torch.float32,
        local_files_only=True,
    ).eval()

    # Upstream HF greedy encoder + KV-cached decoder loop
    t0 = time.perf_counter()
    with torch.no_grad():
        hf_enc = hf_model.model.encoder(input_features=input_features)
        hf_enc_hidden = hf_enc.last_hidden_state.clone()
        hf_past = None
        cur_dec = prefix_tensor
        hf_tokens: list[int] = []
        hf_logits_steps: list[torch.Tensor] = []
        for _ in range(max_new_tokens):
            out = hf_model(
                encoder_outputs=(hf_enc_hidden,),
                decoder_input_ids=cur_dec,
                past_key_values=hf_past,
                use_cache=True,
            )
            hf_past = out.past_key_values
            step_l = out.logits[:, -1, :].detach().clone()
            hf_logits_steps.append(step_l)
            nxt = int(step_l.argmax(dim=-1).item())
            hf_tokens.append(nxt)
            cur_dec = torch.tensor([[nxt]], dtype=torch.long)
    hf_wall_s = time.perf_counter() - t0
    hf_text = tokenizer.decode(hf_tokens, skip_special_tokens=False)

    del hf_model
    gc.collect()

    # Atlas zero-pickle SafeTensors Whisper
    atlas_model = AutoModel.from_pretrained(snap, dtype=torch.float32, device="cpu")
    num_params = _count_params(atlas_model.weights)

    t0 = time.perf_counter()
    with torch.no_grad():
        at_enc_hidden = atlas_model.encode(input_features)
        cache = KVCache()
        cur_dec = prefix_tensor
        at_tokens: list[int] = []
        at_logits_steps: list[torch.Tensor] = []
        for _ in range(max_new_tokens):
            out = atlas_model(
                encoder_hidden_states=at_enc_hidden,
                decoder_input_ids=cur_dec,
                past_key_values=cache,
                use_cache=True,
            )
            step_l = out.logits[:, -1, :].detach().clone()
            at_logits_steps.append(step_l)
            nxt = int(step_l.argmax(dim=-1).item())
            at_tokens.append(nxt)
            cur_dec = torch.tensor([[nxt]], dtype=torch.long)
    at_wall_s = time.perf_counter() - t0
    at_text = tokenizer.decode(at_tokens, skip_special_tokens=False)

    enc_diff = float((hf_enc_hidden - at_enc_hidden).abs().max().item())
    logit_diff = float(max((h - a).abs().max().item() for h, a in zip(hf_logits_steps, at_logits_steps)))
    token_matches = sum(1 for a, b in zip(hf_tokens, at_tokens) if a == b)

    # AtlasSeam round-trip on real Whisper weights
    base_step0 = atlas_model(
        encoder_hidden_states=at_enc_hidden,
        decoder_input_ids=prefix_tensor,
        use_cache=False,
    ).logits
    probe = UnifiedProbeSeam(delta=0.02, target_layer=atlas_model.dec_layers - 1)
    atlas_model.seam = probe.seam
    off_logits = atlas_model(
        encoder_hidden_states=at_enc_hidden,
        decoder_input_ids=prefix_tensor,
        use_cache=False,
    ).logits
    off_diff = float((base_step0 - off_logits).abs().max().item())
    off_bit_exact = bool(torch.equal(base_step0, off_logits))

    probe.seam.enable()
    on_logits = atlas_model(
        encoder_hidden_states=at_enc_hidden,
        decoder_input_ids=prefix_tensor,
        use_cache=True,
    ).logits
    on_diff = float((base_step0 - on_logits).abs().max().item())
    fired_points = list(probe.fired_points)

    probe.seam.disable()
    restored_logits = atlas_model(
        encoder_hidden_states=at_enc_hidden,
        decoder_input_ids=prefix_tensor,
        use_cache=False,
    ).logits
    restored_diff = float((base_step0 - restored_logits).abs().max().item())
    restored_bit_exact = bool(torch.equal(base_step0, restored_logits))

    del atlas_model
    gc.collect()

    return {
        "demo": "demo_2_whisper_small_en_real_speech_model",
        "family": "whisper",
        "repo_id": meta["repo_id"],
        "snapshot_revision": meta["revision"],
        "dtype": "float32",
        "device": "cpu",
        "num_parameters": num_params,
        "input_source": "synthetic_deterministic_formant_waveform_16khz_2s",
        "input_features_shape": list(input_features.shape),
        "decoder_prefix_ids": prefix_ids,
        "max_new_tokens": max_new_tokens,
        "hf_generated_token_ids": hf_tokens,
        "atlas_generated_token_ids": at_tokens,
        "hf_decoded_text": hf_text,
        "atlas_decoded_text": at_text,
        "token_match_count": token_matches,
        "token_exact_match_rate": round(token_matches / max_new_tokens, 6),
        "encoder_max_abs_diff": enc_diff,
        "decoder_logits_max_abs_diff": logit_diff,
        "pass_1e_5": bool(enc_diff <= 1e-5 and logit_diff <= 1e-5 and token_matches == max_new_tokens),
        "hf_wall_s": round(hf_wall_s, 3),
        "atlas_wall_s": round(at_wall_s, 3),
        "atlas_seam_live_demo": {
            "toggle_off_max_abs_diff": off_diff,
            "toggle_off_bit_exact": off_bit_exact,
            "toggle_on_max_abs_diff": on_diff,
            "toggle_on_hooks_fired": fired_points,
            "toggle_restored_off_max_abs_diff": restored_diff,
            "toggle_restored_bit_exact": restored_bit_exact,
        },
    }


def run_demo3_bge_small_en(model_dir: str | None = None) -> dict[str, Any]:
    """Demo 3: Real BAAI/bge-small-en-v1.5 (fp32) semantic embeddings + cosine similarity ranking + AtlasSeam."""
    from transformers import AutoTokenizer, BertModel

    meta = DEFAULT_CHECKPOINTS["bge"]
    snap = _resolve_snapshot(meta["repo_id"], meta["revision"], model_dir)

    sentences = [
        "The Pythagorean theorem relates the three sides of a right triangle.",
        "In Euclidean geometry, a right-angled triangle's hypotenuse squared equals the sum of the squares of its legs.",
        "Sourdough bread fermentation relies on wild yeast and lactic acid bacteria.",
    ]

    tokenizer = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    batch = tokenizer(sentences, padding=True, truncation=True, return_tensors="pt")
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    token_type_ids = batch["token_type_ids"]

    hf_model = BertModel.from_pretrained(str(snap), dtype=torch.float32, local_files_only=True).eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        hf_out = hf_model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
    hf_wall_ms = (time.perf_counter() - t0) * 1000.0
    hf_hidden = hf_out.last_hidden_state.clone()
    hf_pooler = hf_out.pooler_output.clone()
    hf_cls = F.normalize(hf_hidden[:, 0], p=2, dim=-1)

    del hf_model
    gc.collect()

    atlas_model = AutoModel.from_pretrained(snap, dtype=torch.float32, device="cpu")
    num_params = _count_params(atlas_model.weights)
    t0 = time.perf_counter()
    with torch.no_grad():
        at_out = atlas_model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
    at_wall_ms = (time.perf_counter() - t0) * 1000.0
    at_hidden = at_out.last_hidden_state
    at_pooler = at_out.pooler_output
    at_cls = F.normalize(at_hidden[:, 0], p=2, dim=-1)

    hidden_diff = float((hf_hidden - at_hidden).abs().max().item())
    cls_diff = float((hf_hidden[:, 0] - at_hidden[:, 0]).abs().max().item())
    pooler_diff = float((hf_pooler - at_pooler).abs().max().item())

    hf_sim_12 = float(torch.dot(hf_cls[0], hf_cls[1]).item())
    hf_sim_13 = float(torch.dot(hf_cls[0], hf_cls[2]).item())
    at_sim_12 = float(torch.dot(at_cls[0], at_cls[1]).item())
    at_sim_13 = float(torch.dot(at_cls[0], at_cls[2]).item())

    # AtlasSeam round-trip on real BGE weights
    probe = UnifiedProbeSeam(delta=0.02, target_layer=atlas_model.num_layers - 1)
    atlas_model.seam = probe.seam
    off_h = atlas_model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state
    off_diff = float((at_hidden - off_h).abs().max().item())
    off_bit_exact = bool(torch.equal(at_hidden, off_h))

    probe.seam.enable()
    on_h = atlas_model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state
    on_diff = float((at_hidden - on_h).abs().max().item())
    fired_points = list(probe.fired_points)

    probe.seam.disable()
    restored_h = atlas_model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state
    restored_diff = float((at_hidden - restored_h).abs().max().item())
    restored_bit_exact = bool(torch.equal(at_hidden, restored_h))

    return {
        "demo": "demo_3_bge_small_en_real_embeddings",
        "family": "bert",
        "repo_id": meta["repo_id"],
        "snapshot_revision": meta["revision"],
        "dtype": "float32",
        "device": "cpu",
        "num_parameters": num_params,
        "sentences": sentences,
        "last_hidden_state_max_abs_diff": hidden_diff,
        "cls_embedding_max_abs_diff": cls_diff,
        "pooler_output_max_abs_diff": pooler_diff,
        "hf_cosine_sim_s1_s2": round(hf_sim_12, 6),
        "hf_cosine_sim_s1_s3": round(hf_sim_13, 6),
        "atlas_cosine_sim_s1_s2": round(at_sim_12, 6),
        "atlas_cosine_sim_s1_s3": round(at_sim_13, 6),
        "cosine_sim_max_abs_diff": float(max(abs(hf_sim_12 - at_sim_12), abs(hf_sim_13 - at_sim_13))),
        "ranking_preserved_s1_s2_gt_s1_s3": bool(hf_sim_12 > hf_sim_13 and at_sim_12 > at_sim_13),
        "pass_1e_5": bool(hidden_diff <= 1e-5 and cls_diff <= 1e-5 and pooler_diff <= 1e-5),
        "hf_wall_ms": round(hf_wall_ms, 3),
        "atlas_wall_ms": round(at_wall_ms, 3),
        "atlas_seam_live_demo": {
            "toggle_off_max_abs_diff": off_diff,
            "toggle_off_bit_exact": off_bit_exact,
            "toggle_on_max_abs_diff": on_diff,
            "toggle_on_hooks_fired": fired_points,
            "toggle_restored_off_max_abs_diff": restored_diff,
            "toggle_restored_bit_exact": restored_bit_exact,
        },
    }


def run_demo4_all_16_family_matrix(gen_steps: int = 8) -> dict[str, Any]:
    """Demo 4: All-16-family greedy multi-token generation / forward parity + single-class AtlasSeam matrix."""
    from tests.test_hf_parity import FP32_TOL, _build_tiny_hf_models

    models = _build_tiny_hf_models()
    torch.manual_seed(20261224)
    prompt_ids = torch.randint(3, 250, (1, 6), dtype=torch.long)
    roberta_ids = torch.tensor([[3, 12, 45, 7, 1, 1]], dtype=torch.long)
    roberta_mask = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.long)
    pixels = torch.randn(1, 3, 32, 32, dtype=torch.float32)
    mel = torch.randn(1, 16, 32, dtype=torch.float32)
    whisper_prefix = torch.tensor([[1, 7]], dtype=torch.long)

    per_family: dict[str, dict[str, Any]] = {}
    all_passed = True

    for family, (hf_model, kind) in models.items():
        probe = UnifiedProbeSeam(delta=0.01)
        base_atlas = from_hf_model(hf_model, seam=None)
        hooked_atlas = from_hf_model(hf_model, seam=probe.seam)

        if kind == "causal_lm":
            hf_toks, hf_logits, _ = _greedy_causal_hf(hf_model, prompt_ids, gen_steps)
            at_toks, at_logits, _ = _greedy_causal_atlas(base_atlas, prompt_ids, gen_steps)
            tok_match = sum(1 for a, b in zip(hf_toks, at_toks) if a == b)
            max_diff = float(max((h - a).abs().max().item() for h, a in zip(hf_logits, at_logits)))

            base_y = base_atlas(prompt_ids, use_cache=True).logits
            off_y = hooked_atlas(prompt_ids, use_cache=True).logits
            probe.seam.enable()
            on_y = hooked_atlas(prompt_ids, use_cache=True).logits
            fired = list(probe.fired_points)
            probe.seam.disable()
            restored_y = hooked_atlas(prompt_ids, use_cache=True).logits

            passed = bool(
                tok_match == gen_steps
                and max_diff <= FP32_TOL
                and torch.equal(base_y, off_y)
                and torch.equal(base_y, restored_y)
                and (base_y - on_y).abs().max().item() > 1e-4
            )
            per_family[family] = {
                "engine": kind,
                "mode": f"greedy_{gen_steps}tok_kv_cache",
                "hf_token_ids": hf_toks,
                "atlas_token_ids": at_toks,
                "token_exact_match": f"{tok_match}/{gen_steps}",
                "max_abs_diff": max_diff,
                "seam_toggle_off_diff": float((base_y - off_y).abs().max().item()),
                "seam_toggle_off_bit_exact": bool(torch.equal(base_y, off_y)),
                "seam_toggle_on_diff": float((base_y - on_y).abs().max().item()),
                "seam_hooks_fired": fired,
                "seam_restored_bit_exact": bool(torch.equal(base_y, restored_y)),
                "pass": passed,
            }

        elif kind == "whisper":
            with torch.no_grad():
                hf_enc = hf_model.model.encoder(input_features=mel).last_hidden_state
                hf_past = None
                cur = whisper_prefix
                hf_toks: list[int] = []
                hf_logits: list[torch.Tensor] = []
                for _ in range(gen_steps):
                    out = hf_model(encoder_outputs=(hf_enc,), decoder_input_ids=cur, past_key_values=hf_past, use_cache=True)
                    hf_past = out.past_key_values
                    step_l = out.logits[:, -1, :].detach().clone()
                    hf_logits.append(step_l)
                    nxt = int(step_l.argmax(dim=-1).item())
                    hf_toks.append(nxt)
                    cur = torch.tensor([[nxt]], dtype=torch.long)

                at_enc = base_atlas.encode(mel)
                cache = KVCache()
                cur = whisper_prefix
                at_toks: list[int] = []
                at_logits: list[torch.Tensor] = []
                for _ in range(gen_steps):
                    out = base_atlas(encoder_hidden_states=at_enc, decoder_input_ids=cur, past_key_values=cache, use_cache=True)
                    step_l = out.logits[:, -1, :].detach().clone()
                    at_logits.append(step_l)
                    nxt = int(step_l.argmax(dim=-1).item())
                    at_toks.append(nxt)
                    cur = torch.tensor([[nxt]], dtype=torch.long)

                tok_match = sum(1 for a, b in zip(hf_toks, at_toks) if a == b)
                max_diff = float(max((h - a).abs().max().item() for h, a in zip(hf_logits, at_logits)))

                base_y = base_atlas(input_features=mel, decoder_input_ids=whisper_prefix, use_cache=True).logits
                off_y = hooked_atlas(input_features=mel, decoder_input_ids=whisper_prefix, use_cache=True).logits
                probe.seam.enable()
                on_y = hooked_atlas(input_features=mel, decoder_input_ids=whisper_prefix, use_cache=True).logits
                fired = list(probe.fired_points)
                probe.seam.disable()
                restored_y = hooked_atlas(input_features=mel, decoder_input_ids=whisper_prefix, use_cache=True).logits

            passed = bool(
                tok_match == gen_steps
                and max_diff <= FP32_TOL
                and torch.equal(base_y, off_y)
                and torch.equal(base_y, restored_y)
                and (base_y - on_y).abs().max().item() > 1e-4
            )
            per_family[family] = {
                "engine": kind,
                "mode": f"greedy_{gen_steps}tok_enc_dec_kv_cache",
                "hf_token_ids": hf_toks,
                "atlas_token_ids": at_toks,
                "token_exact_match": f"{tok_match}/{gen_steps}",
                "max_abs_diff": max_diff,
                "seam_toggle_off_diff": float((base_y - off_y).abs().max().item()),
                "seam_toggle_off_bit_exact": bool(torch.equal(base_y, off_y)),
                "seam_toggle_on_diff": float((base_y - on_y).abs().max().item()),
                "seam_hooks_fired": fired,
                "seam_restored_bit_exact": bool(torch.equal(base_y, restored_y)),
                "pass": passed,
            }

        elif kind == "encoder":
            ids = roberta_ids if family == "roberta" else prompt_ids
            mask = roberta_mask if family == "roberta" else torch.ones_like(ids)
            with torch.no_grad():
                hf_out = hf_model(input_ids=ids, attention_mask=mask)
                base_out = base_atlas(input_ids=ids, attention_mask=mask)
                max_diff = float(
                    max(
                        (hf_out.last_hidden_state - base_out.last_hidden_state).abs().max().item(),
                        (hf_out.pooler_output - base_out.pooler_output).abs().max().item(),
                    )
                )
                base_y = base_out.last_hidden_state
                off_y = hooked_atlas(input_ids=ids, attention_mask=mask).last_hidden_state
                probe.seam.enable()
                on_y = hooked_atlas(input_ids=ids, attention_mask=mask).last_hidden_state
                fired = list(probe.fired_points)
                probe.seam.disable()
                restored_y = hooked_atlas(input_ids=ids, attention_mask=mask).last_hidden_state

            passed = bool(
                max_diff <= FP32_TOL
                and torch.equal(base_y, off_y)
                and torch.equal(base_y, restored_y)
                and (base_y - on_y).abs().max().item() > 1e-4
            )
            per_family[family] = {
                "engine": kind,
                "mode": "encoder_forward_parity",
                "max_abs_diff": max_diff,
                "seam_toggle_off_diff": float((base_y - off_y).abs().max().item()),
                "seam_toggle_off_bit_exact": bool(torch.equal(base_y, off_y)),
                "seam_toggle_on_diff": float((base_y - on_y).abs().max().item()),
                "seam_hooks_fired": fired,
                "seam_restored_bit_exact": bool(torch.equal(base_y, restored_y)),
                "pass": passed,
            }

        elif kind == "vision_encoder":
            with torch.no_grad():
                hf_out = hf_model(pixel_values=pixels)
                base_out = base_atlas(pixel_values=pixels)
                max_diff = float(
                    max(
                        (hf_out.last_hidden_state - base_out.last_hidden_state).abs().max().item(),
                        (hf_out.pooler_output - base_out.pooler_output).abs().max().item(),
                    )
                )
                base_y = base_out.last_hidden_state
                off_y = hooked_atlas(pixel_values=pixels).last_hidden_state
                probe.seam.enable()
                on_y = hooked_atlas(pixel_values=pixels).last_hidden_state
                fired = list(probe.fired_points)
                probe.seam.disable()
                restored_y = hooked_atlas(pixel_values=pixels).last_hidden_state

            passed = bool(
                max_diff <= FP32_TOL
                and torch.equal(base_y, off_y)
                and torch.equal(base_y, restored_y)
                and (base_y - on_y).abs().max().item() > 1e-4
            )
            per_family[family] = {
                "engine": kind,
                "mode": "vision_forward_parity",
                "max_abs_diff": max_diff,
                "seam_toggle_off_diff": float((base_y - off_y).abs().max().item()),
                "seam_toggle_off_bit_exact": bool(torch.equal(base_y, off_y)),
                "seam_toggle_on_diff": float((base_y - on_y).abs().max().item()),
                "seam_hooks_fired": fired,
                "seam_restored_bit_exact": bool(torch.equal(base_y, restored_y)),
                "pass": passed,
            }

        if not per_family[family]["pass"]:
            all_passed = False

    return {
        "demo": "demo_4_all_16_family_unified_matrix",
        "dtype": "float32",
        "device": "cpu",
        "hook_class": "UnifiedProbeSeam (single AtlasSeam adapter across all 16 families)",
        "autoregressive_steps": gen_steps,
        "families_passed": sum(1 for v in per_family.values() if v["pass"]),
        "families_total": len(per_family),
        "all_passed": all_passed,
        "per_family": per_family,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real pretrained family demos for atlas-transformers.")
    parser.add_argument("--qwen3-dir", type=str, default=None, help="Optional override dir for Qwen/Qwen3-4B snapshot")
    parser.add_argument("--whisper-dir", type=str, default=None, help="Optional override dir for openai/whisper-small.en snapshot")
    parser.add_argument("--bge-dir", type=str, default=None, help="Optional override dir for BAAI/bge-small-en-v1.5 snapshot")
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "evidence" / "live_family_demos.json"))
    args = parser.parse_args()

    import transformers

    print("[Demo 1/4] Running Qwen/Qwen3-4B (bf16, 3 sharded SafeTensors, 16 greedy tokens)...")
    d1 = run_demo1_qwen3_4b(model_dir=args.qwen3_dir, max_new_tokens=16)
    print(
        f"  -> tokens={d1['token_match_count']}/{d1['max_new_tokens']}, "
        f"step0_diff={d1['first_step_logit_max_abs_diff']:.6g}, "
        f"seam_off={d1['atlas_seam_live_demo']['toggle_off_max_abs_diff']}, "
        f"seam_on={d1['atlas_seam_live_demo']['toggle_on_max_abs_diff']:.4g}"
    )
    print(f"  -> HF:    {d1['hf_generated_text']!r}")
    print(f"  -> Atlas: {d1['atlas_generated_text']!r}")

    print("[Demo 2/4] Running openai/whisper-small.en (fp32, synthetic deterministic formant audio)...")
    d2 = run_demo2_whisper_small_en(model_dir=args.whisper_dir, max_new_tokens=8)
    print(
        f"  -> tokens={d2['token_match_count']}/{d2['max_new_tokens']}, "
        f"enc_diff={d2['encoder_max_abs_diff']:.6g}, dec_diff={d2['decoder_logits_max_abs_diff']:.6g}, "
        f"text={d2['atlas_decoded_text']!r}"
    )

    print("[Demo 3/4] Running BAAI/bge-small-en-v1.5 (fp32, 3 real English sentences)...")
    d3 = run_demo3_bge_small_en(model_dir=args.bge_dir)
    print(
        f"  -> cls_diff={d3['cls_embedding_max_abs_diff']:.6g}, "
        f"pooler_diff={d3['pooler_output_max_abs_diff']:.6g}, "
        f"sim(s1,s2)={d3['atlas_cosine_sim_s1_s2']} > sim(s1,s3)={d3['atlas_cosine_sim_s1_s3']}"
    )

    print("[Demo 4/4] Running all-16-family unified generation + single-class AtlasSeam matrix...")
    d4 = run_demo4_all_16_family_matrix(gen_steps=8)
    print(f"  -> passed={d4['families_passed']}/{d4['families_total']}")

    receipt = {
        "schema": "atlas_transformers_live_family_demos/v1",
        "certifies_zero_unknowns": False,
        "zero_pickle": True,
        "hardware": _collect_hardware_info(),
        "reference_oracle": {
            "package": "transformers",
            "version": transformers.__version__,
            "torch_version": torch.__version__,
        },
        "demos": {
            "qwen3_4b_real_generation": d1,
            "whisper_small_en_real_speech": d2,
            "bge_small_en_real_embeddings": d3,
            "all_16_family_matrix": d4,
        },
        "scope_and_limitations": [
            "Demo 1 (Qwen/Qwen3-4B) runs in bfloat16 on CPU across 16 greedy tokens; bf16 accumulation order can introduce small floating-point ULP differences relative to fp32.",
            "Demo 2 (openai/whisper-small.en) runs on an explicitly synthetic deterministic 16 kHz formant waveform (not a human speech recording) to verify encoder-decoder parity without bundling external audio files.",
            "Demo 4 (all 16 families) uses tiny deterministic fp32 checkpoints to prove unified multi-token greedy generation and single-class AtlasSeam attachment across every registered family.",
            "Real weights are loaded read-only from the local Hugging Face cache via HF_HUB_CACHE / ~/.cache/huggingface/hub and are never copied into this repository.",
        ],
    }

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
