"""Differential fp32 parity, KV-cache, AtlasSeam Toggle-OFF=0.0, SafeTensors, and interop tests."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import torch
from safetensors.torch import save_file

_REPO_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from atlas_transformers import (
    HOOK_POINTS,
    AtlasSeam,
    AutoModel,
    AutoModelForCausalLM,
    ExecutionBackend,
    KVCache,
    PyTorchSDPABackend,
    SGLangRadixAttentionBackend,
    VLLMPagedAttentionBackend,
    from_hf_model,
    list_families,
    register_with_sglang,
    register_with_vllm,
    safe_safetensors_loader,
)
from atlas_transformers.primitives import sdpa_attention

FP32_TOL = 1e-5


def _build_tiny_hf_models() -> dict[str, tuple[object, str]]:
    """Construct tiny deterministic fp32 HF reference models for all 16 Phase-1 families."""
    from transformers import (
        BertConfig,
        BertModel,
        CLIPVisionConfig,
        CLIPVisionModel,
        DeepseekV3Config,
        DeepseekV3ForCausalLM,
        Gemma2Config,
        Gemma2ForCausalLM,
        GPT2Config,
        GPT2LMHeadModel,
        GPTNeoXConfig,
        GPTNeoXForCausalLM,
        LlamaConfig,
        LlamaForCausalLM,
        MistralConfig,
        MistralForCausalLM,
        MixtralConfig,
        MixtralForCausalLM,
        Phi3Config,
        Phi3ForCausalLM,
        Qwen2Config,
        Qwen2ForCausalLM,
        Qwen3Config,
        Qwen3ForCausalLM,
        Qwen3MoeConfig,
        Qwen3MoeForCausalLM,
        RobertaConfig,
        RobertaModel,
        SiglipVisionConfig,
        SiglipVisionModel,
        WhisperConfig,
        WhisperForConditionalGeneration,
    )

    torch.manual_seed(20261223)
    specs = {
        "llama": (
            LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=256,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                )
            ),
            "causal_lm",
        ),
        "mistral": (
            MistralForCausalLM(
                MistralConfig(
                    vocab_size=256,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    sliding_window=4,
                )
            ),
            "causal_lm",
        ),
        "qwen2": (
            Qwen2ForCausalLM(
                Qwen2Config(
                    vocab_size=256,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                )
            ),
            "causal_lm",
        ),
        "qwen3": (
            Qwen3ForCausalLM(
                Qwen3Config(
                    vocab_size=256,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=16,
                )
            ),
            "causal_lm",
        ),
        "qwen3_moe": (
            Qwen3MoeForCausalLM(
                Qwen3MoeConfig(
                    vocab_size=256,
                    hidden_size=64,
                    intermediate_size=128,
                    moe_intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=16,
                    num_experts=4,
                    num_experts_per_tok=2,
                    decoder_sparse_step=1,
                )
            ),
            "causal_lm",
        ),
        "mixtral": (
            MixtralForCausalLM(
                MixtralConfig(
                    vocab_size=256,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    num_local_experts=4,
                    num_experts_per_tok=2,
                )
            ),
            "causal_lm",
        ),
        "gemma2": (
            Gemma2ForCausalLM(
                Gemma2Config(
                    vocab_size=256,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=16,
                    sliding_window=4,
                )
            ),
            "causal_lm",
        ),
        "phi3": (
            Phi3ForCausalLM(
                Phi3Config(
                    vocab_size=256,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    pad_token_id=0,
                )
            ),
            "causal_lm",
        ),
        "deepseek_v3": (
            DeepseekV3ForCausalLM(
                DeepseekV3Config(
                    vocab_size=256,
                    hidden_size=64,
                    intermediate_size=128,
                    moe_intermediate_size=64,
                    num_hidden_layers=2,
                    first_k_dense_replace=1,
                    num_attention_heads=4,
                    num_key_value_heads=4,
                    kv_lora_rank=16,
                    q_lora_rank=16,
                    qk_rope_head_dim=8,
                    qk_nope_head_dim=8,
                    v_head_dim=16,
                    n_routed_experts=4,
                    n_shared_experts=1,
                    num_experts_per_tok=2,
                    n_group=2,
                    topk_group=1,
                )
            ),
            "causal_lm",
        ),
        "gpt2": (
            GPT2LMHeadModel(
                GPT2Config(
                    vocab_size=256,
                    n_embd=64,
                    n_layer=2,
                    n_head=4,
                    n_positions=64,
                )
            ),
            "causal_lm",
        ),
        "gpt_neox": (
            GPTNeoXForCausalLM(
                GPTNeoXConfig(
                    vocab_size=256,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    rotary_pct=0.25,
                )
            ),
            "causal_lm",
        ),
        "bert": (
            BertModel(
                BertConfig(
                    vocab_size=256,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                )
            ),
            "encoder",
        ),
        "roberta": (
            RobertaModel(
                RobertaConfig(
                    vocab_size=256,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                )
            ),
            "encoder",
        ),
        "whisper": (
            WhisperForConditionalGeneration(
                WhisperConfig(
                    vocab_size=256,
                    d_model=64,
                    encoder_layers=2,
                    decoder_layers=2,
                    encoder_attention_heads=4,
                    decoder_attention_heads=4,
                    encoder_ffn_dim=128,
                    decoder_ffn_dim=128,
                    num_mel_bins=16,
                    max_source_positions=16,
                    max_target_positions=32,
                    pad_token_id=0,
                    bos_token_id=1,
                    eos_token_id=2,
                    decoder_start_token_id=1,
                )
            ),
            "whisper",
        ),
        "clip": (
            CLIPVisionModel(
                CLIPVisionConfig(
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    image_size=32,
                    patch_size=8,
                )
            ),
            "vision_encoder",
        ),
        "siglip": (
            SiglipVisionModel(
                SiglipVisionConfig(
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    image_size=32,
                    patch_size=8,
                )
            ),
            "vision_encoder",
        ),
    }
    for m, _ in specs.values():
        m.eval()
        m.to(torch.float32)
    return specs


class TestLazyImport(unittest.TestCase):
    def test_top_level_import_does_not_load_torch_vllm_sglang(self) -> None:
        code = (
            "import sys, atlas_transformers; "
            "import atlas_transformers.interop.vllm_adapter; "
            "import atlas_transformers.interop.sglang_adapter; "
            "loaded = [m for m in ('torch', 'vllm', 'sglang', 'transformers') if m in sys.modules]; "
            "assert not loaded, f'Eagerly imported forbidden modules: {loaded}'; "
            "assert len(atlas_transformers.list_families()) == 16"
        )
        repo_root = str(pathlib.Path(__file__).resolve().parent.parent)
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")


class TestHFParityAllFamilies(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.models = _build_tiny_hf_models()

    def test_registry_covers_all_16_families(self) -> None:
        self.assertEqual(set(list_families()), set(self.models.keys()))

    def test_all_16_families_fp32_parity_and_kv_cache(self) -> None:
        torch.manual_seed(42)
        input_ids = torch.randint(3, 250, (2, 8), dtype=torch.long)
        roberta_ids = torch.tensor([[3, 12, 45, 7, 1, 1], [8, 22, 19, 31, 44, 1]], dtype=torch.long)
        roberta_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0]], dtype=torch.long)
        pixels = torch.randn(2, 3, 32, 32, dtype=torch.float32)
        mel = torch.randn(2, 16, 32, dtype=torch.float32)
        dec_ids = torch.randint(3, 250, (2, 6), dtype=torch.long)

        for family, (hf_model, kind) in self.models.items():
            with self.subTest(family=family):
                atlas_model = from_hf_model(hf_model)
                with torch.no_grad():
                    if kind == "causal_lm":
                        hf_out = hf_model(input_ids=input_ids, use_cache=False)
                        at_out = atlas_model(input_ids=input_ids, use_cache=False)
                        diff = (hf_out.logits - at_out.logits).abs().max().item()
                        self.assertLessEqual(diff, FP32_TOL, f"{family} full-seq diff={diff}")

                        # Incremental KV-cache decode parity: prefill 6 tokens + decode 2 tokens one-by-one
                        cache = KVCache()
                        p_out = atlas_model(input_ids[:, :6], past_key_values=cache, use_cache=True)
                        d1 = atlas_model(input_ids[:, 6:7], past_key_values=cache, use_cache=True)
                        d2 = atlas_model(input_ids[:, 7:8], past_key_values=cache, use_cache=True)
                        cat_logits = torch.cat([p_out.logits, d1.logits, d2.logits], dim=1)
                        kv_diff = (hf_out.logits - cat_logits).abs().max().item()
                        self.assertLessEqual(kv_diff, FP32_TOL, f"{family} KV-cache diff={kv_diff}")

                    elif kind == "encoder":
                        ids = roberta_ids if family == "roberta" else input_ids
                        mask = roberta_mask if family == "roberta" else torch.ones_like(ids)
                        hf_out = hf_model(input_ids=ids, attention_mask=mask)
                        at_out = atlas_model(input_ids=ids, attention_mask=mask)
                        h_diff = (hf_out.last_hidden_state - at_out.last_hidden_state).abs().max().item()
                        p_diff = (hf_out.pooler_output - at_out.pooler_output).abs().max().item()
                        self.assertLessEqual(h_diff, FP32_TOL, f"{family} hidden diff={h_diff}")
                        self.assertLessEqual(p_diff, FP32_TOL, f"{family} pooler diff={p_diff}")

                    elif kind == "vision_encoder":
                        hf_out = hf_model(pixel_values=pixels)
                        at_out = atlas_model(pixel_values=pixels)
                        h_diff = (hf_out.last_hidden_state - at_out.last_hidden_state).abs().max().item()
                        p_diff = (hf_out.pooler_output - at_out.pooler_output).abs().max().item()
                        self.assertLessEqual(h_diff, FP32_TOL, f"{family} hidden diff={h_diff}")
                        self.assertLessEqual(p_diff, FP32_TOL, f"{family} pooler diff={p_diff}")

                    elif kind == "whisper":
                        hf_out = hf_model(input_features=mel, decoder_input_ids=dec_ids, use_cache=False)
                        at_out = atlas_model(input_features=mel, decoder_input_ids=dec_ids, use_cache=False)
                        enc_diff = (hf_out.encoder_last_hidden_state - at_out.encoder_last_hidden_state).abs().max().item()
                        logit_diff = (hf_out.logits - at_out.logits).abs().max().item()
                        self.assertLessEqual(enc_diff, FP32_TOL, f"whisper enc diff={enc_diff}")
                        self.assertLessEqual(logit_diff, FP32_TOL, f"whisper logits diff={logit_diff}")

                        cache = KVCache()
                        p_out = atlas_model(input_features=mel, decoder_input_ids=dec_ids[:, :4], past_key_values=cache, use_cache=True)
                        d1 = atlas_model(
                            encoder_hidden_states=p_out.encoder_last_hidden_state,
                            decoder_input_ids=dec_ids[:, 4:5],
                            past_key_values=cache,
                            use_cache=True,
                        )
                        d2 = atlas_model(
                            encoder_hidden_states=p_out.encoder_last_hidden_state,
                            decoder_input_ids=dec_ids[:, 5:6],
                            past_key_values=cache,
                            use_cache=True,
                        )
                        cat_logits = torch.cat([p_out.logits, d1.logits, d2.logits], dim=1)
                        kv_diff = (hf_out.logits - cat_logits).abs().max().item()
                        self.assertLessEqual(kv_diff, FP32_TOL, f"whisper KV-cache diff={kv_diff}")


class TestAtlasSeamToggleOffExactZero(unittest.TestCase):
    def test_toggle_off_is_bit_exact_zero_and_toggle_on_modifies_output(self) -> None:
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(7)
        hf_model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
            )
        ).eval()
        ids = torch.randint(0, 128, (1, 6), dtype=torch.long)

        unhooked = from_hf_model(hf_model, seam=None)
        base_logits = unhooked(ids).logits

        seam = AtlasSeam()  # default enabled=False
        self.assertFalse(seam.enabled)
        fired: list[str] = []

        for hp in HOOK_POINTS:
            def _make_hook(point_name: str):
                def _hook(val, ctx):
                    fired.append(f"{point_name}:{ctx.layer_idx}")
                    if isinstance(val, tuple):
                        return tuple(t + 0.01 for t in val)
                    return val + 0.01
                return _hook
            seam.register(hp, _make_hook(hp))

        hooked = from_hf_model(hf_model, seam=seam)

        # Toggle OFF -> bit-exact 0.0 diff and 0 hooks invoked
        off_logits = hooked(ids).logits
        self.assertEqual(fired, [])
        self.assertEqual((base_logits - off_logits).abs().max().item(), 0.0)
        self.assertTrue(torch.equal(base_logits, off_logits))

        # Toggle ON -> deterministic change across all 6 hook points
        seam.enable()
        on_logits = hooked(ids).logits
        self.assertGreater((base_logits - on_logits).abs().max().item(), 1e-4)
        for hp in HOOK_POINTS:
            self.assertTrue(any(entry.startswith(f"{hp}:") for entry in fired), f"Hook {hp} did not fire")

        # Toggle back OFF -> bit-exact 0.0 restored
        fired.clear()
        seam.disable()
        restored_logits = hooked(ids).logits
        self.assertEqual(fired, [])
        self.assertEqual((base_logits - restored_logits).abs().max().item(), 0.0)
        self.assertTrue(torch.equal(base_logits, restored_logits))


class TestSafeTensorsDiskRoundTrip(unittest.TestCase):
    def test_safetensors_roundtrip_and_zero_pickle_rejection(self) -> None:
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(99)
        hf_model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
            )
        ).eval()
        ids = torch.randint(0, 128, (2, 5), dtype=torch.long)
        with torch.no_grad():
            hf_logits = hf_model(ids).logits

        with tempfile.TemporaryDirectory() as tmp:
            tdir = pathlib.Path(tmp)
            (tdir / "config.json").write_text(json.dumps(hf_model.config.to_dict()), encoding="utf-8")
            # Save cloned contiguous tensors (handles tied weights cleanly)
            sd = {k: v.detach().clone().contiguous() for k, v in hf_model.state_dict().items()}
            save_file(sd, str(tdir / "model.safetensors"))

            loaded = AutoModelForCausalLM.from_pretrained(tdir)
            at_logits = loaded(ids).logits
            diff = (hf_logits - at_logits).abs().max().item()
            self.assertLessEqual(diff, FP32_TOL)

            # AutoModel also dispatches cleanly
            loaded_auto = AutoModel.from_pretrained(tdir)
            self.assertTrue(torch.equal(at_logits, loaded_auto(ids).logits))

            # Non-safetensors weight files must be rejected
            fake_bin = tdir / "pytorch_model.bin"
            fake_bin.write_bytes(b"not-a-safetensors-file")
            with self.assertRaises(ValueError):
                safe_safetensors_loader(fake_bin)

    def test_sharded_safetensors_and_tied_lm_head(self) -> None:
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(123)
        hf_model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                tie_word_embeddings=True,
            )
        ).eval()
        ids = torch.randint(0, 128, (1, 5), dtype=torch.long)
        with torch.no_grad():
            hf_logits = hf_model(ids).logits

        with tempfile.TemporaryDirectory() as tmp:
            tdir = pathlib.Path(tmp)
            (tdir / "config.json").write_text(json.dumps(hf_model.config.to_dict()), encoding="utf-8")
            sd = {k: v.detach().clone().contiguous() for k, v in hf_model.state_dict().items() if k != "lm_head.weight"}
            keys = sorted(sd.keys())
            mid = len(keys) // 2
            s1 = {k: sd[k] for k in keys[:mid]}
            s2 = {k: sd[k] for k in keys[mid:]}
            save_file(s1, str(tdir / "model-00001-of-00002.safetensors"))
            save_file(s2, str(tdir / "model-00002-of-00002.safetensors"))
            weight_map = {k: "model-00001-of-00002.safetensors" for k in s1}
            weight_map.update({k: "model-00002-of-00002.safetensors" for k in s2})
            (tdir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": weight_map}),
                encoding="utf-8",
            )
            loaded = AutoModelForCausalLM.from_pretrained(tdir)
            diff = (hf_logits - loaded(ids).logits).abs().max().item()
            self.assertLessEqual(diff, FP32_TOL)


class TestInteropContracts(unittest.TestCase):
    def test_vllm_and_sglang_registry_and_backend_contracts(self) -> None:
        from transformers import LlamaConfig, LlamaForCausalLM

        class _StubRegistry:
            def __init__(self) -> None:
                self.registered: dict[str, object] = {}

            def register_model(self, arch: str, cls_ref: object) -> None:
                self.registered[arch] = cls_ref

        vllm_reg = _StubRegistry()
        vllm_arches = register_with_vllm(vllm_reg)
        self.assertIn("LlamaForCausalLM", vllm_arches)
        self.assertEqual(len(vllm_reg.registered), 11)

        sglang_reg = _StubRegistry()
        sglang_arches = register_with_sglang(sglang_reg)
        self.assertIn("DeepseekV3ForCausalLM", sglang_arches)
        self.assertEqual(len(sglang_reg.registered), 11)

        # Verify both backends satisfy ExecutionBackend protocol and execute through AtomicCausalLM
        torch.manual_seed(11)
        hf_model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
            )
        ).eval()
        ids = torch.randint(0, 128, (1, 5), dtype=torch.long)
        base_logits = from_hf_model(hf_model, backend=PyTorchSDPABackend())(ids).logits

        vllm_calls: list[int | None] = []
        def _vllm_attn_stub(q, k, v, **kw):
            vllm_calls.append(kw.pop("layer_idx", None))
            return sdpa_attention(q, k, v, **kw)

        vllm_backend = VLLMPagedAttentionBackend(paged_attention_fn=_vllm_attn_stub)
        self.assertIsInstance(vllm_backend, ExecutionBackend)
        vllm_logits = from_hf_model(hf_model, backend=vllm_backend)(ids).logits
        self.assertEqual(vllm_calls, [0, 1])
        self.assertTrue(torch.equal(base_logits, vllm_logits))

        sglang_calls: list[int | None] = []
        def _sglang_attn_stub(q, k, v, **kw):
            sglang_calls.append(kw.pop("layer_idx", None))
            return sdpa_attention(q, k, v, **kw)

        sglang_backend = SGLangRadixAttentionBackend(radix_attention_fn=_sglang_attn_stub)
        self.assertIsInstance(sglang_backend, ExecutionBackend)
        sglang_logits = from_hf_model(hf_model, backend=sglang_backend)(ids).logits
        self.assertEqual(sglang_calls, [0, 1])
        self.assertTrue(torch.equal(base_logits, sglang_logits))


if __name__ == "__main__":
    unittest.main()
