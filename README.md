# atlas-transformers

From-zero Apache-2.0 declarative transformer inference core replacing per-family modeling copy-paste with a data-driven family registry (`T0`), canonical math primitives (`T1`), a pluggable 4-op execution backend (`T2`), zero-pickle SafeTensors loading, lazy vLLM/SGLang interop, and a `Toggle-OFF == 0.0` universal extension seam.

- `certifies_zero_unknowns: false`
- `zero_pickle: true` (strictly `safetensors.safe_open`; zero `pickle`, zero `torch.load`, zero `eval`/`exec`)
- Reference parity oracle: Hugging Face `transformers 4.57.3` (`torch 2.9.1+cu126`)
- Measurement hardware: AMD Ryzen 9 5900XT 16-Core Processor (`x86_64`, 16 physical / 32 logical cores, 62.69 GiB RAM, `Linux-6.8.0-149-generic-x86_64-with-glibc2.39`, Python `3.12.3`, CPU execution)
- Receipts: [`evidence/parity_and_delta_receipt.json`](evidence/parity_and_delta_receipt.json), [`evidence/live_family_demos.json`](evidence/live_family_demos.json)

## Measured Delta (`t=0` Upstream vs `t=2` From-Zero Core)

Both `t=0` and `t=2` raw Python LOC use the same `bytes.count(b'\n') + 1` convention aligned with `atlas_crap_delta.cli sieve`, and both duplicate-function counts are measured via AST hashing (`min_ast_nodes=25`). Cold-import and RSS numbers are measured on the host CPU above (`AMD Ryzen 9 5900XT`, 16C/32T, 62.69 GiB RAM).

| Metric | `transformers 4.57.3` (`t=0`) | `atlas-transformers 0.1.0` (`t=2`) | Ratio |
|---|---:|---:|---:|
| Package Python files | 2,214 | 11 (+ 371-line `registry.json`) | 201.27x fewer |
| Package raw Python LOC (`count('\n')+1`) | 1,167,869 | 2,237 | 522.07x smaller |
| `# Copied from` markers | 2,962 | 0 | — |
| Exact-duplicate functions (`t0_exact_dup_funcs`) | 9,527 | 0 | — |
| Alpha-normalized duplicate functions (`t1_alpha_dup_funcs`) | — | 0 | — |
| Cold import (package only, median of 5) | 1,839.04 ms | 10.184 ms | 180.58x faster |
| Cold import (`atlas_transformers` + `torch`, median of 5) | 1,839.04 ms | 976.063 ms | 1.88x faster |
| Peak RSS (package only) | 465.98 MB | 24.69 MB | 18.87x lower |
| Peak RSS (`atlas_transformers` + `torch`) | 465.98 MB | 445.39 MB | 1.05x lower |
| `AtlasSeam` Toggle-OFF diff | — | `0.0` (bit-exact `torch.equal`) | exact identity |

Top-level `import atlas_transformers` never imports `torch`, `vllm`, `sglang`, or `transformers`. Execution modules load lazily on attribute access.

## Show, Not Tell: Live Pretrained Demos

Executed via [`demos/run_family_demos.py`](demos/run_family_demos.py) on read-only local Hugging Face snapshots (CPU, `AMD Ryzen 9 5900XT`, 16C/32T, 62.69 GiB RAM) against pinned `transformers 4.57.3`. Full JSON receipt: [`evidence/live_family_demos.json`](evidence/live_family_demos.json).

### 1. Real 4B Causal LM Multi-Token Generation (`Qwen/Qwen3-4B`, `bfloat16`, 3 Sharded `.safetensors`)

- Checkpoint: `Qwen/Qwen3-4B` @ `1cfa9a7208912126459214e8b04321603b3df60c` (`4,022,468,096` parameters, 3 shards, `bfloat16`, CPU)
- Prompt: `"The Pythagorean theorem states that in a right triangle,"` (16 greedy tokens, KV cache enabled)
- `transformers 4.57.3` output: `" the square of the hypotenuse is equal to the sum of the squares of"`
- `atlas-transformers` output: `" the square of the hypotenuse is equal to the sum of the squares of"`
- Token exact match: `16 / 16` (`1.0`); step-0 logit `max_abs_diff = 0.0`; all-16-step logit `max_abs_diff = 0.0`
- Wall time: load `0.256 s` (HF) vs `0.008 s` (Atlas zero-pickle SafeTensors); 16-token greedy decode `18.459 s` (HF) vs `10.471 s` (Atlas)
- Live `AtlasSeam` (`post_attn`, `mlp_or_moe_residual`, `pre_lm_head` at layer 35):
  - Toggle-OFF: `max_abs_diff = 0.0` (`bit_exact = true`, `0` hooks fired)
  - Toggle-ON: `max_abs_diff = 1.34375` (`post_attn:35`, `mlp_or_moe_residual:35`, `pre_lm_head:None` fired)
  - Toggle-OFF restored: `max_abs_diff = 0.0` (`bit_exact = true`, `0` hooks fired)

### 2. Real Speech Encoder-Decoder (`openai/whisper-small.en`, `float32`)

- Checkpoint: `openai/whisper-small.en` @ `e8727524f962ee844a7319d92be39ac1bd25655a` (`241,734,144` parameters, `float32`, CPU)
- Input: explicitly synthetic deterministic 16 kHz formant waveform (`2.0 s`, log-mel shape `[1, 80, 3000]`), decoder prefix `[50257, 50362]`
- `transformers 4.57.3` & `atlas-transformers` decoded text: `" (electronic whooshing)<|endoftext|>"`
- Token exact match: `8 / 8` (`1.0`); encoder `max_abs_diff = 0.0`; decoder logits `max_abs_diff = 0.0`; wall time `5.986 s` (HF) vs `3.701 s` (Atlas)
- Live `AtlasSeam`: Toggle-OFF `0.0` (`bit_exact = true`), Toggle-ON `0.386557` (5 hook points fired), Toggle-OFF restored `0.0` (`bit_exact = true`)

### 3. Real Semantic Embeddings (`BAAI/bge-small-en-v1.5`, `float32`)

- Checkpoint: `BAAI/bge-small-en-v1.5` @ `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` (`33,360,512` parameters, `float32`, CPU)
- Sentences: `s1` (Pythagorean theorem), `s2` (Euclidean right-triangle paraphrase), `s3` (sourdough bread fermentation)
- Parity: `last_hidden_state`, CLS embedding, and `pooler_output` all `max_abs_diff = 0.0` (`<= 1e-5`)
- Normalized CLS cosine similarity (identical across HF and Atlas, diff `0.0`): `sim(s1, s2) = 0.796690 > sim(s1, s3) = 0.392374`
- Live `AtlasSeam`: Toggle-OFF `0.0` (`bit_exact = true`), Toggle-ON `0.079104` (4 hook points fired), Toggle-OFF restored `0.0` (`bit_exact = true`)

### 4. All-16-Family Unified Generation & Single-Class `AtlasSeam` Matrix

One shared adapter class (`UnifiedProbeSeam` in [`demos/run_family_demos.py`](demos/run_family_demos.py)) attaches across all 16 registered families (`16 / 16 PASS`): every autoregressive family (`11` causal LMs + `whisper`) matches `8 / 8` greedy token IDs against `transformers 4.57.3` with KV caching (`max_abs_diff <= 1.64e-07`), every encoder/vision family matches output tensors (`max_abs_diff <= 3.58e-07`), and every family satisfies bit-exact `0.0` Toggle-OFF and deterministic Toggle-ON round-trips.

## Verified Phase-1 Parity (`16 / 16` Families, fp32 `<= 1e-5`)

Measured live against pinned `transformers 4.57.3` on identical random-init fp32 checkpoints (`hidden_size=64, 2 layers, 4 heads, vocab_size=256`, CPU on `AMD Ryzen 9 5900XT`, 16C/32T, 62.69 GiB RAM).

| Family | Engine | Full `max_abs_diff` | KV-Cache / Pooler `max_abs_diff` | HF fp32 (ms) | Atlas fp32 (ms) | Pass (`<= 1e-5`) |
|---|---|---:|---:|---:|---:|:---:|
| `llama` | `causal_lm` | `0.0` | `1.79e-07` (KV) | 3.986 | 0.811 | PASS |
| `mistral` | `causal_lm` | `0.0` | `2.09e-07` (KV) | 3.915 | 0.822 | PASS |
| `qwen2` | `causal_lm` | `0.0` | `1.49e-07` (KV) | 3.946 | 0.811 | PASS |
| `qwen3` | `causal_lm` | `0.0` | `1.79e-07` (KV) | 4.122 | 0.912 | PASS |
| `qwen3_moe` | `causal_lm` | `1.19e-07` | `1.79e-07` (KV) | 5.075 | 1.650 | PASS |
| `mixtral` | `causal_lm` | `1.49e-07` | `1.79e-07` (KV) | 5.191 | 1.610 | PASS |
| `gemma2` | `causal_lm` | `3.87e-07` | `2.98e-07` (KV) | 7.312 | 1.129 | PASS |
| `phi3` | `causal_lm` | `0.0` | `1.79e-07` (KV) | 3.941 | 0.811 | PASS |
| `deepseek_v3` | `causal_lm` | `0.0` | `2.38e-07` (KV) | 4.916 | 1.552 | PASS |
| `gpt2` | `causal_lm` | `0.0` | `1.79e-07` (KV) | 3.870 | 0.560 | PASS |
| `gpt_neox` | `causal_lm` | `0.0` | `2.24e-07` (KV) | 3.851 | 0.693 | PASS |
| `bert` | `encoder` | `0.0` | `0.0` (pooler) | 0.693 | 0.485 | PASS |
| `roberta` | `encoder` | `0.0` | `0.0` (pooler) | 0.745 | 0.482 | PASS |
| `whisper` | `whisper` | `0.0` | `0.0` (enc) / `1.64e-07` (KV) | 5.174 | 1.382 | PASS |
| `clip` | `vision_encoder` | `0.0` | `0.0` (pooler) | 0.635 | 0.516 | PASS |
| `siglip` | `vision_encoder` | `0.0` | `6.56e-07` (pooler) | 0.841 | 0.621 | PASS |

## Architecture (`T0 -> T1 -> T2`)

- **`T0` Declarative Registry** (`atlas_transformers/specs/registry.json`): Single JSON table specifying normalization variant, RoPE layout (standard, partial, MLA interleaved), QK-norm, attention bias, sliding window, logit softcapping, MLP/MoE wiring, and HF weight-key mapping.
- **`T1` Canonical Math Primitives** (`atlas_transformers/primitives.py`): One `rms_norm`, one `layer_norm`, one `rotary_emb` (`rotate_half` + standard/NTK/YaRN), one `repeat_kv`, one `sdpa_attention`, one `mlp_block`, one `moe_topk_router`, one `KVCache`, and one `safe_safetensors_loader`.
- **`T2` Pluggable 4-Op Backend** (`atlas_transformers/backend.py`): `ExecutionBackend` protocol (`attention`, `linear`, `all_reduce`, `load_weights`) with pure PyTorch SDPA (`PyTorchSDPABackend`) as default.
- **Universal Extension Seam** (`atlas_transformers/seam.py`): Single opt-in hook registry (`pre_norm`, `post_rope`, `kv_cache`, `post_attn`, `mlp_or_moe_residual`, `pre_lm_head`), disabled by default (`enabled=False`) for bit-exact `0.0` identity. Supports Atlas Molt/Bolt, Verified Ledger injection, N-Gram caches, ternary kernels, LFG (Language Falsification Generator) residual seams, and Stanford Hazy Research Plato's Key adapters across all registered families from one seam.
- **Unified Engines & HF Bridge** (`atlas_transformers/engine.py`, `atlas_transformers/bridge.py`): `_AtomicEngineBase` + `AtomicCausalLM`, `AtomicEncoder`, `AtomicVisionEncoder`, `AtomicWhisper`, plus `AutoModelForCausalLM.from_pretrained`, `AutoModel.from_pretrained`, `from_hf_model`, and `from_hf_state_dict`.
- **Lazy Serving Interop** (`atlas_transformers/interop/`): `_InteropBackendBase` (`_base.py`), `vllm_adapter.py` (`VLLMPagedAttentionBackend`, `register_with_vllm`), and `sglang_adapter.py` (`SGLangRadixAttentionBackend`, `register_with_sglang`) with zero import overhead when `vllm`/`sglang` are absent.

## Quick Usage

```python
from atlas_transformers import AtlasSeam, AutoModelForCausalLM

seam = AtlasSeam(enabled=False)  # Toggle-OFF == 0.0 bit-exact identity
model = AutoModelForCausalLM.from_pretrained("path/to/hf_safetensors_dir", seam=seam)
out = model(input_ids, use_cache=True)
```

## Verification Commands

```bash
python -B -m unittest discover -s tests -v
python -B scripts/measure_receipt.py
python -B demos/run_family_demos.py
sha256sum --strict -c SHA256SUMS.txt
```

## Scope, Limitations, and Unknowns (`certifies_zero_unknowns: false`)

1. **Checkpoint scale and precision:** Full-family differential fp32 parity is measured on tiny random-init CPU checkpoints (`hidden_size=64, 2 layers, 4 heads, vocab_size=256`); live pretrained verification covers `Qwen/Qwen3-4B` (`bf16`), `openai/whisper-small.en` (`fp32`, synthetic deterministic formant audio), and `BAAI/bge-small-en-v1.5` (`fp32`) on CPU. Larger 7B-671B weights, fp8/int4 kernels, and multi-GPU tensor-parallel collectives remain unmeasured here.
2. **Supported families:** Only the 16 Phase-1 families listed above are implemented and verified. Any other `model_type` raises `KeyError`.
3. **Serving adapters:** `vllm_adapter.py` and `sglang_adapter.py` are verified against stub registry and attention contracts; live serving requires installing optional `vllm` or `sglang` dependencies.
4. **Omitted components:** Training autograd, tokenizers, beam-search generation loops, and Hugging Face Hub network downloaders are intentionally excluded.

## Attribution & License

Apache-2.0 (`LICENSE`). Upstream acknowledgements and earliest paper first-finder citations are documented in [`ACKNOWLEDGEMENTS.md`](ACKNOWLEDGEMENTS.md).
