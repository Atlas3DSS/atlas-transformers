# atlas-transformers

From-zero Apache-2.0 declarative transformer inference core replacing per-family modeling copy-paste with a data-driven family registry (`T0`), canonical math primitives (`T1`), a pluggable 4-op execution backend (`T2`), zero-pickle SafeTensors loading, lazy vLLM/SGLang interop, and a `Toggle-OFF == 0.0` universal extension seam.

- `certifies_zero_unknowns: false`
- `zero_pickle: true` (strictly `safetensors.safe_open`; zero `pickle`, zero `torch.load`, zero `eval`/`exec`)
- Reference parity oracle: Hugging Face `transformers 4.57.3` (`torch 2.9.1+cu126`)
- Measurement hardware: AMD Ryzen 9 5900XT 16-Core Processor (`x86_64`, 16 physical / 32 logical cores, 62.69 GiB RAM, `Linux-6.8.0-149-generic-x86_64-with-glibc2.39`, Python `3.12.3`, CPU execution)
- Receipts: [`evidence/parity_and_delta_receipt.json`](evidence/parity_and_delta_receipt.json), [`evidence/live_family_demos.json`](evidence/live_family_demos.json), [`evidence/speculative_4state_benchmark.json`](evidence/speculative_4state_benchmark.json)

## Measured Delta (`t=0` Upstream vs `t=2` From-Zero Core)

Both `t=0` and `t=2` raw Python LOC use the same `bytes.count(b'\n') + 1` convention aligned with `atlas_crap_delta.cli sieve`, and both duplicate-function counts are measured via AST hashing (`min_ast_nodes=25`). Cold-import and RSS numbers are measured on the host CPU above (`AMD Ryzen 9 5900XT`, 16C/32T, 62.69 GiB RAM).

| Metric | `transformers 4.57.3` (`t=0`) | `atlas-transformers 0.1.0` (`t=2`) | Ratio |
|---|---:|---:|---:|
| Package Python files | 2,214 | 12 (+ 371-line `registry.json`) | 184.50x fewer |
| Package raw Python LOC (`count('\n')+1`) | 1,167,869 | 3,127 | 373.48x smaller |
| `# Copied from` markers | 2,962 | 0 | — |
| Exact-duplicate functions (`t0_exact_dup_funcs`) | 9,527 | 0 | — |
| Alpha-normalized duplicate functions (`t1_alpha_dup_funcs`) | — | 0 | — |
| Cold import (package only, median of 5) | 1,839.04 ms | 10.044 ms | 183.10x faster |
| Cold import (`atlas_transformers` + `torch`, median of 5) | 1,839.04 ms | 948.209 ms | 1.94x faster |
| Peak RSS (package only) | 465.98 MB | 24.72 MB | 18.85x lower |
| Peak RSS (`atlas_transformers` + `torch`) | 465.98 MB | 445.65 MB | 1.05x lower |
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
| `llama` | `causal_lm` | `0.0` | `1.79e-07` (KV) | 3.822 | 0.742 | PASS |
| `mistral` | `causal_lm` | `0.0` | `2.09e-07` (KV) | 3.786 | 0.754 | PASS |
| `qwen2` | `causal_lm` | `0.0` | `1.49e-07` (KV) | 3.685 | 0.730 | PASS |
| `qwen3` | `causal_lm` | `0.0` | `1.79e-07` (KV) | 3.878 | 0.825 | PASS |
| `qwen3_moe` | `causal_lm` | `1.19e-07` | `1.79e-07` (KV) | 4.719 | 1.375 | PASS |
| `mixtral` | `causal_lm` | `1.49e-07` | `1.79e-07` (KV) | 4.638 | 1.342 | PASS |
| `gemma2` | `causal_lm` | `3.87e-07` | `2.98e-07` (KV) | 6.704 | 0.984 | PASS |
| `phi3` | `causal_lm` | `0.0` | `1.79e-07` (KV) | 3.743 | 0.739 | PASS |
| `deepseek_v3` | `causal_lm` | `0.0` | `2.38e-07` (KV) | 4.507 | 1.318 | PASS |
| `gpt2` | `causal_lm` | `0.0` | `1.79e-07` (KV) | 3.514 | 0.497 | PASS |
| `gpt_neox` | `causal_lm` | `0.0` | `2.24e-07` (KV) | 3.641 | 0.591 | PASS |
| `bert` | `encoder` | `0.0` | `0.0` (pooler) | 0.614 | 0.410 | PASS |
| `roberta` | `encoder` | `0.0` | `0.0` (pooler) | 0.683 | 0.421 | PASS |
| `whisper` | `whisper` | `0.0` | `0.0` (enc) / `1.64e-07` (KV) | 4.583 | 1.139 | PASS |
| `clip` | `vision_encoder` | `0.0` | `0.0` (pooler) | 0.545 | 0.426 | PASS |
| `siglip` | `vision_encoder` | `0.0` | `6.56e-07` (pooler) | 0.727 | 0.525 | PASS |

## 4-State Dynamical Speculative Decode Stick (`atlas_transformers/speculative.py`)

Opt-in (`Toggle-OFF == 0.0` default) dynamical speculative decoding combining a 4-state hysteresis stick (`01_NO_GOOD`, `00-_LIKELY_NO_GOOD`, `00+_MAYBE_GOOD`, `10_PROBABLY_GOOD`), a bounded `T0` prefix-nogood cache, a zero-FLOP `T1` suffix/n-gram drafter, and exact Leviathan/Chen rejection sampling (using renormalized `q'` after `NO_GOOD` masking). Full receipt: [`evidence/speculative_4state_benchmark.json`](evidence/speculative_4state_benchmark.json).

- **`K1` Exact Greedy Identity:** `100.0%` token-for-token match vs plain target across all workloads (`96/96` on real `Qwen/Qwen3-4B`, `120/120` on the neural-draft suite).
- **`K2` Analytical & End-to-End Stochastic Exactness:** Pre-sample distribution-level gating (`max(q_active)`, `H(q_active)`) eliminates post-sample selection bias; verified by both exact analytical expectation (`test_k2_exact_stochastic_distribution_with_nogood_masking`, `max_tv_diff < 1e-6`) and end-to-end `speculative_generate(..., policy='4state_stick', temperature=1.0)` regression tests (`test_k2_end_to_end_speculative_generate_zero_selection_bias`).
- **Real `Qwen/Qwen3-4B` (`4.02B` params, `bfloat16`, CPU, zero extra draft weights — `T1 SuffixNGram + T0 Nogood`, 3 workloads x 32 tokens = 96 tokens):**

| Arm | Exact Match | Target Forwards | Wasted Verify Tokens | Verify Efficiency | Accepted / Target Step | Total Wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| `plain_target` | `96/96` (`1.0`) | 96 | 0 | 1.000 | 1.000 | 119.95 |
| `static_k4` | `96/96` (`1.0`) | 60 | 41 | 0.694 | 1.600 | 118.72 |
| `static_k8` | `96/96` (`1.0`) | 57 | 86 | 0.520 | 1.684 | 131.31 |
| **`4state_stick`** | **`96/96` (`1.0`)** | **55** | **44** | **0.679** | **1.745** | **117.87** |

On `high_redundancy_code_edit` (32 tokens), `4state_stick` needed **3** target forward passes (`0` wasted, `29` `10_PROBABLY_GOOD` stretched tokens) vs `32` (`plain_target`), `8` (`static_k4`), and `5` (`static_k8`). Pooled across all 3 real `Qwen/Qwen3-4B` workloads, `4state_stick` achieved the lowest wall time (`117.87 s`) and highest accepted/target step (`1.745`), while `static_k4` edged pooled verify efficiency (`0.694` vs `0.679`) on `math_formula_continuation`.

- **Small Neural-Draft Pair (`qwen3`, `fp32`, CPU, 3 workloads x 40 tokens = 120 tokens):** `4state_stick` beat both static speculative baselines across all 3 workloads — target forwards `93` (vs `119`/`119`), draft forwards `72` (vs `434`/`820`), wasted verify tokens `82` (vs `433`/`819`), verify efficiency `0.588` (vs `0.213`/`0.125`), wall `0.2887 s` (vs `0.8181 s` `static_k4` / `1.3797 s` `static_k8`). **Two explicit caveats:** (1) `plain_target` wall time was `0.1598 s` (faster than all speculative arms on this tiny synthetic pair because draft and target are identical 4-layer CPU models); (2) `_draft_static_burst` uses the neural draft only when `draft_model` is provided (`t1_draft_tokens=0`, neural acceptance `1/434` on `static_k4`), whereas `4state_stick` checks `T1` suffix lookup first (`t1_draft_tokens=48`) before falling back to the neural drafter.
- **`01_NO_GOOD` Nogood-Cache Scope:** Across both non-looping benchmark suites (`qwen3_4b_suite` and `neural_draft_suite`), `01_NO_GOOD` / `T0` nogood hits were `0` (`12` and `62` rejected prefixes recorded, never revisited in 32-40 token non-cycling spans); live nogood pruning and `01_NO_GOOD` state hits are currently verified by the cyclic `_CycleModel` unit test (`test_stick_state_transitions_and_nogood_pruning`).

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
python -B demos/bench_4state_speculative.py
sha256sum --strict -c SHA256SUMS.txt
```

## Scope, Limitations, and Unknowns (`certifies_zero_unknowns: false`)

1. **Checkpoint scale and precision:** Full-family differential fp32 parity is measured on tiny random-init CPU checkpoints (`hidden_size=64, 2 layers, 4 heads, vocab_size=256`); live pretrained verification covers `Qwen/Qwen3-4B` (`bf16`), `openai/whisper-small.en` (`fp32`, synthetic deterministic formant audio), and `BAAI/bge-small-en-v1.5` (`fp32`) on CPU. Larger 7B-671B weights, fp8/int4 kernels, and multi-GPU tensor-parallel collectives remain unmeasured here.
2. **Supported families:** Only the 16 Phase-1 families listed above are implemented and verified. Any other `model_type` raises `KeyError`.
3. **Serving adapters:** `vllm_adapter.py` and `sglang_adapter.py` are verified against stub registry and attention contracts; live serving requires installing optional `vllm` or `sglang` dependencies.
4. **Omitted components:** Training autograd, tokenizers, beam-search generation loops, and Hugging Face Hub network downloaders are intentionally excluded.

## Attribution & License

Apache-2.0 (`LICENSE`). Upstream acknowledgements and earliest paper first-finder citations are documented in [`ACKNOWLEDGEMENTS.md`](ACKNOWLEDGEMENTS.md).
