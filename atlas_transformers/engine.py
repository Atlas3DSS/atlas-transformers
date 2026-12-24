"""Unified atomic model engines driven by ``specs/registry.json``.

Four compact engines cover all 16 Phase-1 model families without copy-pasted
per-model class hierarchies:
- ``AtomicCausalLM``: Llama, Mistral, Qwen2, Qwen3, Qwen3-MoE, Mixtral,
  Gemma2, Phi3, DeepSeek-V3, GPT-2, GPT-NeoX.
- ``AtomicEncoder``: BERT, RoBERTa.
- ``AtomicVisionEncoder``: CLIP Vision, SigLIP Vision.
- ``AtomicWhisper``: Whisper Encoder-Decoder.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import torch
import torch.nn.functional as F

from .backend import ExecutionBackend, PyTorchSDPABackend
from .primitives import (
    KVCache,
    activation_fn,
    build_rope_cos_sin,
    compute_rope_inv_freq,
    layer_norm,
    mlp_block,
    moe_topk_router,
    rms_norm,
    rotary_emb,
)
from .seam import AtlasSeam
from .specs import get_family_spec


@dataclasses.dataclass
class ModelOutput:
    """Minimal structured output returned by all atomic engines."""

    last_hidden_state: torch.Tensor
    logits: torch.Tensor | None = None
    pooler_output: torch.Tensor | None = None
    past_key_values: KVCache | None = None
    encoder_last_hidden_state: torch.Tensor | None = None


def _norm(
    x: torch.Tensor,
    weights: dict[str, torch.Tensor],
    key: str,
    norm_type: str,
    eps: float,
) -> torch.Tensor:
    w = weights[f"{key}.weight"]
    if norm_type == "rms_norm":
        return rms_norm(x, w, eps=eps, plus_one=False)
    if norm_type == "rms_norm_plus_one":
        return rms_norm(x, w, eps=eps, plus_one=True)
    if norm_type == "layer_norm":
        return layer_norm(x, w, weights.get(f"{key}.bias"), eps=eps)
    raise ValueError(f"Unsupported norm_type {norm_type!r}")


def _yarn_mscale(scale: float, mscale: float = 1.0) -> float:
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


class AtomicCausalLM:
    """Single data-driven causal LM engine spanning all decoder families in registry.json."""

    def __init__(
        self,
        config: dict[str, Any],
        weights: dict[str, torch.Tensor],
        *,
        backend: ExecutionBackend | None = None,
        seam: AtlasSeam | None = None,
    ) -> None:
        self.config = dict(config)
        self.spec = get_family_spec(config["model_type"])
        if self.spec["engine"] != "causal_lm":
            raise ValueError(f"Family {self.spec['canonical_family']!r} is not a causal_lm engine.")
        self.family = self.spec["canonical_family"]
        self.weights = weights
        self.backend: ExecutionBackend = backend or PyTorchSDPABackend()
        self.seam: AtlasSeam | None = seam

        self.hidden_size = int(config.get("hidden_size") or config["n_embd"])
        self.num_layers = int(config.get("num_hidden_layers") or config["n_layer"])
        self.num_heads = int(config.get("num_attention_heads") or config["n_head"])
        self.num_kv_heads = int(config.get("num_key_value_heads") or self.num_heads)
        self.head_dim = int(config.get("head_dim") or (self.hidden_size // self.num_heads))
        eps_key = self.spec.get("norm_eps_key", "rms_norm_eps")
        self.norm_eps = float(config.get(eps_key, self.spec.get("norm_eps_default", 1e-6)))
        self.norm_type = str(self.spec["norm_type"])
        self.wmap: dict[str, str] = self.spec["weight_map"]
        self.mlp_act = str(
            config.get("hidden_act")
            or config.get("hidden_activation")
            or config.get("activation_function")
            or self.spec.get("mlp_act_default", "silu")
        )

        # Precompute RoPE inverse frequencies if applicable.
        self.pos_embed_type = str(self.spec["pos_embed_type"])
        self.rope_inv_freq: torch.Tensor | None = None
        self.rope_attn_factor: float = 1.0
        if self.pos_embed_type.startswith("rope"):
            theta = float(config.get("rope_theta", self.spec.get("rope_theta_default", 10000.0)))
            max_pos = int(config.get("max_position_embeddings", 2048))
            rope_scaling = config.get("rope_scaling")
            if self.pos_embed_type == "rope_mla":
                rot_dim = int(config["qk_rope_head_dim"])
            elif self.pos_embed_type == "rope_partial":
                rot_dim = int(self.head_dim * float(config.get("rotary_pct", 0.25)))
            else:
                rot_dim = self.head_dim
            self.rope_inv_freq, self.rope_attn_factor = compute_rope_inv_freq(
                rot_dim,
                theta=theta,
                rope_scaling=rope_scaling,
                max_position_embeddings=max_pos,
            )

    def _seam_apply(self, hook_point: str, value: Any, layer_idx: int | None = None, extra: dict[str, Any] | None = None) -> Any:
        if self.seam is not None and self.seam.enabled:
            return self.seam.apply(hook_point, value, family=self.family, layer_idx=layer_idx, extra=extra)
        return value

    def _sliding_window_for_layer(self, layer_idx: int) -> int | None:
        sw = self.config.get("sliding_window")
        if sw is None:
            return None
        if self.spec.get("layer_types_sliding"):
            layer_types = self.config.get("layer_types")
            if layer_types is not None:
                return int(sw) if layer_types[layer_idx] == "sliding_attention" else None
            return int(sw) if (layer_idx % 2 == 0) else None
        if self.family in ("qwen2", "qwen3"):
            if not self.config.get("use_sliding_window", False):
                return None
            max_window_layers = self.config.get("max_window_layers")
            if max_window_layers is not None and layer_idx < int(max_window_layers):
                return None
            return int(sw)
        return int(sw) if self.spec.get("sliding_window_supported") else None

    def _attention_layer(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        *,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None,
        attention_mask: torch.Tensor | None,
        kv_cache: KVCache | None,
        past_len: int,
    ) -> torch.Tensor:
        w = self.weights
        lp = f"{self.wmap['layers_prefix']}.{layer_idx}.{self.wmap['attn_prefix']}"
        bsz, seq_len, _ = hidden_states.shape
        qkv_layout = self.spec["qkv_layout"]
        scale: float | None = None
        softcap: float | None = None

        if qkv_layout == "separate":
            q = self.backend.linear(hidden_states, w[f"{lp}.q_proj.weight"], w.get(f"{lp}.q_proj.bias"))
            k = self.backend.linear(hidden_states, w[f"{lp}.k_proj.weight"], w.get(f"{lp}.k_proj.bias"))
            v = self.backend.linear(hidden_states, w[f"{lp}.v_proj.weight"], w.get(f"{lp}.v_proj.bias"))
            q = q.view(bsz, seq_len, self.num_heads, self.head_dim)
            k = k.view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            v = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            if self.spec.get("qk_norm"):
                q = rms_norm(q, w[f"{lp}.q_norm.weight"], eps=self.norm_eps)
                k = rms_norm(k, w[f"{lp}.k_norm.weight"], eps=self.norm_eps)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            if cos_sin is not None:
                q, k = rotary_emb(q, k, cos_sin[0], cos_sin[1])
                q, k = self._seam_apply("post_rope", (q, k), layer_idx=layer_idx)
            o_key = f"{lp}.o_proj"
            o_transposed = False
            if self.spec.get("attn_scaling_mode") == "query_pre_attn_scalar":
                qpas = float(self.config.get("query_pre_attn_scalar", self.head_dim))
                scale = qpas**-0.5
            if self.spec.get("attn_logit_softcapping"):
                sc = self.config.get("attn_logit_softcapping")
                softcap = float(sc) if sc is not None else None

        elif qkv_layout == "fused_qkv_proj":
            qkv = self.backend.linear(hidden_states, w[f"{lp}.qkv_proj.weight"], w.get(f"{lp}.qkv_proj.bias"))
            q_size = self.num_heads * self.head_dim
            kv_size = self.num_kv_heads * self.head_dim
            q, k, v = torch.split(qkv, [q_size, kv_size, kv_size], dim=-1)
            q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            if cos_sin is not None:
                q, k = rotary_emb(q, k, cos_sin[0], cos_sin[1])
                q, k = self._seam_apply("post_rope", (q, k), layer_idx=layer_idx)
            o_key = f"{lp}.o_proj"
            o_transposed = False

        elif qkv_layout == "mla":
            q_lora_rank = self.config.get("q_lora_rank")
            kv_lora_rank = int(self.config["kv_lora_rank"])
            qk_nope = int(self.config["qk_nope_head_dim"])
            qk_rope = int(self.config["qk_rope_head_dim"])
            v_dim = int(self.config["v_head_dim"])
            qk_dim = qk_nope + qk_rope

            if q_lora_rank is None:
                q_states = self.backend.linear(hidden_states, w[f"{lp}.q_proj.weight"])
            else:
                q_a = self.backend.linear(hidden_states, w[f"{lp}.q_a_proj.weight"], w.get(f"{lp}.q_a_proj.bias"))
                q_a = rms_norm(q_a, w[f"{lp}.q_a_layernorm.weight"], eps=self.norm_eps)
                q_states = self.backend.linear(q_a, w[f"{lp}.q_b_proj.weight"])
            q_states = q_states.view(bsz, seq_len, self.num_heads, qk_dim).transpose(1, 2)
            q_pass, q_rot = torch.split(q_states, [qk_nope, qk_rope], dim=-1)

            comp_kv = self.backend.linear(
                hidden_states,
                w[f"{lp}.kv_a_proj_with_mqa.weight"],
                w.get(f"{lp}.kv_a_proj_with_mqa.bias"),
            )
            k_latent, k_rot = torch.split(comp_kv, [kv_lora_rank, qk_rope], dim=-1)
            k_normed = rms_norm(k_latent, w[f"{lp}.kv_a_layernorm.weight"], eps=self.norm_eps)
            kv_up = self.backend.linear(k_normed, w[f"{lp}.kv_b_proj.weight"])
            kv_up = kv_up.view(bsz, seq_len, self.num_heads, qk_nope + v_dim).transpose(1, 2)
            k_pass, v = torch.split(kv_up, [qk_nope, v_dim], dim=-1)
            k_rot = k_rot.view(bsz, 1, seq_len, qk_rope)

            assert cos_sin is not None
            interleaved = bool(self.config.get("rope_interleave", True))
            q_rot, k_rot = rotary_emb(q_rot, k_rot, cos_sin[0], cos_sin[1], interleaved=interleaved)
            k_rot = k_rot.expand(*k_pass.shape[:-1], -1)
            q = torch.cat((q_pass, q_rot), dim=-1)
            k = torch.cat((k_pass, k_rot), dim=-1)
            q, k = self._seam_apply("post_rope", (q, k), layer_idx=layer_idx)

            scale = qk_dim**-0.5
            rs = self.config.get("rope_scaling")
            if rs and rs.get("mscale_all_dim"):
                ms = _yarn_mscale(float(rs["factor"]), float(rs["mscale_all_dim"]))
                scale = scale * ms * ms
            o_key = f"{lp}.o_proj"
            o_transposed = False

        elif qkv_layout == "conv1d_c_attn":
            qkv = self.backend.linear(
                hidden_states,
                w[f"{lp}.c_attn.weight"],
                w.get(f"{lp}.c_attn.bias"),
                transposed=True,
            )
            q, k, v = qkv.split(self.hidden_size, dim=-1)
            q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            o_key = f"{lp}.c_proj"
            o_transposed = True

        elif qkv_layout == "neox_fused_qkv":
            qkv = self.backend.linear(
                hidden_states,
                w[f"{lp}.query_key_value.weight"],
                w.get(f"{lp}.query_key_value.bias"),
            )
            qkv = qkv.view(bsz, seq_len, self.num_heads, 3 * self.head_dim).transpose(1, 2)
            q, k, v = qkv.chunk(3, dim=-1)
            if cos_sin is not None:
                q, k = rotary_emb(q, k, cos_sin[0], cos_sin[1])
                q, k = self._seam_apply("post_rope", (q, k), layer_idx=layer_idx)
            o_key = f"{lp}.{self.wmap['o_proj']}"
            o_transposed = False
        else:
            raise ValueError(f"Unsupported qkv_layout {qkv_layout!r}")

        if kv_cache is not None:
            k, v = kv_cache.update(layer_idx, k, v)
        k, v = self._seam_apply("kv_cache", (k, v), layer_idx=layer_idx)

        attn_out = self.backend.attention(
            q,
            k,
            v,
            attn_mask=attention_mask,
            is_causal=True,
            scale=scale,
            sliding_window=self._sliding_window_for_layer(layer_idx),
            softcap=softcap,
            past_len=past_len,
            layer_idx=layer_idx,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)
        attn_out = self.backend.linear(
            attn_out,
            w[f"{o_key}.weight"],
            w.get(f"{o_key}.bias"),
            transposed=o_transposed,
        )
        attn_out = self.backend.all_reduce(attn_out)
        return self._seam_apply("post_attn", attn_out, layer_idx=layer_idx)

    def _is_moe_layer(self, layer_idx: int) -> bool:
        style = self.spec.get("moe_style", "none")
        if style == "none":
            return False
        if style == "deepseek_v3_sigmoid":
            first_k = int(self.config.get("first_k_dense_replace", 0))
            return layer_idx >= first_k and int(self.config.get("n_routed_experts", 0)) > 0
        if style == "softmax_topk":
            if self.family == "qwen3_moe":
                mlp_only = set(self.config.get("mlp_only_layers", []))
                step = int(self.config.get("decoder_sparse_step", 1))
                num_exp = int(self.config.get("num_experts", 0))
                return (layer_idx not in mlp_only) and num_exp > 0 and ((layer_idx + 1) % step == 0)
            return True
        return False

    def _mlp_or_moe_layer(self, hidden_states: torch.Tensor, layer_idx: int) -> torch.Tensor:
        w = self.weights
        mp = f"{self.wmap['layers_prefix']}.{layer_idx}.{self.wmap['mlp_prefix']}"

        if self._is_moe_layer(layer_idx):
            style = str(self.spec["moe_style"])
            num_exp = int(self.config[self.spec["moe_num_experts_key"]])
            top_k = int(self.config.get("num_experts_per_tok", 2))
            gate_key, up_key, down_key = self.spec["moe_expert_keys"]

            if style == "deepseek_v3_sigmoid":
                topk_idx, topk_w = moe_topk_router(
                    hidden_states,
                    w[f"{mp}.gate.weight"],
                    top_k=top_k,
                    style="deepseek_v3_sigmoid",
                    norm_topk_prob=bool(self.config.get("norm_topk_prob", True)),
                    e_score_correction_bias=w.get(f"{mp}.gate.e_score_correction_bias"),
                    n_group=int(self.config.get("n_group", 1)),
                    topk_group=int(self.config.get("topk_group", 1)),
                    routed_scaling_factor=float(self.config.get("routed_scaling_factor", 1.0)),
                )
            else:
                norm_topk = bool(self.config.get("norm_topk_prob", self.spec.get("moe_norm_topk_default", True)))
                topk_idx, topk_w = moe_topk_router(
                    hidden_states,
                    w[f"{mp}.gate.weight"],
                    top_k=top_k,
                    style="softmax_topk",
                    norm_topk_prob=norm_topk,
                )

            orig_shape = hidden_states.shape
            flat = hidden_states.reshape(-1, orig_shape[-1])
            out = torch.zeros_like(flat)
            for exp_i in range(num_exp):
                tok_idx, k_pos = torch.where(topk_idx == exp_i)
                if tok_idx.numel() == 0:
                    continue
                ep = f"{mp}.experts.{exp_i}"
                exp_out = mlp_block(
                    flat[tok_idx],
                    act=self.mlp_act,
                    gate_weight=w[f"{ep}.{gate_key}.weight"],
                    up_weight=w[f"{ep}.{up_key}.weight"],
                    down_weight=w[f"{ep}.{down_key}.weight"],
                )
                out.index_add_(0, tok_idx, (exp_out * topk_w[tok_idx, k_pos, None]).to(out.dtype))
            out = out.view(*orig_shape)

            if style == "deepseek_v3_sigmoid" and f"{mp}.shared_experts.gate_proj.weight" in w:
                sp = f"{mp}.shared_experts"
                shared = mlp_block(
                    hidden_states,
                    act=self.mlp_act,
                    gate_weight=w[f"{sp}.gate_proj.weight"],
                    up_weight=w[f"{sp}.up_proj.weight"],
                    down_weight=w[f"{sp}.down_proj.weight"],
                )
                out = out + shared
            out = self.backend.all_reduce(out)
            return self._seam_apply("mlp_or_moe_residual", out, layer_idx=layer_idx)

        layout = self.spec["mlp_layout"]
        if layout == "gated_separate":
            out = mlp_block(
                hidden_states,
                act=self.mlp_act,
                gate_weight=w[f"{mp}.gate_proj.weight"],
                up_weight=w[f"{mp}.up_proj.weight"],
                down_weight=w[f"{mp}.down_proj.weight"],
            )
        elif layout == "fused_gate_up":
            out = mlp_block(
                hidden_states,
                act=self.mlp_act,
                gate_up_weight=w[f"{mp}.gate_up_proj.weight"],
                down_weight=w[f"{mp}.down_proj.weight"],
            )
        elif layout == "conv1d_fc":
            out = mlp_block(
                hidden_states,
                act=self.mlp_act,
                up_weight=w[f"{mp}.c_fc.weight"],
                up_bias=w.get(f"{mp}.c_fc.bias"),
                down_weight=w[f"{mp}.c_proj.weight"],
                down_bias=w.get(f"{mp}.c_proj.bias"),
                transposed=True,
            )
        elif layout == "standard_fc":
            fc_in = self.wmap["fc_in"]
            fc_out = self.wmap["fc_out"]
            out = mlp_block(
                hidden_states,
                act=self.mlp_act,
                up_weight=w[f"{mp}.{fc_in}.weight"],
                up_bias=w.get(f"{mp}.{fc_in}.bias"),
                down_weight=w[f"{mp}.{fc_out}.weight"],
                down_bias=w.get(f"{mp}.{fc_out}.bias"),
            )
        else:
            raise ValueError(f"Unsupported mlp_layout {layout!r}")

        out = self.backend.all_reduce(out)
        return self._seam_apply("mlp_or_moe_residual", out, layer_idx=layer_idx)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: KVCache | None = None,
        use_cache: bool = False,
    ) -> ModelOutput:
        w = self.weights
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        kv_cache = past_key_values
        if use_cache and kv_cache is None:
            kv_cache = KVCache()
        past_len = kv_cache.seq_len(0) if kv_cache is not None else 0

        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + seq_len, device=device, dtype=torch.long)
            position_ids = position_ids.unsqueeze(0).expand(bsz, -1)

        emb_w = w[f"{self.wmap['embed_tokens']}.weight"]
        hidden_states = F.embedding(input_ids, emb_w)
        if self.spec.get("embed_scale_sqrt_hidden"):
            hidden_states = hidden_states * torch.tensor(self.hidden_size**0.5, dtype=hidden_states.dtype, device=device)

        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.pos_embed_type == "learned_wpe":
            pos_emb = F.embedding(position_ids, w[f"{self.wmap['pos_embed']}.weight"])
            hidden_states = hidden_states + pos_emb
        elif self.rope_inv_freq is not None:
            cos_sin = build_rope_cos_sin(
                position_ids,
                self.rope_inv_freq,
                dtype=hidden_states.dtype,
                attention_factor=self.rope_attn_factor,
            )

        parallel_residual = bool(
            self.spec.get("parallel_residual_key")
            and self.config.get(self.spec["parallel_residual_key"], True)
        )
        pre_and_post = bool(self.spec.get("pre_and_post_norms", False))

        for layer_idx in range(self.num_layers):
            lp = f"{self.wmap['layers_prefix']}.{layer_idx}"
            hidden_states = self._seam_apply("pre_norm", hidden_states, layer_idx=layer_idx)
            residual = hidden_states
            normed = _norm(hidden_states, w, f"{lp}.{self.wmap['input_norm']}", self.norm_type, self.norm_eps)
            attn_out = self._attention_layer(
                normed,
                layer_idx,
                cos_sin=cos_sin,
                attention_mask=attention_mask,
                kv_cache=kv_cache,
                past_len=past_len,
            )

            if pre_and_post:
                attn_out = _norm(attn_out, w, f"{lp}.{self.wmap['post_attn_norm']}", self.norm_type, self.norm_eps)
                hidden_states = residual + attn_out
                residual = hidden_states
                ffn_in = _norm(hidden_states, w, f"{lp}.{self.wmap['pre_ffn_norm']}", self.norm_type, self.norm_eps)
                mlp_out = self._mlp_or_moe_layer(ffn_in, layer_idx)
                mlp_out = _norm(mlp_out, w, f"{lp}.{self.wmap['post_ffn_norm']}", self.norm_type, self.norm_eps)
                hidden_states = residual + mlp_out
            elif parallel_residual:
                mlp_in = _norm(hidden_states, w, f"{lp}.{self.wmap['post_attn_norm']}", self.norm_type, self.norm_eps)
                mlp_out = self._mlp_or_moe_layer(mlp_in, layer_idx)
                hidden_states = mlp_out + attn_out + residual
            else:
                hidden_states = residual + attn_out
                residual = hidden_states
                mlp_in = _norm(hidden_states, w, f"{lp}.{self.wmap['post_attn_norm']}", self.norm_type, self.norm_eps)
                mlp_out = self._mlp_or_moe_layer(mlp_in, layer_idx)
                hidden_states = residual + mlp_out

        hidden_states = _norm(hidden_states, w, self.wmap["final_norm"], self.norm_type, self.norm_eps)
        hidden_states = self._seam_apply("pre_lm_head", hidden_states, layer_idx=None)

        lm_key = f"{self.wmap['lm_head']}.weight"
        lm_w = w[lm_key] if lm_key in w else emb_w
        lm_b = w.get(f"{self.wmap['lm_head']}.bias")
        logits = self.backend.linear(hidden_states, lm_w, lm_b)
        if self.spec.get("final_logit_softcapping"):
            cap = self.config.get("final_logit_softcapping")
            if cap is not None:
                logits = torch.tanh(logits / float(cap)) * float(cap)

        return ModelOutput(
            last_hidden_state=hidden_states,
            logits=logits,
            past_key_values=kv_cache if use_cache else None,
        )

    def __call__(self, *args: Any, **kwargs: Any) -> ModelOutput:
        return self.forward(*args, **kwargs)


class AtomicEncoder:
    """Unified bidirectional Transformer encoder engine for BERT and RoBERTa."""

    def __init__(
        self,
        config: dict[str, Any],
        weights: dict[str, torch.Tensor],
        *,
        backend: ExecutionBackend | None = None,
        seam: AtlasSeam | None = None,
    ) -> None:
        self.config = dict(config)
        self.spec = get_family_spec(config["model_type"])
        if self.spec["engine"] != "encoder":
            raise ValueError(f"Family {self.spec['canonical_family']!r} is not an encoder engine.")
        self.family = self.spec["canonical_family"]
        self.weights = weights
        self.backend: ExecutionBackend = backend or PyTorchSDPABackend()
        self.seam: AtlasSeam | None = seam

        self.hidden_size = int(config["hidden_size"])
        self.num_layers = int(config["num_hidden_layers"])
        self.num_heads = int(config["num_attention_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.eps = float(config.get("layer_norm_eps", self.spec.get("norm_eps_default", 1e-12)))
        self.mlp_act = str(config.get("hidden_act", self.spec.get("mlp_act_default", "gelu")))
        self.pad_token_id = int(config.get("pad_token_id", 1 if self.spec.get("roberta_position_ids") else 0))

    def _seam_apply(self, hook_point: str, value: Any, layer_idx: int | None = None) -> Any:
        if self.seam is not None and self.seam.enabled:
            return self.seam.apply(hook_point, value, family=self.family, layer_idx=layer_idx)
        return value

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> ModelOutput:
        w = self.weights
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        if position_ids is None:
            if self.spec.get("roberta_position_ids"):
                mask = input_ids.ne(self.pad_token_id).to(torch.int32)
                position_ids = (torch.cumsum(mask, dim=1) * mask).to(torch.long) + self.pad_token_id
            else:
                position_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)

        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)

        hidden_states = (
            F.embedding(input_ids, w["embeddings.word_embeddings.weight"])
            + F.embedding(token_type_ids, w["embeddings.token_type_embeddings.weight"])
            + F.embedding(position_ids, w["embeddings.position_embeddings.weight"])
        )
        hidden_states = layer_norm(
            hidden_states,
            w["embeddings.LayerNorm.weight"],
            w["embeddings.LayerNorm.bias"],
            eps=self.eps,
        )

        for layer_idx in range(self.num_layers):
            lp = f"encoder.layer.{layer_idx}"
            hidden_states = self._seam_apply("pre_norm", hidden_states, layer_idx=layer_idx)
            q = self.backend.linear(
                hidden_states,
                w[f"{lp}.attention.self.query.weight"],
                w[f"{lp}.attention.self.query.bias"],
            )
            k = self.backend.linear(
                hidden_states,
                w[f"{lp}.attention.self.key.weight"],
                w[f"{lp}.attention.self.key.bias"],
            )
            v = self.backend.linear(
                hidden_states,
                w[f"{lp}.attention.self.value.weight"],
                w[f"{lp}.attention.self.value.bias"],
            )
            q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

            attn_out = self.backend.attention(q, k, v, attn_mask=attention_mask, is_causal=False, layer_idx=layer_idx)
            attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.hidden_size)
            attn_out = self.backend.linear(
                attn_out,
                w[f"{lp}.attention.output.dense.weight"],
                w[f"{lp}.attention.output.dense.bias"],
            )
            attn_out = self._seam_apply("post_attn", attn_out, layer_idx=layer_idx)
            hidden_states = layer_norm(
                attn_out + hidden_states,
                w[f"{lp}.attention.output.LayerNorm.weight"],
                w[f"{lp}.attention.output.LayerNorm.bias"],
                eps=self.eps,
            )

            mlp_out = mlp_block(
                hidden_states,
                act=self.mlp_act,
                up_weight=w[f"{lp}.intermediate.dense.weight"],
                up_bias=w[f"{lp}.intermediate.dense.bias"],
                down_weight=w[f"{lp}.output.dense.weight"],
                down_bias=w[f"{lp}.output.dense.bias"],
            )
            mlp_out = self._seam_apply("mlp_or_moe_residual", mlp_out, layer_idx=layer_idx)
            hidden_states = layer_norm(
                mlp_out + hidden_states,
                w[f"{lp}.output.LayerNorm.weight"],
                w[f"{lp}.output.LayerNorm.bias"],
                eps=self.eps,
            )

        hidden_states = self._seam_apply("pre_lm_head", hidden_states, layer_idx=None)
        pooler_output: torch.Tensor | None = None
        if "pooler.dense.weight" in w:
            pooler_output = torch.tanh(
                self.backend.linear(hidden_states[:, 0], w["pooler.dense.weight"], w.get("pooler.dense.bias"))
            )
        return ModelOutput(last_hidden_state=hidden_states, pooler_output=pooler_output)

    def __call__(self, *args: Any, **kwargs: Any) -> ModelOutput:
        return self.forward(*args, **kwargs)


class AtomicVisionEncoder:
    """Unified Vision Transformer engine for CLIP Vision and SigLIP Vision."""

    def __init__(
        self,
        config: dict[str, Any],
        weights: dict[str, torch.Tensor],
        *,
        backend: ExecutionBackend | None = None,
        seam: AtlasSeam | None = None,
    ) -> None:
        self.config = dict(config)
        self.spec = get_family_spec(config["model_type"])
        if self.spec["engine"] != "vision_encoder":
            raise ValueError(f"Family {self.spec['canonical_family']!r} is not a vision_encoder engine.")
        self.family = self.spec["canonical_family"]
        self.weights = weights
        self.backend: ExecutionBackend = backend or PyTorchSDPABackend()
        self.seam: AtlasSeam | None = seam

        self.hidden_size = int(config["hidden_size"])
        self.num_layers = int(config["num_hidden_layers"])
        self.num_heads = int(config["num_attention_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.patch_size = int(config["patch_size"])
        self.eps = float(config.get("layer_norm_eps", self.spec.get("norm_eps_default", 1e-5)))
        self.mlp_act = str(config.get("hidden_act", self.spec.get("mlp_act_default", "quick_gelu")))

    def _seam_apply(self, hook_point: str, value: Any, layer_idx: int | None = None) -> Any:
        if self.seam is not None and self.seam.enabled:
            return self.seam.apply(hook_point, value, family=self.family, layer_idx=layer_idx)
        return value

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> ModelOutput:
        w = self.weights
        bsz = pixel_values.shape[0]
        patch_w = w["vision_model.embeddings.patch_embedding.weight"]
        patch_b = w.get("vision_model.embeddings.patch_embedding.bias")
        patches = F.conv2d(
            pixel_values.to(dtype=patch_w.dtype),
            patch_w,
            bias=patch_b,
            stride=self.patch_size,
        )
        hidden_states = patches.flatten(2).transpose(1, 2)

        if self.spec.get("has_class_embedding"):
            cls = w["vision_model.embeddings.class_embedding"].expand(bsz, 1, -1)
            hidden_states = torch.cat((cls, hidden_states), dim=1)

        pos_ids = torch.arange(hidden_states.shape[1], device=pixel_values.device, dtype=torch.long).unsqueeze(0)
        hidden_states = hidden_states + F.embedding(pos_ids, w["vision_model.embeddings.position_embedding.weight"])

        if self.spec.get("has_pre_layernorm"):
            pk = self.spec["pre_layernorm_key"]
            hidden_states = layer_norm(hidden_states, w[f"{pk}.weight"], w[f"{pk}.bias"], eps=self.eps)

        seq_len = hidden_states.shape[1]
        for layer_idx in range(self.num_layers):
            lp = f"vision_model.encoder.layers.{layer_idx}"
            hidden_states = self._seam_apply("pre_norm", hidden_states, layer_idx=layer_idx)
            residual = hidden_states
            normed = layer_norm(hidden_states, w[f"{lp}.layer_norm1.weight"], w[f"{lp}.layer_norm1.bias"], eps=self.eps)

            q = self.backend.linear(normed, w[f"{lp}.self_attn.q_proj.weight"], w[f"{lp}.self_attn.q_proj.bias"])
            k = self.backend.linear(normed, w[f"{lp}.self_attn.k_proj.weight"], w[f"{lp}.self_attn.k_proj.bias"])
            v = self.backend.linear(normed, w[f"{lp}.self_attn.v_proj.weight"], w[f"{lp}.self_attn.v_proj.bias"])
            q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

            attn_out = self.backend.attention(q, k, v, is_causal=False, layer_idx=layer_idx)
            attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.hidden_size)
            attn_out = self.backend.linear(attn_out, w[f"{lp}.self_attn.out_proj.weight"], w[f"{lp}.self_attn.out_proj.bias"])
            attn_out = self._seam_apply("post_attn", attn_out, layer_idx=layer_idx)
            hidden_states = residual + attn_out

            residual = hidden_states
            normed2 = layer_norm(hidden_states, w[f"{lp}.layer_norm2.weight"], w[f"{lp}.layer_norm2.bias"], eps=self.eps)
            mlp_out = mlp_block(
                normed2,
                act=self.mlp_act,
                up_weight=w[f"{lp}.mlp.fc1.weight"],
                up_bias=w[f"{lp}.mlp.fc1.bias"],
                down_weight=w[f"{lp}.mlp.fc2.weight"],
                down_bias=w[f"{lp}.mlp.fc2.bias"],
            )
            mlp_out = self._seam_apply("mlp_or_moe_residual", mlp_out, layer_idx=layer_idx)
            hidden_states = residual + mlp_out

        pool_type = self.spec["pool_type"]
        if pool_type == "cls_post_ln":
            hidden_states = self._seam_apply("pre_lm_head", hidden_states, layer_idx=None)
            pooled = layer_norm(
                hidden_states[:, 0, :],
                w["vision_model.post_layernorm.weight"],
                w["vision_model.post_layernorm.bias"],
                eps=self.eps,
            )
            return ModelOutput(last_hidden_state=hidden_states, pooler_output=pooled)

        if pool_type == "map_head":
            hidden_states = layer_norm(
                hidden_states,
                w["vision_model.post_layernorm.weight"],
                w["vision_model.post_layernorm.bias"],
                eps=self.eps,
            )
            hidden_states = self._seam_apply("pre_lm_head", hidden_states, layer_idx=None)
            pooled: torch.Tensor | None = None
            if "vision_model.head.probe" in w:
                probe = w["vision_model.head.probe"].repeat(bsz, 1, 1)
                in_w = w["vision_model.head.attention.in_proj_weight"]
                in_b = w["vision_model.head.attention.in_proj_bias"]
                wq, wk, wv = in_w.chunk(3, dim=0)
                bq, bk, bv = in_b.chunk(3, dim=0)
                q_h = self.backend.linear(probe, wq, bq).view(bsz, 1, self.num_heads, self.head_dim).transpose(1, 2)
                k_h = self.backend.linear(hidden_states, wk, bk).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
                v_h = self.backend.linear(hidden_states, wv, bv).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
                attn_h = self.backend.attention(q_h, k_h, v_h, is_causal=False)
                attn_h = attn_h.transpose(1, 2).contiguous().reshape(bsz, 1, self.hidden_size)
                attn_h = self.backend.linear(
                    attn_h,
                    w["vision_model.head.attention.out_proj.weight"],
                    w["vision_model.head.attention.out_proj.bias"],
                )
                norm_h = layer_norm(
                    attn_h,
                    w["vision_model.head.layernorm.weight"],
                    w["vision_model.head.layernorm.bias"],
                    eps=self.eps,
                )
                mlp_h = mlp_block(
                    norm_h,
                    act=self.mlp_act,
                    up_weight=w["vision_model.head.mlp.fc1.weight"],
                    up_bias=w["vision_model.head.mlp.fc1.bias"],
                    down_weight=w["vision_model.head.mlp.fc2.weight"],
                    down_bias=w["vision_model.head.mlp.fc2.bias"],
                )
                pooled = (attn_h + mlp_h)[:, 0]
            return ModelOutput(last_hidden_state=hidden_states, pooler_output=pooled)

        raise ValueError(f"Unsupported vision pool_type {pool_type!r}")

    def __call__(self, *args: Any, **kwargs: Any) -> ModelOutput:
        return self.forward(*args, **kwargs)


class AtomicWhisper:
    """Unified Whisper speech encoder-decoder engine."""

    def __init__(
        self,
        config: dict[str, Any],
        weights: dict[str, torch.Tensor],
        *,
        backend: ExecutionBackend | None = None,
        seam: AtlasSeam | None = None,
    ) -> None:
        self.config = dict(config)
        self.spec = get_family_spec(config["model_type"])
        if self.spec["engine"] != "whisper":
            raise ValueError(f"Family {self.spec['canonical_family']!r} is not a whisper engine.")
        self.family = self.spec["canonical_family"]
        self.weights = weights
        self.backend: ExecutionBackend = backend or PyTorchSDPABackend()
        self.seam: AtlasSeam | None = seam

        self.d_model = int(config["d_model"])
        self.enc_layers = int(config["encoder_layers"])
        self.dec_layers = int(config["decoder_layers"])
        self.enc_heads = int(config["encoder_attention_heads"])
        self.dec_heads = int(config["decoder_attention_heads"])
        self.enc_head_dim = self.d_model // self.enc_heads
        self.dec_head_dim = self.d_model // self.dec_heads
        self.act = str(config.get("activation_function", "gelu"))
        self.scale_embedding = bool(config.get("scale_embedding", False))

    def _seam_apply(self, hook_point: str, value: Any, layer_idx: int | None = None) -> Any:
        if self.seam is not None and self.seam.enabled:
            return self.seam.apply(hook_point, value, family=self.family, layer_idx=layer_idx)
        return value

    def _attn(
        self,
        query_in: torch.Tensor,
        kv_in: torch.Tensor,
        prefix: str,
        num_heads: int,
        head_dim: int,
        *,
        is_causal: bool,
        kv_cache: KVCache | None = None,
        cache_idx: int | None = None,
        past_len: int = 0,
    ) -> torch.Tensor:
        w = self.weights
        bsz, q_len, _ = query_in.shape
        kv_len = kv_in.shape[1]
        q = self.backend.linear(query_in, w[f"{prefix}.q_proj.weight"], w.get(f"{prefix}.q_proj.bias"))
        k = self.backend.linear(kv_in, w[f"{prefix}.k_proj.weight"], w.get(f"{prefix}.k_proj.bias"))
        v = self.backend.linear(kv_in, w[f"{prefix}.v_proj.weight"], w.get(f"{prefix}.v_proj.bias"))
        q = q.view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
        k = k.view(bsz, kv_len, num_heads, head_dim).transpose(1, 2)
        v = v.view(bsz, kv_len, num_heads, head_dim).transpose(1, 2)
        if kv_cache is not None and cache_idx is not None:
            k, v = kv_cache.update(cache_idx, k, v)
        out = self.backend.attention(q, k, v, is_causal=is_causal, past_len=past_len, layer_idx=cache_idx)
        out = out.transpose(1, 2).contiguous().reshape(bsz, q_len, self.d_model)
        return self.backend.linear(out, w[f"{prefix}.out_proj.weight"], w.get(f"{prefix}.out_proj.bias"))

    @torch.no_grad()
    def encode(self, input_features: torch.Tensor) -> torch.Tensor:
        w = self.weights
        h = F.gelu(F.conv1d(input_features, w["model.encoder.conv1.weight"], w["model.encoder.conv1.bias"], padding=1))
        h = F.gelu(F.conv1d(h, w["model.encoder.conv2.weight"], w["model.encoder.conv2.bias"], stride=2, padding=1))
        h = h.permute(0, 2, 1)
        pos = w["model.encoder.embed_positions.weight"][: h.shape[1]]
        h = h + pos.to(dtype=h.dtype, device=h.device)

        for i in range(self.enc_layers):
            lp = f"model.encoder.layers.{i}"
            h = self._seam_apply("pre_norm", h, layer_idx=i)
            res = h
            h_n = layer_norm(h, w[f"{lp}.self_attn_layer_norm.weight"], w[f"{lp}.self_attn_layer_norm.bias"])
            a_out = self._attn(h_n, h_n, f"{lp}.self_attn", self.enc_heads, self.enc_head_dim, is_causal=False)
            h = res + self._seam_apply("post_attn", a_out, layer_idx=i)

            res = h
            h_n = layer_norm(h, w[f"{lp}.final_layer_norm.weight"], w[f"{lp}.final_layer_norm.bias"])
            f_out = mlp_block(
                h_n,
                act=self.act,
                up_weight=w[f"{lp}.fc1.weight"],
                up_bias=w[f"{lp}.fc1.bias"],
                down_weight=w[f"{lp}.fc2.weight"],
                down_bias=w[f"{lp}.fc2.bias"],
            )
            h = res + self._seam_apply("mlp_or_moe_residual", f_out, layer_idx=i)

        return layer_norm(h, w["model.encoder.layer_norm.weight"], w["model.encoder.layer_norm.bias"])

    @torch.no_grad()
    def forward(
        self,
        input_features: torch.Tensor | None = None,
        *,
        decoder_input_ids: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        past_key_values: KVCache | None = None,
        use_cache: bool = False,
    ) -> ModelOutput:
        w = self.weights
        if encoder_hidden_states is None:
            if input_features is None:
                raise ValueError("Whisper requires either input_features or encoder_hidden_states.")
            encoder_hidden_states = self.encode(input_features)

        kv_cache = past_key_values
        if use_cache and kv_cache is None:
            kv_cache = KVCache()
        past_len = kv_cache.seq_len(0) if kv_cache is not None else 0

        bsz, tgt_len = decoder_input_ids.shape
        h = F.embedding(decoder_input_ids, w["model.decoder.embed_tokens.weight"])
        if self.scale_embedding:
            h = h * (self.d_model**0.5)
        pos_ids = torch.arange(past_len, past_len + tgt_len, device=decoder_input_ids.device, dtype=torch.long)
        h = h + F.embedding(pos_ids, w["model.decoder.embed_positions.weight"]).unsqueeze(0)

        for i in range(self.dec_layers):
            lp = f"model.decoder.layers.{i}"
            h = self._seam_apply("pre_norm", h, layer_idx=i)
            res = h
            h_n = layer_norm(h, w[f"{lp}.self_attn_layer_norm.weight"], w[f"{lp}.self_attn_layer_norm.bias"])
            sa_out = self._attn(
                h_n,
                h_n,
                f"{lp}.self_attn",
                self.dec_heads,
                self.dec_head_dim,
                is_causal=True,
                kv_cache=kv_cache,
                cache_idx=i,
                past_len=past_len,
            )
            h = res + self._seam_apply("post_attn", sa_out, layer_idx=i)

            res = h
            h_n = layer_norm(h, w[f"{lp}.encoder_attn_layer_norm.weight"], w[f"{lp}.encoder_attn_layer_norm.bias"])
            ca_out = self._attn(
                h_n,
                encoder_hidden_states,
                f"{lp}.encoder_attn",
                self.dec_heads,
                self.dec_head_dim,
                is_causal=False,
            )
            h = res + ca_out

            res = h
            h_n = layer_norm(h, w[f"{lp}.final_layer_norm.weight"], w[f"{lp}.final_layer_norm.bias"])
            f_out = mlp_block(
                h_n,
                act=self.act,
                up_weight=w[f"{lp}.fc1.weight"],
                up_bias=w[f"{lp}.fc1.bias"],
                down_weight=w[f"{lp}.fc2.weight"],
                down_bias=w[f"{lp}.fc2.bias"],
            )
            h = res + self._seam_apply("mlp_or_moe_residual", f_out, layer_idx=i)

        h = layer_norm(h, w["model.decoder.layer_norm.weight"], w["model.decoder.layer_norm.bias"])
        h = self._seam_apply("pre_lm_head", h, layer_idx=None)
        proj_w = w["proj_out.weight"] if "proj_out.weight" in w else w["model.decoder.embed_tokens.weight"]
        logits = self.backend.linear(h, proj_w)

        return ModelOutput(
            last_hidden_state=h,
            logits=logits,
            past_key_values=kv_cache if use_cache else None,
            encoder_last_hidden_state=encoder_hidden_states,
        )

    def __call__(self, *args: Any, **kwargs: Any) -> ModelOutput:
        return self.forward(*args, **kwargs)
