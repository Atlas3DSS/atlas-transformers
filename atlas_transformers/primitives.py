"""T1 Canonical Math Primitives for atlas-transformers.

ONE implementation of each core transformer math operator, shared across all
model families in ``specs/registry.json``:
- ``rms_norm`` (standard & +1 Gemma2 formulation)
- ``layer_norm``
- ``rotate_half`` / ``compute_rope_inv_freq`` / ``rotary_emb`` (standard, NTK, YaRN, interleaved, partial)
- ``repeat_kv``
- ``sdpa_attention`` (causal, bidirectional, GQA, sliding-window, logit softcapping)
- ``mlp_block`` (SwiGLU, GeGLU, fused gate-up, GELU, NewGELU, QuickGELU, Conv1D)
- ``moe_topk_router`` (softmax top-k & DeepSeek-V3 sigmoid grouped router)
- ``KVCache`` (incremental prefill + decode cache)
- ``safe_safetensors_loader`` (zero-pickle SafeTensors loader)
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any

import torch
import torch.nn.functional as F


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    plus_one: bool = False,
) -> torch.Tensor:
    """Canonical RMSNorm (Zhang & Sennrich, 2019), including Gemma2 (1 + w) variant."""
    in_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    normed = x_fp32 * torch.rsqrt(variance + eps)
    if plus_one:
        return (normed * (1.0 + weight.to(torch.float32))).to(in_dtype)
    return weight * normed.to(in_dtype)


def layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Canonical LayerNorm."""
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)


def activation_fn(x: torch.Tensor, name: str) -> torch.Tensor:
    """Canonical activation dispatch."""
    act = name.lower()
    if act in ("silu", "swish"):
        return F.silu(x)
    if act == "gelu":
        return F.gelu(x)
    if act in ("gelu_pytorch_tanh", "gelu_fast", "gelu_tanh"):
        return F.gelu(x, approximate="tanh")
    if act == "gelu_new":
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))
    if act == "quick_gelu":
        return x * torch.sigmoid(1.702 * x)
    if act == "relu":
        return F.relu(x)
    if act == "tanh":
        return torch.tanh(x)
    raise ValueError(f"Unsupported activation {name!r}")


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the second half of the last dimension with negation (Su et al., 2021)."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _yarn_find_correction_dim(
    num_rotations: float,
    dim: int,
    base: float,
    max_position_embeddings: int,
) -> float:
    return (dim * math.log(max_position_embeddings / (num_rotations * 2.0 * math.pi))) / (2.0 * math.log(base))


def compute_rope_inv_freq(
    dim: int,
    theta: float = 10000.0,
    *,
    rope_scaling: dict[str, Any] | None = None,
    max_position_embeddings: int = 2048,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, float]:
    """Compute RoPE inverse frequencies and attention scaling factor (standard / NTK / YaRN)."""
    ar = torch.arange(0, dim, 2, dtype=torch.int64, device=device).to(torch.float32)
    base = float(theta)
    attention_factor = 1.0

    if not rope_scaling:
        inv_freq = 1.0 / (base ** (ar / dim))
        return inv_freq, attention_factor

    rope_type = (rope_scaling.get("rope_type") or rope_scaling.get("type") or "default").lower()
    factor = float(rope_scaling.get("factor", 1.0))

    if rope_type in ("default", "linear"):
        inv_freq = 1.0 / (base ** (ar / dim))
        if rope_type == "linear" and factor > 0:
            inv_freq = inv_freq / factor
        return inv_freq, attention_factor

    if rope_type in ("dynamic", "ntk"):
        scaled_base = base * (factor ** (dim / max(dim - 2, 1)))
        inv_freq = 1.0 / (scaled_base ** (ar / dim))
        return inv_freq, attention_factor

    if rope_type == "yarn":
        orig_max = int(rope_scaling.get("original_max_position_embeddings", max_position_embeddings))
        beta_fast = float(rope_scaling.get("beta_fast", 32.0))
        beta_slow = float(rope_scaling.get("beta_slow", 1.0))
        mscale = float(rope_scaling.get("mscale", 1.0))
        mscale_all_dim = float(rope_scaling.get("mscale_all_dim", 0.0))

        def _get_mscale(scale: float, m: float) -> float:
            if scale <= 1.0:
                return 1.0
            return 0.1 * m * math.log(scale) + 1.0

        if mscale and mscale_all_dim:
            attention_factor = _get_mscale(factor, mscale) / _get_mscale(factor, mscale_all_dim)
        else:
            attention_factor = _get_mscale(factor, mscale)

        pos_freqs = base ** (ar / dim)
        inv_freq_extrapolation = 1.0 / pos_freqs
        inv_freq_interpolation = 1.0 / (factor * pos_freqs)

        low = max(math.floor(_yarn_find_correction_dim(beta_fast, dim, base, orig_max)), 0)
        high = min(math.ceil(_yarn_find_correction_dim(beta_slow, dim, base, orig_max)), dim - 1)
        if low == high:
            high += 0.001
        linear_func = (torch.arange(dim // 2, dtype=torch.float32, device=device) - low) / (high - low)
        ramp_func = torch.clamp(linear_func, 0.0, 1.0)
        extrap_factor = 1.0 - ramp_func
        inv_freq = inv_freq_interpolation * (1.0 - extrap_factor) + inv_freq_extrapolation * extrap_factor
        return inv_freq, attention_factor

    inv_freq = 1.0 / (base ** (ar / dim))
    return inv_freq, attention_factor


def build_rope_cos_sin(
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    dtype: torch.dtype,
    attention_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(cos, sin)`` tensors of shape ``(B, S, rot_dim)`` in ``dtype``."""
    inv_freq_expanded = inv_freq[None, :, None].to(device=position_ids.device, dtype=torch.float32)
    pos_expanded = position_ids[:, None, :].to(torch.float32)
    freqs = (inv_freq_expanded @ pos_expanded).transpose(1, 2)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos() * attention_factor
    sin = emb.sin() * attention_factor
    return cos.to(dtype=dtype), sin.to(dtype=dtype)


def rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    interleaved: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to ``q`` and ``k`` (supports partial rotary_dim and interleaved layout).

    ``q`` and ``k`` have shape ``(B, H, S, D)``; ``cos`` and ``sin`` have shape ``(B, S, R)``
    where ``R <= D``.
    """
    rot_dim = cos.shape[-1]
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)

    q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
    k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]

    if interleaved:
        b, hq, s, d = q_rot.shape
        q_rot = q_rot.view(b, hq, s, d // 2, 2).transpose(4, 3).reshape(b, hq, s, d)
        bk, hk, sk, dk = k_rot.shape
        k_rot = k_rot.view(bk, hk, sk, dk // 2, 2).transpose(4, 3).reshape(bk, hk, sk, dk)

    q_emb = (q_rot * cos_u) + (rotate_half(q_rot) * sin_u)
    k_emb = (k_rot * cos_u) + (rotate_half(k_rot) * sin_u)

    if rot_dim < q.shape[-1]:
        q_emb = torch.cat((q_emb, q_pass), dim=-1)
        k_emb = torch.cat((k_emb, k_pass), dim=-1)
    return q_emb, k_emb


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads for Grouped-Query Attention (Ainslie et al., 2023)."""
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(batch, num_kv_heads, n_rep, slen, head_dim)
        .reshape(batch, num_kv_heads * n_rep, slen, head_dim)
    )


def build_causal_mask(
    q_len: int,
    kv_len: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    past_len: int = 0,
    sliding_window: int | None = None,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Construct additive 4D attention mask ``(B or 1, 1, q_len, kv_len)``."""
    need_causal = q_len > 1 or sliding_window is not None
    mask: torch.Tensor | None = None
    if need_causal:
        q_pos = torch.arange(past_len, past_len + q_len, device=device)[:, None]
        k_pos = torch.arange(kv_len, device=device)[None, :]
        allowed = k_pos <= q_pos
        if sliding_window is not None:
            allowed = allowed & ((q_pos - k_pos) < sliding_window)
        min_val = torch.finfo(dtype).min
        mask = torch.zeros((1, 1, q_len, kv_len), dtype=dtype, device=device)
        mask = mask.masked_fill(~allowed[None, None, :, :], min_val)

    if attention_mask is not None:
        if attention_mask.ndim == 2:
            # (B, kv_len): 1 = keep, 0 = mask out
            pad_mask = (1.0 - attention_mask[:, None, None, :].to(dtype)) * torch.finfo(dtype).min
        elif attention_mask.ndim == 4:
            pad_mask = attention_mask.to(dtype=dtype, device=device)
        else:
            raise ValueError(f"Unsupported attention_mask ndim={attention_mask.ndim}")
        mask = pad_mask if mask is None else (mask + pad_mask)

    return mask


def sdpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    scale: float | None = None,
    sliding_window: int | None = None,
    softcap: float | None = None,
    past_len: int = 0,
) -> torch.Tensor:
    """Canonical scaled dot-product attention supporting GQA, causal, sliding-window, and softcap.

    Expects ``q`` of shape ``(B, H_q, S_q, D_qk)``, ``k`` of ``(B, H_kv, S_kv, D_qk)``,
    and ``v`` of ``(B, H_kv, S_kv, D_v)``. Returns ``(B, H_q, S_q, D_v)``.
    """
    n_q = q.shape[1]
    n_kv = k.shape[1]
    if n_q != n_kv:
        if n_q % n_kv != 0:
            raise ValueError(f"Incompatible GQA head counts: H_q={n_q}, H_kv={n_kv}")
        n_rep = n_q // n_kv
        k = repeat_kv(k, n_rep)
        v = repeat_kv(v, n_rep)

    q_len = q.shape[2]
    kv_len = k.shape[2]
    scaling = (q.shape[-1] ** -0.5) if scale is None else float(scale)

    full_mask = attn_mask
    if is_causal:
        causal_m = build_causal_mask(
            q_len,
            kv_len,
            dtype=q.dtype,
            device=q.device,
            past_len=past_len,
            sliding_window=sliding_window,
            attention_mask=attn_mask,
        )
        full_mask = causal_m
    elif attn_mask is not None and attn_mask.ndim == 2:
        full_mask = (1.0 - attn_mask[:, None, None, :].to(q.dtype)) * torch.finfo(q.dtype).min

    if softcap is not None:
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scaling
        attn_weights = torch.tanh(attn_weights / softcap) * softcap
        if full_mask is not None:
            attn_weights = attn_weights + full_mask
        attn_probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        return torch.matmul(attn_probs, v)

    use_builtin_causal = is_causal and full_mask is None and sliding_window is None and q_len == kv_len and q_len > 1
    return F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=None if use_builtin_causal else full_mask,
        dropout_p=0.0,
        is_causal=use_builtin_causal,
        scale=scaling,
    )


def linear_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    transposed: bool = False,
) -> torch.Tensor:
    """Canonical linear projection supporting standard ``(out, in)`` and GPT-2 Conv1D ``(in, out)``."""
    if transposed:
        out = torch.matmul(x, weight)
        if bias is not None:
            out = out + bias
        return out
    return F.linear(x, weight, bias)


def mlp_block(
    x: torch.Tensor,
    *,
    act: str,
    down_weight: torch.Tensor,
    down_bias: torch.Tensor | None = None,
    gate_weight: torch.Tensor | None = None,
    gate_bias: torch.Tensor | None = None,
    up_weight: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    gate_up_weight: torch.Tensor | None = None,
    gate_up_bias: torch.Tensor | None = None,
    transposed: bool = False,
) -> torch.Tensor:
    """Canonical MLP block covering SwiGLU/GeGLU separate, fused gate_up, and standard 2-layer FFN."""
    if gate_up_weight is not None:
        gu = linear_op(x, gate_up_weight, gate_up_bias, transposed=transposed)
        gate, up = gu.chunk(2, dim=-1)
        hidden = activation_fn(gate, act) * up
    elif gate_weight is not None and up_weight is not None:
        gate = linear_op(x, gate_weight, gate_bias, transposed=transposed)
        up = linear_op(x, up_weight, up_bias, transposed=transposed)
        hidden = activation_fn(gate, act) * up
    elif up_weight is not None:
        hidden = activation_fn(linear_op(x, up_weight, up_bias, transposed=transposed), act)
    else:
        raise ValueError("mlp_block requires gate_up_weight or up_weight")
    return linear_op(hidden, down_weight, down_bias, transposed=transposed)


def moe_topk_router(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    *,
    top_k: int,
    style: str = "softmax_topk",
    norm_topk_prob: bool = True,
    e_score_correction_bias: torch.Tensor | None = None,
    n_group: int = 1,
    topk_group: int = 1,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonical sparse MoE router returning ``(topk_indices, topk_weights)`` of shape ``(N, top_k)``."""
    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    if style == "softmax_topk":
        logits = F.linear(flat, router_weight)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        topk_weights, topk_indices = torch.topk(probs, k=top_k, dim=-1)
        if norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        return topk_indices, topk_weights.to(hidden_states.dtype)

    if style == "deepseek_v3_sigmoid":
        logits = F.linear(flat.to(torch.float32), router_weight.to(torch.float32))
        scores = torch.sigmoid(logits)
        n_experts = scores.shape[-1]
        if e_score_correction_bias is not None:
            scores_for_choice = scores + e_score_correction_bias.to(torch.float32).unsqueeze(0)
        else:
            scores_for_choice = scores
        group_size = n_experts // n_group
        group_scores = scores_for_choice.view(-1, n_group, group_size).topk(min(2, group_size), dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1.0)
        score_mask = group_mask.unsqueeze(-1).expand(-1, n_group, group_size).reshape(-1, n_experts)
        masked_scores = scores_for_choice.masked_fill(~score_mask.bool(), 0.0)
        topk_indices = torch.topk(masked_scores, k=top_k, dim=-1, sorted=False)[1]
        topk_weights = scores.gather(1, topk_indices)
        if norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = topk_weights * routed_scaling_factor
        return topk_indices, topk_weights.to(hidden_states.dtype)

    raise ValueError(f"Unsupported MoE router style {style!r}")


class KVCache:
    """Minimal per-layer KV cache supporting prefill and incremental decode."""

    def __init__(self) -> None:
        self._keys: dict[int, torch.Tensor] = {}
        self._values: dict[int, torch.Tensor] = {}

    def seq_len(self, layer_idx: int = 0) -> int:
        k = self._keys.get(layer_idx)
        return 0 if k is None else int(k.shape[2])

    def update(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prev_k = self._keys.get(layer_idx)
        if prev_k is None:
            self._keys[layer_idx] = key
            self._values[layer_idx] = value
        else:
            self._keys[layer_idx] = torch.cat((prev_k, key), dim=2)
            self._values[layer_idx] = torch.cat((self._values[layer_idx], value), dim=2)
        return self._keys[layer_idx], self._values[layer_idx]

    def crop(self, seq_len: int) -> None:
        """Roll back cached keys and values to ``seq_len`` tokens along the sequence axis."""
        if seq_len < 0:
            raise ValueError(f"seq_len must be non-negative, got {seq_len}")
        if seq_len == 0:
            self.clear()
            return
        for layer_idx in list(self._keys.keys()):
            self._keys[layer_idx] = self._keys[layer_idx][:, :, :seq_len, :]
            self._values[layer_idx] = self._values[layer_idx][:, :, :seq_len, :]

    def clear(self) -> None:
        self._keys.clear()
        self._values.clear()


def safe_safetensors_loader(
    source: str | pathlib.Path,
    *,
    device: str = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Load tensors strictly from SafeTensors files via ``safetensors.safe_open``.

    Never invokes ``pickle`` or ``torch.load``. Rejects non-``.safetensors`` weight files.
    """
    from safetensors import safe_open

    path = pathlib.Path(source)
    files: list[pathlib.Path] = []

    if path.is_file():
        if path.suffix != ".safetensors":
            raise ValueError(f"Refusing non-safetensors file {path.name!r} (zero-pickle policy).")
        files = [path]
    elif path.is_dir():
        index_file = path / "model.safetensors.index.json"
        if index_file.is_file():
            index_data = json.loads(index_file.read_text(encoding="utf-8"))
            shard_names = sorted(set(index_data.get("weight_map", {}).values()))
            files = [path / name for name in shard_names]
        else:
            files = sorted(path.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No .safetensors files found in {path}")
    else:
        raise FileNotFoundError(f"Checkpoint path does not exist: {path}")

    tensors: dict[str, torch.Tensor] = {}
    for shard in files:
        if shard.suffix != ".safetensors":
            raise ValueError(f"Refusing non-safetensors shard {shard.name!r} (zero-pickle policy).")
        with safe_open(str(shard), framework="pt", device=device) as handle:
            for key in handle.keys():
                t = handle.get_tensor(key)
                if dtype is not None and t.is_floating_point():
                    t = t.to(dtype=dtype)
                tensors[key] = t
    return tensors
