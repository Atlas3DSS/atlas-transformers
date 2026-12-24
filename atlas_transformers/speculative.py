"""4-State Dynamical Speculative Decode Stick for atlas-transformers.

Combines:
- ``T0`` bounded prefix-hash ``NogoodTable`` (deterministic FIFO eviction),
- ``T1`` zero-FLOP exact prompt/context ``SuffixNGramDrafter``,
- ``FourStateStickController`` mapping local observables onto the 4 Belnap-style
  speculative states (``NO_GOOD``, ``LIKELY_NO_GOOD``, ``MAYBE_GOOD``,
  ``PROBABLY_GOOD``), and
- Lossless greedy (exact KV-cache rollback) and exact stochastic rejection
  sampling (Leviathan et al., 2023; Chen et al., 2023) using the actual
  normalized proposal ``q'`` after ``NO_GOOD`` masking.

Toggle-OFF (normal ``AtomicCausalLM`` or ``policy="plain"``) adds zero overhead.
"""

from __future__ import annotations

import collections
import dataclasses
import enum
import hashlib
import math
import struct
import time
from typing import AbstractSet, Any, Sequence

import torch
import torch.nn.functional as F

from .primitives import KVCache


class StickState(str, enum.Enum):
    """4-state speculative decode classification."""

    NO_GOOD = "01_NO_GOOD"
    LIKELY_NO_GOOD = "00-_LIKELY_NO_GOOD"
    MAYBE_GOOD = "00+_MAYBE_GOOD"
    PROBABLY_GOOD = "10_PROBABLY_GOOD"


class StickAction(str, enum.Enum):
    """Controller action emitted alongside each ``StickState``."""

    HALT_AND_FLUSH = "halt_and_flush"
    MASK_AND_RESAMPLE = "mask_and_resample"
    SHORT_HORIZON = "short_horizon"
    MEDIUM_HORIZON = "medium_horizon"
    STRETCH_HORIZON = "stretch_horizon"


@dataclasses.dataclass(frozen=True)
class StickConfig:
    """Thresholds and horizon caps for ``FourStateStickController``."""

    tau_nogood: float = 0.05
    tau_low: float = 0.35
    tau_high: float = 0.75
    h_high: float = 2.0
    k_likely_nogood: int = 1
    k_maybe_good: int = 4
    k_probably_good: int = 16
    t1_min_order: int = 2
    t1_max_order: int = 6
    t1_confident_order: int = 3
    nogood_prefix_window: int = 4
    nogood_max_entries: int = 4096

    def __post_init__(self) -> None:
        if not (0.0 <= self.tau_nogood <= self.tau_low <= self.tau_high <= 1.0):
            raise ValueError("Require 0 <= tau_nogood <= tau_low <= tau_high <= 1")
        if self.t1_min_order < 1 or self.t1_max_order < self.t1_min_order:
            raise ValueError("Require 1 <= t1_min_order <= t1_max_order")
        if self.k_likely_nogood < 0 or self.k_maybe_good < 0 or self.k_probably_good < 0:
            raise ValueError("Horizon caps must be non-negative")
        if self.nogood_prefix_window < 1 or self.nogood_max_entries < 1:
            raise ValueError("Nogood window and max_entries must be >= 1")


@dataclasses.dataclass(frozen=True)
class StickDecision:
    """Output emitted by ``FourStateStickController.decide``."""

    state: StickState
    action: StickAction
    horizon_cap: int


@dataclasses.dataclass(frozen=True)
class SuffixMatch:
    """Single continuation proposed by ``SuffixNGramDrafter``."""

    token_id: int
    match_len: int
    source_pos: int
    confidence: float
    ambiguous: bool


@dataclasses.dataclass
class SpeculativeResult:
    """Structured output and telemetry from ``speculative_generate``."""

    token_ids: list[int]
    full_sequence: list[int]
    policy: str
    target_forward_passes: int
    decode_target_passes: int
    draft_forward_passes: int
    t1_draft_tokens: int
    neural_draft_tokens: int
    total_draft_tokens: int
    accepted_draft_tokens: int
    total_generated_tokens: int
    decode_verify_tokens_processed: int
    decode_accepted_tokens: int
    wasted_verify_tokens: int
    verify_efficiency: float
    accepted_per_target_step: float
    decode_accepted_per_target_step: float
    state_histogram: dict[str, int]
    nogood_hits: int
    nogood_recorded: int
    wall_time_s: float


class NogoodTable:
    """T0 bounded prefix-hash -> rejected token-ID table with deterministic FIFO eviction."""

    def __init__(self, *, prefix_window: int = 4, max_entries: int = 4096) -> None:
        if prefix_window < 1:
            raise ValueError("prefix_window must be >= 1")
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.prefix_window = int(prefix_window)
        self.max_entries = int(max_entries)
        self._table: collections.OrderedDict[bytes, set[int]] = collections.OrderedDict()
        self.recorded_count: int = 0
        self.evicted_count: int = 0

    def prefix_key(self, context: Sequence[int]) -> bytes:
        tail = context[-self.prefix_window :] if self.prefix_window > 0 else ()
        packed = struct.pack(f"<I{len(tail)}q", len(tail), *(int(t) for t in tail))
        return hashlib.blake2b(packed, digest_size=16).digest()

    def record(self, context: Sequence[int], token_id: int) -> None:
        key = self.prefix_key(context)
        bucket = self._table.get(key)
        if bucket is None:
            while len(self._table) >= self.max_entries:
                self._table.popitem(last=False)
                self.evicted_count += 1
            bucket = set()
            self._table[key] = bucket
        tok = int(token_id)
        if tok not in bucket:
            bucket.add(tok)
            self.recorded_count += 1

    def rejected_tokens(self, context: Sequence[int]) -> frozenset[int]:
        bucket = self._table.get(self.prefix_key(context))
        return frozenset(bucket) if bucket else frozenset()

    def is_nogood(self, context: Sequence[int], token_id: int) -> bool:
        bucket = self._table.get(self.prefix_key(context))
        return bucket is not None and int(token_id) in bucket

    def clear(self) -> None:
        self._table.clear()
        self.recorded_count = 0
        self.evicted_count = 0

    def __len__(self) -> int:
        return len(self._table)


class SuffixNGramDrafter:
    """T1 zero-FLOP exact prompt + generated-context n-gram / longest-suffix matcher."""

    def __init__(
        self,
        *,
        min_order: int = 2,
        max_order: int = 6,
        max_positions_per_ngram: int = 8,
    ) -> None:
        if min_order < 1 or max_order < min_order:
            raise ValueError("Require 1 <= min_order <= max_order")
        self.min_order = int(min_order)
        self.max_order = int(max_order)
        self.max_positions_per_ngram = int(max_positions_per_ngram)
        self._tokens: list[int] = []
        self._index: dict[tuple[int, ...], list[int]] = {}

    def reset(self) -> None:
        self._tokens.clear()
        self._index.clear()

    def _index_position(self, pos: int) -> None:
        max_n = min(self.max_order, pos)
        for n in range(self.min_order, max_n + 1):
            key = tuple(self._tokens[pos - n : pos])
            bucket = self._index.get(key)
            if bucket is None:
                self._index[key] = [pos]
            else:
                bucket.append(pos)
                if len(bucket) > self.max_positions_per_ngram:
                    del bucket[0]

    def update(self, tokens: Sequence[int]) -> None:
        """Incrementally synchronize index with the committed token sequence."""
        n_new = len(tokens)
        n_old = len(self._tokens)
        if n_new < n_old or (n_old > 0 and self._tokens[n_old - 1] != int(tokens[n_old - 1])):
            self.reset()
            n_old = 0
        for idx in range(n_old, n_new):
            self._tokens.append(int(tokens[idx]))
            if idx >= self.min_order:
                self._index_position(idx)

    def match_next(self, context: Sequence[int]) -> SuffixMatch | None:
        """Find longest exact suffix match in indexed history and return its continuation."""
        ctx_len = len(context)
        if ctx_len < self.min_order or not self._tokens:
            return None
        max_n = min(self.max_order, ctx_len)
        for order in range(max_n, self.min_order - 1, -1):
            key = tuple(int(t) for t in context[-order:])
            positions = self._index.get(key)
            if not positions:
                continue
            source_pos = positions[-1]
            token_id = self._tokens[source_pos]
            continuations = [self._tokens[p] for p in positions]
            agree = sum(1 for t in continuations if t == token_id)
            confidence = float(agree) / float(len(continuations))
            ambiguous = len(set(continuations)) > 1
            return SuffixMatch(
                token_id=token_id,
                match_len=order,
                source_pos=source_pos,
                confidence=confidence,
                ambiguous=ambiguous,
            )
        return None

    def continuation_token(self, pos: int) -> int | None:
        """Return the historical token at ``pos`` if within indexed bounds."""
        if 0 <= pos < len(self._tokens):
            return self._tokens[pos]
        return None


class FourStateStickController:
    """Maps local draft observables to ``(StickState, StickAction, horizon_cap)``."""

    def __init__(self, config: StickConfig | None = None) -> None:
        self.config = config or StickConfig()

    def decide(
        self,
        *,
        nogood_hit: bool = False,
        suffix_match_len: int = 0,
        draft_prob: float | None = None,
        draft_entropy: float | None = None,
        has_neural_proposal: bool = False,
        suffix_ambiguous: bool = False,
    ) -> StickDecision:
        cfg = self.config

        if nogood_hit:
            if has_neural_proposal:
                return StickDecision(StickState.NO_GOOD, StickAction.MASK_AND_RESAMPLE, 0)
            return StickDecision(StickState.NO_GOOD, StickAction.HALT_AND_FLUSH, 0)

        if draft_prob is not None and draft_prob < cfg.tau_nogood:
            return StickDecision(StickState.NO_GOOD, StickAction.HALT_AND_FLUSH, 0)

        if suffix_match_len >= cfg.t1_confident_order and not suffix_ambiguous:
            return StickDecision(StickState.PROBABLY_GOOD, StickAction.STRETCH_HORIZON, cfg.k_probably_good)

        if (
            draft_prob is not None
            and draft_prob >= cfg.tau_high
            and (draft_entropy is None or draft_entropy <= cfg.h_high)
        ):
            return StickDecision(StickState.PROBABLY_GOOD, StickAction.STRETCH_HORIZON, cfg.k_probably_good)

        if draft_entropy is not None and draft_entropy > cfg.h_high:
            return StickDecision(StickState.LIKELY_NO_GOOD, StickAction.SHORT_HORIZON, cfg.k_likely_nogood)

        if draft_prob is not None and draft_prob < cfg.tau_low:
            return StickDecision(StickState.LIKELY_NO_GOOD, StickAction.SHORT_HORIZON, cfg.k_likely_nogood)

        if not has_neural_proposal:
            if suffix_match_len < cfg.t1_min_order:
                return StickDecision(StickState.LIKELY_NO_GOOD, StickAction.SHORT_HORIZON, 0)
            if suffix_ambiguous:
                return StickDecision(StickState.LIKELY_NO_GOOD, StickAction.SHORT_HORIZON, cfg.k_likely_nogood)
            return StickDecision(StickState.MAYBE_GOOD, StickAction.MEDIUM_HORIZON, cfg.k_maybe_good)

        return StickDecision(StickState.MAYBE_GOOD, StickAction.MEDIUM_HORIZON, cfg.k_maybe_good)


def mask_and_renormalize_proposal(
    probs: torch.Tensor,
    nogood_tokens: AbstractSet[int],
) -> tuple[torch.Tensor, bool]:
    """Zero out ``nogood_tokens`` in 1D proposal ``probs`` and renormalize to ``q'``."""
    q = probs.to(torch.float64).clone()
    if nogood_tokens:
        vocab = q.shape[-1]
        for tok in nogood_tokens:
            if 0 <= tok < vocab:
                q[tok] = 0.0
    total = float(q.sum().item())
    if total <= 0.0 or not math.isfinite(total):
        return q, False
    return q / total, True


def leviathan_accept_probability(
    target_probs: torch.Tensor,
    proposal_probs: torch.Tensor,
    token_id: int,
) -> float:
    """Exact acceptance probability ``min(1, p(x) / q'(x))`` (Leviathan et al., 2023)."""
    p_x = float(target_probs[token_id].item())
    q_x = float(proposal_probs[token_id].item())
    if q_x <= 0.0:
        return 0.0
    return min(1.0, p_x / q_x)


def leviathan_residual_distribution(
    target_probs: torch.Tensor,
    proposal_probs: torch.Tensor,
) -> torch.Tensor:
    """Exact normalized residual ``norm(max(0, p - q'))`` (Leviathan et al., 2023)."""
    p = target_probs.to(torch.float64)
    q = proposal_probs.to(torch.float64)
    diff = torch.clamp(p - q, min=0.0)
    total = float(diff.sum().item())
    if total <= 0.0 or not math.isfinite(total):
        return p / p.sum().clamp_min(1e-30)
    return diff / total


def _logits_to_probs(logits_1d: torch.Tensor, temperature: float) -> torch.Tensor:
    scaled = logits_1d.to(torch.float64)
    if temperature > 0.0:
        scaled = scaled / float(temperature)
    return F.softmax(scaled, dim=-1)


def _sample_from_probs(probs: torch.Tensor, generator: torch.Generator | None) -> int:
    p = probs.to(torch.float64)
    p = torch.clamp(p, min=0.0)
    p = p / p.sum().clamp_min(1e-30)
    return int(torch.multinomial(p, num_samples=1, generator=generator).item())


def _sample_uniform(generator: torch.Generator | None) -> float:
    return float(torch.rand((), generator=generator, dtype=torch.float64).item())


def _distribution_entropy(probs: torch.Tensor) -> float:
    p = probs.to(torch.float64)
    nz = p[p > 0.0]
    if nz.numel() == 0:
        return 0.0
    return float(-(nz * torch.log(nz)).sum().item())


def _one_hot_proposal(vocab_size: int, token_id: int, device: torch.device) -> torch.Tensor:
    q = torch.zeros(vocab_size, dtype=torch.float64, device=device)
    q[token_id] = 1.0
    return q


def _sample_or_argmax_logits(
    logits_1d: torch.Tensor,
    temperature: float,
    generator: torch.Generator | None,
) -> int:
    if temperature <= 0.0:
        return int(logits_1d.argmax(dim=-1).item())
    probs = _logits_to_probs(logits_1d, temperature)
    return _sample_from_probs(probs, generator)


def _sync_draft_logits(
    draft_model: Any,
    draft_cache: KVCache,
    seq: list[int],
    device: torch.device,
) -> torch.Tensor:
    cached = draft_cache.seq_len(0)
    chunk = torch.tensor([seq[cached:]], dtype=torch.long, device=device)
    out = draft_model(chunk, past_key_values=draft_cache, use_cache=True)
    return out.logits[0, -1, :]


def _init_state_histogram() -> dict[str, int]:
    return {s.value: 0 for s in StickState}


def _draft_static_burst(
    *,
    seq: list[int],
    horizon: int,
    temperature: float,
    draft_model: Any | None,
    draft_cache: KVCache | None,
    drafter_t1: SuffixNGramDrafter | None,
    device: torch.device,
    generator: torch.Generator | None,
) -> tuple[list[int], list[torch.Tensor | None], int, int, int]:
    """Draft up to ``horizon`` tokens under static-K policy (neural or T1-only)."""
    draft_tokens: list[int] = []
    draft_proposals: list[torch.Tensor | None] = []
    draft_fwd_calls = 0
    t1_count = 0
    neural_count = 0

    if horizon <= 0:
        return draft_tokens, draft_proposals, 0, 0, 0

    if draft_model is not None and draft_cache is not None:
        cur_seq = list(seq)
        for _ in range(horizon):
            d_logits = _sync_draft_logits(draft_model, draft_cache, cur_seq, device)
            draft_fwd_calls += 1
            if temperature <= 0.0:
                tok = int(d_logits.argmax(dim=-1).item())
                draft_proposals.append(None)
            else:
                q = _logits_to_probs(d_logits, temperature)
                tok = _sample_from_probs(q, generator)
                draft_proposals.append(q)
            draft_tokens.append(tok)
            cur_seq.append(tok)
            neural_count += 1
        return draft_tokens, draft_proposals, draft_fwd_calls, t1_count, neural_count

    if drafter_t1 is not None:
        match = drafter_t1.match_next(seq)
        if match is not None:
            pos = match.source_pos
            for _ in range(horizon):
                tok = drafter_t1.continuation_token(pos)
                if tok is None:
                    break
                draft_tokens.append(tok)
                draft_proposals.append(None)
                pos += 1
                t1_count += 1
    return draft_tokens, draft_proposals, draft_fwd_calls, t1_count, neural_count


def _draft_4state_burst(
    *,
    seq: list[int],
    max_budget: int,
    temperature: float,
    draft_model: Any | None,
    draft_cache: KVCache | None,
    drafter_t1: SuffixNGramDrafter,
    nogood_table: NogoodTable,
    controller: FourStateStickController,
    state_histogram: dict[str, int],
    device: torch.device,
    generator: torch.Generator | None,
) -> tuple[list[int], list[torch.Tensor | None], int, int, int, int]:
    """Draft a dynamic burst governed by ``FourStateStickController`` + T0/T1."""
    draft_tokens: list[int] = []
    draft_proposals: list[torch.Tensor | None] = []
    draft_fwd_calls = 0
    t1_count = 0
    neural_count = 0
    nogood_hits = 0

    if max_budget <= 0:
        return draft_tokens, draft_proposals, 0, 0, 0, 0

    cur_seq = list(seq)
    t1_match = drafter_t1.match_next(cur_seq)
    anchor_len = t1_match.match_len if t1_match is not None else 0
    anchor_ambig = t1_match.ambiguous if t1_match is not None else False
    t1_pos: int | None = t1_match.source_pos if t1_match is not None else None
    t1_streak_active = t1_match is not None and (
        draft_model is None or (anchor_len >= controller.config.t1_confident_order and not anchor_ambig)
    )

    if t1_streak_active and t1_pos is not None:
        decision = controller.decide(
            nogood_hit=False,
            suffix_match_len=anchor_len,
            has_neural_proposal=(draft_model is not None),
            suffix_ambiguous=anchor_ambig,
        )
        cap = min(max_budget, decision.horizon_cap)
        if cap == 0:
            state_histogram[decision.state.value] += 1
        for _ in range(cap):
            cand = drafter_t1.continuation_token(t1_pos)
            if cand is None:
                break
            if nogood_table.is_nogood(cur_seq, cand):
                nogood_hits += 1
                ng_dec = controller.decide(
                    nogood_hit=True,
                    suffix_match_len=anchor_len,
                    has_neural_proposal=(draft_model is not None),
                    suffix_ambiguous=anchor_ambig,
                )
                state_histogram[ng_dec.state.value] += 1
                break
            state_histogram[decision.state.value] += 1
            draft_tokens.append(cand)
            draft_proposals.append(None)
            cur_seq.append(cand)
            t1_pos += 1
            t1_count += 1
        if draft_tokens or draft_model is None:
            return draft_tokens, draft_proposals, draft_fwd_calls, t1_count, neural_count, nogood_hits

    if draft_model is None or draft_cache is None:
        if t1_match is None:
            dec = controller.decide(
                nogood_hit=False,
                suffix_match_len=0,
                has_neural_proposal=False,
            )
            state_histogram[dec.state.value] += 1
        return draft_tokens, draft_proposals, draft_fwd_calls, t1_count, neural_count, nogood_hits

    effective_cap = min(max_budget, controller.config.k_probably_good)
    step = 0
    while step < effective_cap:
        d_logits = _sync_draft_logits(draft_model, draft_cache, cur_seq, device)
        draft_fwd_calls += 1
        prob_temp = temperature if temperature > 0.0 else 1.0
        q_raw = _logits_to_probs(d_logits, prob_temp)

        rejected = nogood_table.rejected_tokens(cur_seq)
        q_active = q_raw
        if rejected:
            raw_top = int(d_logits.argmax(dim=-1).item())
            hits_support = (raw_top in rejected) or (
                temperature > 0.0 and any(float(q_raw[t].item()) > 0.0 for t in rejected if 0 <= t < q_raw.shape[-1])
            )
            if hits_support:
                nogood_hits += 1
                ng_dec = controller.decide(nogood_hit=True, has_neural_proposal=True)
                state_histogram[ng_dec.state.value] += 1
                q_masked, has_support = mask_and_renormalize_proposal(q_raw, rejected)
                if not has_support:
                    break
                q_active = q_masked

        # Evaluate the 4-state stick BEFORE sampling using distribution-level observables
        # (peak probability and Shannon entropy of q_active). This ensures stop/continue
        # gating is independent of the stochastic draw `tok ~ q_active`, preserving exact
        # Leviathan/Chen target distribution identity with zero post-sample selection bias.
        p_peak = float(q_active.max().item())
        ent = _distribution_entropy(q_active)
        dec = controller.decide(
            nogood_hit=False,
            suffix_match_len=0,
            draft_prob=p_peak,
            draft_entropy=ent,
            has_neural_proposal=True,
        )
        state_histogram[dec.state.value] += 1

        if dec.state == StickState.NO_GOOD:
            break
        if dec.horizon_cap <= step:
            break

        if temperature <= 0.0:
            tok = int(q_active.argmax(dim=-1).item())
        else:
            tok = _sample_from_probs(q_active, generator)

        draft_tokens.append(tok)
        draft_proposals.append(q_active if temperature > 0.0 else None)
        cur_seq.append(tok)
        neural_count += 1
        step += 1
        effective_cap = min(effective_cap, dec.horizon_cap)

    return draft_tokens, draft_proposals, draft_fwd_calls, t1_count, neural_count, nogood_hits


@torch.no_grad()
def speculative_generate(
    target_model: Any,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    policy: str = "4state_stick",
    draft_model: Any | None = None,
    static_k: int = 4,
    temperature: float = 0.0,
    stick_config: StickConfig | None = None,
    eos_token_id: int | None = None,
    seed: int | None = None,
) -> SpeculativeResult:
    """Lossless speculative decoding for ``AtomicCausalLM`` (batch size 1).

    Policies:
    - ``"plain"`` / ``"off"``: Toggle-OFF plain target decoding (zero speculative overhead).
    - ``"static"``: Fixed draft horizon ``static_k`` using ``draft_model`` or T1 ``SuffixNGramDrafter``.
    - ``"4state_stick"``: Dynamical 4-state controller with ``T0`` ``NogoodTable`` and ``T1`` ``SuffixNGramDrafter``.
    """
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"speculative_generate requires input_ids of shape (1, seq_len), got {tuple(input_ids.shape)}")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")
    if policy not in ("plain", "off", "static", "4state_stick"):
        raise ValueError(f"Unsupported policy {policy!r}")

    t_start = time.perf_counter()
    device = input_ids.device
    seq: list[int] = [int(x) for x in input_ids[0].tolist()]
    generated: list[int] = []
    state_histogram = _init_state_histogram()

    generator: torch.Generator | None = None
    if seed is not None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))

    if max_new_tokens == 0:
        return SpeculativeResult(
            token_ids=[],
            full_sequence=seq,
            policy=policy,
            target_forward_passes=0,
            decode_target_passes=0,
            draft_forward_passes=0,
            t1_draft_tokens=0,
            neural_draft_tokens=0,
            total_draft_tokens=0,
            accepted_draft_tokens=0,
            total_generated_tokens=0,
            decode_verify_tokens_processed=0,
            decode_accepted_tokens=0,
            wasted_verify_tokens=0,
            verify_efficiency=1.0,
            accepted_per_target_step=0.0,
            decode_accepted_per_target_step=0.0,
            state_histogram=state_histogram,
            nogood_hits=0,
            nogood_recorded=0,
            wall_time_s=time.perf_counter() - t_start,
        )

    cfg = stick_config or StickConfig()
    target_cache = KVCache()

    # Step 0: Prefill prompt identically across all policies and emit first token.
    prefill_out = target_model(input_ids, past_key_values=target_cache, use_cache=True)
    target_fwd_passes = 1
    decode_target_passes = 0
    first_tok = _sample_or_argmax_logits(prefill_out.logits[0, -1, :], temperature, generator)
    generated.append(first_tok)
    seq.append(first_tok)

    if policy in ("plain", "off"):
        decode_verify_processed = 0
        decode_accepted = 0
        while len(generated) < max_new_tokens:
            if eos_token_id is not None and generated[-1] == eos_token_id:
                break
            step_in = torch.tensor([[seq[-1]]], dtype=torch.long, device=device)
            out = target_model(step_in, past_key_values=target_cache, use_cache=True)
            target_fwd_passes += 1
            decode_target_passes += 1
            decode_verify_processed += 1
            decode_accepted += 1
            nxt = _sample_or_argmax_logits(out.logits[0, -1, :], temperature, generator)
            generated.append(nxt)
            seq.append(nxt)
        wall = time.perf_counter() - t_start
        return SpeculativeResult(
            token_ids=generated,
            full_sequence=seq,
            policy=policy,
            target_forward_passes=target_fwd_passes,
            decode_target_passes=decode_target_passes,
            draft_forward_passes=0,
            t1_draft_tokens=0,
            neural_draft_tokens=0,
            total_draft_tokens=0,
            accepted_draft_tokens=0,
            total_generated_tokens=len(generated),
            decode_verify_tokens_processed=decode_verify_processed,
            decode_accepted_tokens=decode_accepted,
            wasted_verify_tokens=0,
            verify_efficiency=1.0,
            accepted_per_target_step=float(len(generated)) / float(target_fwd_passes),
            decode_accepted_per_target_step=(
                float(decode_accepted) / float(decode_target_passes) if decode_target_passes > 0 else 1.0
            ),
            state_histogram=state_histogram,
            nogood_hits=0,
            nogood_recorded=0,
            wall_time_s=wall,
        )

    draft_cache: KVCache | None = KVCache() if draft_model is not None else None
    drafter_t1 = SuffixNGramDrafter(min_order=cfg.t1_min_order, max_order=cfg.t1_max_order)
    nogood_table = NogoodTable(
        prefix_window=cfg.nogood_prefix_window,
        max_entries=cfg.nogood_max_entries,
    )
    controller = FourStateStickController(cfg)

    draft_fwd_passes = 0
    t1_draft_tokens = 0
    neural_draft_tokens = 0
    total_draft_tokens = 0
    accepted_draft_tokens = 0
    decode_verify_processed = 0
    decode_accepted = 0
    nogood_hits = 0

    while len(generated) < max_new_tokens:
        if eos_token_id is not None and generated[-1] == eos_token_id:
            break

        drafter_t1.update(seq)
        remaining = max_new_tokens - len(generated)
        max_draft_budget = max(0, remaining - 1)
        seq_len_before = len(seq)

        if policy == "static":
            horizon = min(max_draft_budget, max(0, int(static_k)))
            d_tokens, d_props, d_calls, t1_n, neu_n = _draft_static_burst(
                seq=seq,
                horizon=horizon,
                temperature=temperature,
                draft_model=draft_model,
                draft_cache=draft_cache,
                drafter_t1=drafter_t1,
                device=device,
                generator=generator,
            )
            ng_h = 0
        else:
            d_tokens, d_props, d_calls, t1_n, neu_n, ng_h = _draft_4state_burst(
                seq=seq,
                max_budget=max_draft_budget,
                temperature=temperature,
                draft_model=draft_model,
                draft_cache=draft_cache,
                drafter_t1=drafter_t1,
                nogood_table=nogood_table,
                controller=controller,
                state_histogram=state_histogram,
                device=device,
                generator=generator,
            )

        draft_fwd_passes += d_calls
        t1_draft_tokens += t1_n
        neural_draft_tokens += neu_n
        nogood_hits += ng_h

        k = len(d_tokens)
        total_draft_tokens += k
        verify_seq = [seq[-1], *d_tokens]
        verify_in = torch.tensor([verify_seq], dtype=torch.long, device=device)

        verify_out = target_model(verify_in, past_key_values=target_cache, use_cache=True)
        target_fwd_passes += 1
        decode_target_passes += 1
        decode_verify_processed += k + 1
        v_logits = verify_out.logits[0]  # (k + 1, vocab_size)

        accepted_k = 0
        next_token: int | None = None
        for j in range(k):
            draft_tok = d_tokens[j]
            if temperature <= 0.0:
                target_tok = int(v_logits[j].argmax(dim=-1).item())
                if target_tok == draft_tok:
                    accepted_k += 1
                    continue
                nogood_table.record(seq + d_tokens[:j], draft_tok)
                next_token = target_tok
                break
            else:
                p_j = _logits_to_probs(v_logits[j], temperature)
                q_j = d_props[j]
                if q_j is None:
                    q_j = _one_hot_proposal(p_j.shape[-1], draft_tok, p_j.device)
                accept_p = leviathan_accept_probability(p_j, q_j, draft_tok)
                if _sample_uniform(generator) < accept_p:
                    accepted_k += 1
                    continue
                nogood_table.record(seq + d_tokens[:j], draft_tok)
                residual = leviathan_residual_distribution(p_j, q_j)
                next_token = _sample_from_probs(residual, generator)
                break

        if next_token is None:
            next_token = _sample_or_argmax_logits(v_logits[k], temperature, generator)

        accepted_draft_tokens += accepted_k
        committed_new = [*d_tokens[:accepted_k], next_token]

        # Truncate cleanly if EOS appeared inside an accepted draft prefix.
        if eos_token_id is not None and eos_token_id in committed_new:
            eos_idx = committed_new.index(eos_token_id)
            committed_new = committed_new[: eos_idx + 1]
            accepted_k = min(accepted_k, eos_idx)

        generated.extend(committed_new)
        seq.extend(committed_new)
        decode_accepted += len(committed_new)

        valid_cache_len = seq_len_before + accepted_k
        target_cache.crop(valid_cache_len)
        if draft_cache is not None and draft_cache.seq_len(0) > valid_cache_len:
            draft_cache.crop(valid_cache_len)

    wall = time.perf_counter() - t_start
    wasted = decode_verify_processed - decode_accepted
    verify_eff = (
        float(decode_accepted) / float(decode_verify_processed) if decode_verify_processed > 0 else 1.0
    )
    return SpeculativeResult(
        token_ids=generated,
        full_sequence=seq,
        policy=policy,
        target_forward_passes=target_fwd_passes,
        decode_target_passes=decode_target_passes,
        draft_forward_passes=draft_fwd_passes,
        t1_draft_tokens=t1_draft_tokens,
        neural_draft_tokens=neural_draft_tokens,
        total_draft_tokens=total_draft_tokens,
        accepted_draft_tokens=accepted_draft_tokens,
        total_generated_tokens=len(generated),
        decode_verify_tokens_processed=decode_verify_processed,
        decode_accepted_tokens=decode_accepted,
        wasted_verify_tokens=wasted,
        verify_efficiency=verify_eff,
        accepted_per_target_step=float(len(generated)) / float(target_fwd_passes),
        decode_accepted_per_target_step=(
            float(decode_accepted) / float(decode_target_passes) if decode_target_passes > 0 else 1.0
        ),
        state_histogram=state_histogram,
        nogood_hits=nogood_hits,
        nogood_recorded=nogood_table.recorded_count,
        wall_time_s=wall,
    )
