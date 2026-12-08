"""Numerically stable shifted LogSumExp/Softmax, ECE temperature scaling, and Helmholtz OOD."""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, getcontext
from typing import Mapping, Sequence

from ..snowpack_welford_norm.contracts import NormalizedSnowpackVector
from .contracts import (
    DEFAULT_SCORING_WEIGHTS,
    FineRankBatchResult,
    RankerCacheStats,
    RankedChuteScore,
)


def stable_logsumexp(
    logits: Sequence[float],
    mask: Sequence[bool] | None = None,
    temperature: float = 1.0,
) -> float:
    """Compute shifted LogSumExp(logits / T) over unmasked positions without overflow."""
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive")
    if mask is not None and len(mask) != len(logits):
        raise ValueError("ERR_MASK_LENGTH_MISMATCH")

    active_scaled: list[float] = []
    for idx, val in enumerate(logits):
        if mask is not None and not mask[idx]:
            continue
        scaled = float(val) / float(temperature)
        if not math.isfinite(scaled):
            raise ValueError(f"Non-finite logit at index {idx}: {val}")
        active_scaled.append(scaled)

    if not active_scaled:
        return 0.0

    max_val = max(active_scaled)
    exp_sum = sum(math.exp(v - max_val) for v in active_scaled)
    return max_val + math.log(exp_sum)


def stable_softmax(
    logits: Sequence[float],
    mask: Sequence[bool] | None = None,
    temperature: float = 1.0,
) -> list[float]:
    """Compute temperature-scaled shifted Softmax; all-masked inputs safely return zeros."""
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive")
    if mask is not None and len(mask) != len(logits):
        raise ValueError("ERR_MASK_LENGTH_MISMATCH")
    if not logits:
        return []

    active_indices = [
        idx for idx in range(len(logits)) if mask is None or bool(mask[idx])
    ]
    if not active_indices:
        return [0.0 for _ in logits]

    scaled = [float(logits[idx]) / float(temperature) for idx in active_indices]
    for idx, val in zip(active_indices, scaled):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite logit at index {idx}: {logits[idx]}")

    max_val = max(scaled)
    exps = [math.exp(v - max_val) for v in scaled]
    denom = sum(exps)
    probs = [0.0 for _ in logits]
    if denom <= 0.0 or not math.isfinite(denom):
        return probs
    for idx, e in zip(active_indices, exps):
        probs[idx] = e / denom
    return probs


def oracle_logsumexp_decimal(logits: Sequence[float], temperature: float = 1.0) -> Decimal:
    """High-precision Decimal reference oracle for LogSumExp."""
    if not logits:
        return Decimal("0")
    getcontext().prec = 80
    temp = Decimal(str(temperature))
    scaled = [Decimal(str(x)) / temp for x in logits]
    mx = max(scaled)
    acc = sum((val - mx).exp() for val in scaled)
    return mx + acc.ln()


def oracle_softmax_decimal(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """High-precision Decimal reference oracle for Softmax."""
    if not logits:
        return []
    getcontext().prec = 80
    temp = Decimal(str(temperature))
    scaled = [Decimal(str(x)) / temp for x in logits]
    mx = max(scaled)
    exps = [(val - mx).exp() for val in scaled]
    denom = sum(exps)
    return [float(e / denom) for e in exps]


def stable_sigmoid(logit: float) -> float:
    """Overflow-free binary sigmoid."""
    x = float(logit)
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def helmholtz_free_energy(class_logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute Helmholtz free energy E(x) = -T * LogSumExp(logits / T)."""
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive")
    if not class_logits:
        return 0.0
    lse = stable_logsumexp(class_logits, temperature=temperature)
    return -float(temperature) * lse


def compute_ece(probs: Sequence[float], labels: Sequence[int], num_bins: int = 10) -> float:
    """Expected Calibration Error across equal-width probability bins."""
    if len(probs) != len(labels):
        raise ValueError("ERR_ECE_LENGTH_MISMATCH")
    if not probs:
        return 0.0
    n = len(probs)
    ece = 0.0
    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        indices = [
            i
            for i, p in enumerate(probs)
            if (lo <= p <= hi if b == num_bins - 1 else lo <= p < hi)
        ]
        if not indices:
            continue
        avg_conf = sum(float(probs[i]) for i in indices) / len(indices)
        avg_acc = sum(float(labels[i]) for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(avg_acc - avg_conf)
    return ece


def fit_temperature_ece(
    calibration_samples: Sequence[Mapping[str, float | int]],
    grid: Sequence[float] = (0.5, 0.75, 1.0, 1.25, 1.45, 1.75, 2.0, 2.5, 3.0),
    num_bins: int = 10,
) -> tuple[float, float, float]:
    """Select temperature minimizing ECE over candidate grid; returns (best_T, raw_ece, cal_ece)."""
    if not calibration_samples:
        return 1.0, 0.0, 0.0
    logits = [float(row["logit"]) for row in calibration_samples]
    labels = [int(row["label"]) for row in calibration_samples]
    raw_probs = [stable_sigmoid(x) for x in logits]
    raw_ece = compute_ece(raw_probs, labels, num_bins=num_bins)

    best_t = 1.0
    best_ece = raw_ece
    for t in grid:
        if t <= 0.0:
            continue
        probs = [stable_sigmoid(x / float(t)) for x in logits]
        ece = compute_ece(probs, labels, num_bins=num_bins)
        if ece < best_ece - 1e-12:
            best_ece = ece
            best_t = float(t)
    return best_t, raw_ece, best_ece


class ChuteMatchRankerService:
    """Batch-invariant fine ranker with config_hash-keyed cache invalidation."""

    def __init__(
        self,
        *,
        config_hash: str = "seed-v1",
        temperature: float = 1.45,
        energy_ood_threshold: float = -1.25,
        zscore_norm_ood_limit: float = 6.5,
        weights: Mapping[str, float] | None = None,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError("temperature must be strictly positive")
        self.config_hash = str(config_hash)
        self.temperature = float(temperature)
        self.energy_ood_threshold = float(energy_ood_threshold)
        self.zscore_norm_ood_limit = float(zscore_norm_ood_limit)
        self.weights = dict(weights or DEFAULT_SCORING_WEIGHTS)
        self._cache: dict[tuple[str, str, str], RankedChuteScore] = {}
        self._hits = 0
        self._misses = 0
        self._invalidations = 0

    def update_policy_config(
        self,
        *,
        config_hash: str,
        temperature: float | None = None,
        energy_ood_threshold: float | None = None,
        zscore_norm_ood_limit: float | None = None,
        weights: Mapping[str, float] | None = None,
    ) -> bool:
        """Invalidate cached per-chute scores whenever policy config_hash changes."""
        changed = str(config_hash) != self.config_hash
        if temperature is not None:
            if temperature <= 0.0:
                raise ValueError("temperature must be strictly positive")
            self.temperature = float(temperature)
        if energy_ood_threshold is not None:
            self.energy_ood_threshold = float(energy_ood_threshold)
        if zscore_norm_ood_limit is not None:
            self.zscore_norm_ood_limit = float(zscore_norm_ood_limit)
        if weights is not None:
            self.weights = dict(weights)
        if changed:
            self.config_hash = str(config_hash)
            self._cache.clear()
            self._invalidations += 1
        return changed

    def cache_stats(self) -> RankerCacheStats:
        return RankerCacheStats(
            active_config_hash=self.config_hash,
            hits=self._hits,
            misses=self._misses,
            invalidations=self._invalidations,
            cached_entries=len(self._cache),
        )

    def _vector_digest(self, vec: NormalizedSnowpackVector) -> str:
        payload = {
            "zscores": {k: round(v, 9) for k, v in sorted(vec.zscores.items())},
            "pitch_match": round(vec.pitch_match_score, 9),
            "aspect_affinity": round(vec.aspect_affinity, 9),
            "trap_penalty": round(vec.trap_penalty, 9),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]

    def score_single(self, vec: NormalizedSnowpackVector) -> RankedChuteScore:
        """Score a single normalized couloir strictly independently of any batch peers."""
        if not vec.valid:
            return RankedChuteScore(
                chute_id=vec.chute_id,
                aspect_quadrant=vec.aspect_quadrant,
                terrain_trap=vec.terrain_trap,
                raw_logit=0.0,
                class_logits=(0.0, 0.0, 0.0),
                calibrated_prob=0.0,
                listwise_attention_weight=0.0,
                free_energy=0.0,
                ood_rejected=True,
                ood_reason="MASKED_PADDING_SLOT",
                rank_score=-999.0,
                storm_deposited_utc=vec.storm_deposited_utc,
                valid=False,
            )

        digest = self._vector_digest(vec)
        cache_key = (self.config_hash, vec.chute_id, digest)
        cached = self._cache.get(cache_key)
        if cached is not None:
            self._hits += 1
            return cached

        self._misses += 1
        z = vec.zscores
        w = self.weights
        raw_logit = (
            w.get("powder_depth_z", 0.42) * z.get("powder_depth_cm", 0.0)
            + w.get("slab_density_z", -0.28) * z.get("slab_density_kg_m3", 0.0)
            + w.get("wind_loading_z", -0.34) * z.get("wind_loading_index", 0.0)
            + w.get("hoar_layer_z", -0.39) * z.get("hoar_layer_cm", 0.0)
            + w.get("solar_flux_z", -0.24) * z.get("solar_flux_wm2", 0.0)
            + w.get("pitch_match", 0.31) * (vec.pitch_match_score - 0.5) * 2.0
            + w.get("trap_penalty", -0.45) * vec.trap_penalty
            + 0.35 * vec.aspect_affinity
        )

        # Class logits for 3 latent operational states; anomalous L2 norm collapses energy
        norm_penalty = max(0.0, vec.l2_norm - 2.2) * 1.15
        logit_prime = 1.15 + raw_logit - norm_penalty
        logit_tech = 0.55 + 0.65 * raw_logit - 0.85 * norm_penalty
        logit_marginal = -0.35 - 0.50 * raw_logit - 0.75 * norm_penalty
        class_logits = (logit_prime, logit_tech, logit_marginal)

        free_energy = helmholtz_free_energy(class_logits, temperature=self.temperature)
        ood_reason: str | None = None
        if vec.l2_norm > self.zscore_norm_ood_limit:
            ood_reason = "OOD_TELEMETRY_NORM_EXCEEDED"
        elif free_energy > self.energy_ood_threshold:
            ood_reason = "OOD_FREE_ENERGY_EXCEEDED"

        calibrated_prob = stable_sigmoid(raw_logit / self.temperature)
        rank_score = (
            0.70 * calibrated_prob + 0.30 * vec.aspect_affinity - 0.15 * vec.trap_penalty
        )
        if ood_reason is not None:
            rank_score = -100.0 - abs(free_energy)

        scored = RankedChuteScore(
            chute_id=vec.chute_id,
            aspect_quadrant=vec.aspect_quadrant,
            terrain_trap=vec.terrain_trap,
            raw_logit=round(raw_logit, 8),
            class_logits=tuple(round(v, 8) for v in class_logits),  # type: ignore[arg-type]
            calibrated_prob=round(calibrated_prob, 8),
            listwise_attention_weight=1.0,
            free_energy=round(free_energy, 8),
            ood_rejected=(ood_reason is not None),
            ood_reason=ood_reason,
            rank_score=round(rank_score, 8),
            storm_deposited_utc=vec.storm_deposited_utc,
            valid=True,
        )
        self._cache[cache_key] = scored
        return scored

    def score_batch(
        self,
        vectors: Sequence[NormalizedSnowpackVector],
        valid_mask: Sequence[bool] | None = None,
    ) -> FineRankBatchResult:
        """Score a batch with padding-mask isolation and batch-invariant single-sample scoring."""
        if valid_mask is not None and len(valid_mask) != len(vectors):
            raise ValueError("ERR_MASK_LENGTH_MISMATCH")

        per_item: list[RankedChuteScore] = []
        valid_flags: list[bool] = []
        for idx, vec in enumerate(vectors):
            flag = vec.valid and (True if valid_mask is None else bool(valid_mask[idx]))
            valid_flags.append(flag)
            if not flag:
                per_item.append(
                    self.score_single(
                        NormalizedSnowpackVector(
                            chute_id=vec.chute_id,
                            aspect_quadrant=vec.aspect_quadrant,
                            terrain_trap=vec.terrain_trap,
                            zscores=vec.zscores,
                            l2_norm=vec.l2_norm,
                            pitch_match_score=vec.pitch_match_score,
                            aspect_affinity=vec.aspect_affinity,
                            trap_penalty=vec.trap_penalty,
                            storm_deposited_utc=vec.storm_deposited_utc,
                            valid=False,
                        )
                    )
                )
            else:
                per_item.append(self.score_single(vec))

        eligible_mask = [
            flag and (not item.ood_rejected) for flag, item in zip(valid_flags, per_item)
        ]
        attn_weights = stable_softmax(
            [item.raw_logit for item in per_item],
            mask=eligible_mask,
            temperature=self.temperature,
        )

        scored_items: list[RankedChuteScore] = []
        ood_rejected: list[RankedChuteScore] = []
        for item, flag, attn in zip(per_item, valid_flags, attn_weights):
            if not flag:
                continue
            updated = RankedChuteScore(
                chute_id=item.chute_id,
                aspect_quadrant=item.aspect_quadrant,
                terrain_trap=item.terrain_trap,
                raw_logit=item.raw_logit,
                class_logits=item.class_logits,
                calibrated_prob=item.calibrated_prob,
                listwise_attention_weight=round(attn, 8),
                free_energy=item.free_energy,
                ood_rejected=item.ood_rejected,
                ood_reason=item.ood_reason,
                rank_score=item.rank_score,
                storm_deposited_utc=item.storm_deposited_utc,
                valid=True,
            )
            if updated.ood_rejected:
                ood_rejected.append(updated)
            else:
                scored_items.append(updated)

        scored_items.sort(key=lambda s: (-s.rank_score, s.chute_id))
        return FineRankBatchResult(
            config_hash=self.config_hash,
            temperature=self.temperature,
            energy_ood_threshold=self.energy_ood_threshold,
            scored_items=tuple(scored_items),
            ood_rejected_items=tuple(ood_rejected),
            cache_stats=self.cache_stats(),
        )
