"""Welford online reduction and batch-invariant standardization for snowpack telemetry."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from ..skier_pref_prep.contracts import PreparedCouloir
from .contracts import (
    NormalizedSnowpackVector,
    SNOWPACK_FEATURE_NAMES,
    SnowpackScalerState,
    WelfordFeatureStats,
)


class WelfordAccumulator:
    """Numerically stable one-pass online mean and M2 variance accumulator."""

    def __init__(self, feature_name: str, eps: float = 1e-8) -> None:
        if eps <= 0.0:
            raise ValueError("eps must be strictly positive")
        self.feature_name = feature_name
        self.eps = float(eps)
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, value: float) -> None:
        """Incorporate one finite observation using Welford's recurrence."""
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(f"Non-finite observation for {self.feature_name}: {value}")
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 += delta * delta2

    def merge(self, other: WelfordAccumulator) -> WelfordAccumulator:
        """Combine two accumulators using Chan's parallel Welford merge."""
        if self.feature_name != other.feature_name:
            raise ValueError("Cannot merge accumulators for different features")
        merged = WelfordAccumulator(self.feature_name, eps=self.eps)
        if self.count == 0:
            merged.count, merged.mean, merged.m2 = other.count, other.mean, other.m2
            return merged
        if other.count == 0:
            merged.count, merged.mean, merged.m2 = self.count, self.mean, self.m2
            return merged
        total = self.count + other.count
        delta = other.mean - self.mean
        merged.count = total
        merged.mean = self.mean + delta * (other.count / total)
        merged.m2 = (
            self.m2
            + other.m2
            + (delta * delta) * (self.count * other.count / total)
        )
        return merged

    def snapshot(self) -> WelfordFeatureStats:
        """Finalize immutable statistics with variance floor inside sqrt(var + eps)."""
        if self.count == 0:
            var = 0.0
        else:
            var = max(0.0, self.m2 / self.count)
        std_eps = math.sqrt(var + self.eps)
        is_zero_var = var <= 1e-12
        return WelfordFeatureStats(
            feature_name=self.feature_name,
            count=self.count,
            mean=self.mean,
            m2=self.m2,
            variance=var,
            std_eps=std_eps,
            is_zero_variance=is_zero_var,
        )


def _extract_feature(item: PreparedCouloir | Mapping[str, Any], name: str) -> float:
    if isinstance(item, PreparedCouloir):
        return float(getattr(item, name))
    return float(item[name])


class SnowpackWelfordNormService:
    """Fits reference snowpack statistics and performs batch-invariant z-scoring."""

    def __init__(self, basin_id: str = "wasatch-teton-corridor", eps: float = 1e-8) -> None:
        if eps <= 0.0:
            raise ValueError("eps must be strictly positive")
        self.basin_id = basin_id
        self.eps = float(eps)
        self._frozen_state: SnowpackScalerState | None = None

    @property
    def state(self) -> SnowpackScalerState | None:
        return self._frozen_state

    def fit_reference(
        self,
        samples: Sequence[PreparedCouloir | Mapping[str, Any]],
        feature_names: Sequence[str] = SNOWPACK_FEATURE_NAMES,
    ) -> SnowpackScalerState:
        """Fit Welford statistics on historical reference snowpack records."""
        if not samples:
            raise ValueError("ERR_EMPTY_REFERENCE_SAMPLES")

        accumulators = {
            name: WelfordAccumulator(name, eps=self.eps) for name in feature_names
        }
        for row in samples:
            for name in feature_names:
                val = _extract_feature(row, name)
                accumulators[name].update(val)

        stats_map: dict[str, WelfordFeatureStats] = {}
        zero_vars: list[str] = []
        for name in feature_names:
            snap = accumulators[name].snapshot()
            stats_map[name] = snap
            if snap.is_zero_variance:
                zero_vars.append(name)

        self._frozen_state = SnowpackScalerState(
            basin_id=self.basin_id,
            eps=self.eps,
            sample_count=len(samples),
            stats_by_feature=stats_map,
            zero_variance_features=tuple(zero_vars),
        )
        return self._frozen_state

    def transform_single(
        self,
        candidate: PreparedCouloir | Mapping[str, Any],
        scaler_state: SnowpackScalerState | None = None,
    ) -> NormalizedSnowpackVector:
        """Transform a single couloir using frozen Welford reference stats (batch-invariant)."""
        state = scaler_state or self._frozen_state
        if state is None:
            raise RuntimeError("ERR_SCALER_NOT_FITTED")

        zscores: dict[str, float] = {}
        diagnostics: list[str] = []
        sq_sum = 0.0
        for name, stats in state.stats_by_feature.items():
            raw_val = _extract_feature(candidate, name)
            z = (raw_val - stats.mean) / stats.std_eps
            if stats.is_zero_variance:
                diagnostics.append(f"ZERO_VAR_GUARD:{name}")
            zscores[name] = z
            sq_sum += z * z

        l2_norm = math.sqrt(sq_sum)
        if isinstance(candidate, PreparedCouloir):
            chute_id = candidate.chute_id
            aspect_quad = candidate.aspect_quadrant
            terrain_trap = candidate.terrain_trap
            pitch_match = candidate.pitch_match_score
            aspect_aff = candidate.aspect_affinity
            trap_pen = candidate.trap_penalty
            storm_ts = candidate.storm_deposited_utc
        else:
            chute_id = str(candidate.get("chute_id", "sample-row"))
            aspect_quad = str(candidate.get("aspect_quadrant", "N"))
            terrain_trap = str(candidate.get("terrain_trap", "OPEN_BOWL"))
            pitch_match = float(candidate.get("pitch_match_score", 0.5))
            aspect_aff = float(candidate.get("aspect_affinity", 0.5))
            trap_pen = float(candidate.get("trap_penalty", 0.05))
            storm_ts = str(candidate.get("storm_deposited_utc", "2026-02-15T12:00:00Z"))

        return NormalizedSnowpackVector(
            chute_id=chute_id,
            aspect_quadrant=aspect_quad,
            terrain_trap=terrain_trap,
            zscores=zscores,
            l2_norm=l2_norm,
            pitch_match_score=pitch_match,
            aspect_affinity=aspect_aff,
            trap_penalty=trap_pen,
            storm_deposited_utc=storm_ts,
            valid=True,
            diagnostics=tuple(diagnostics),
        )

    def transform_batch(
        self,
        candidates: Sequence[PreparedCouloir | Mapping[str, Any]],
        valid_mask: Sequence[bool] | None = None,
        scaler_state: SnowpackScalerState | None = None,
    ) -> list[NormalizedSnowpackVector]:
        """Transform a batch with optional padding mask while preserving strict batch invariance."""
        state = scaler_state or self._frozen_state
        if state is None:
            raise RuntimeError("ERR_SCALER_NOT_FITTED")
        if valid_mask is not None and len(valid_mask) != len(candidates):
            raise ValueError("ERR_MASK_LENGTH_MISMATCH")

        results: list[NormalizedSnowpackVector] = []
        for idx, cand in enumerate(candidates):
            is_valid = True if valid_mask is None else bool(valid_mask[idx])
            if not is_valid:
                zero_z = {name: 0.0 for name in state.stats_by_feature}
                chute_id = (
                    cand.chute_id
                    if isinstance(cand, PreparedCouloir)
                    else str(cand.get("chute_id", f"pad-{idx}"))
                )
                results.append(
                    NormalizedSnowpackVector(
                        chute_id=chute_id,
                        aspect_quadrant="N",
                        terrain_trap="OPEN_BOWL",
                        zscores=zero_z,
                        l2_norm=0.0,
                        pitch_match_score=0.0,
                        aspect_affinity=0.0,
                        trap_penalty=0.0,
                        storm_deposited_utc="1970-01-01T00:00:00Z",
                        valid=False,
                        diagnostics=("MASKED_PADDING_SLOT",),
                    )
                )
                continue
            results.append(self.transform_single(cand, scaler_state=state))
        return results
