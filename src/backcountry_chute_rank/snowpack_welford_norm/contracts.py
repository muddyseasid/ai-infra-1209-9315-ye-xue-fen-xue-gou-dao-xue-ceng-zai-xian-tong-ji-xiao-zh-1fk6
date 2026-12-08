"""Contracts for online Welford snowpack feature statistics and normalized vectors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SNOWPACK_FEATURE_NAMES: tuple[str, ...] = (
    "powder_depth_cm",
    "slab_density_kg_m3",
    "wind_loading_index",
    "pitch_deg",
    "hoar_layer_cm",
    "solar_flux_wm2",
)


@dataclass(frozen=True)
class WelfordFeatureStats:
    """Immutable Welford summary for a single snowpack metric."""

    feature_name: str
    count: int
    mean: float
    m2: float
    variance: float
    std_eps: float
    is_zero_variance: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
            "variance": self.variance,
            "std_eps": self.std_eps,
            "is_zero_variance": self.is_zero_variance,
        }


@dataclass(frozen=True)
class SnowpackScalerState:
    """Frozen reference snowpack normalization snapshot for batch-invariant inference."""

    basin_id: str
    eps: float
    sample_count: int
    stats_by_feature: dict[str, WelfordFeatureStats]
    zero_variance_features: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "basin_id": self.basin_id,
            "eps": self.eps,
            "sample_count": self.sample_count,
            "zero_variance_features": list(self.zero_variance_features),
            "stats_by_feature": {
                k: v.to_dict() for k, v in self.stats_by_feature.items()
            },
        }


@dataclass(frozen=True)
class NormalizedSnowpackVector:
    """Standardized snowpack telemetry for a single couloir candidate."""

    chute_id: str
    aspect_quadrant: str
    terrain_trap: str
    zscores: dict[str, float]
    l2_norm: float
    pitch_match_score: float
    aspect_affinity: float
    trap_penalty: float
    storm_deposited_utc: str
    valid: bool = True
    diagnostics: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chute_id": self.chute_id,
            "aspect_quadrant": self.aspect_quadrant,
            "terrain_trap": self.terrain_trap,
            "zscores": dict(self.zscores),
            "l2_norm": self.l2_norm,
            "pitch_match_score": self.pitch_match_score,
            "aspect_affinity": self.aspect_affinity,
            "trap_penalty": self.trap_penalty,
            "storm_deposited_utc": self.storm_deposited_utc,
            "valid": self.valid,
            "diagnostics": list(self.diagnostics),
        }
