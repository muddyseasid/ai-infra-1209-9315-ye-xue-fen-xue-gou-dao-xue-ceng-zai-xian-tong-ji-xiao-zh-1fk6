"""Contracts for half-open avalanche hazard exclusion and freshness reranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class FinalRankedChute:
    """Final dispatchable couloir entry after hazard window filtering and freshness boost."""

    final_rank: int
    chute_id: str
    aspect_quadrant: str
    terrain_trap: str
    elevation_m: float
    diversity_position: int
    diversity_adjusted_score: float
    freshness_age_hours: float
    freshness_score: float
    final_score: float
    calibrated_prob: float
    free_energy: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_rank": self.final_rank,
            "chute_id": self.chute_id,
            "aspect_quadrant": self.aspect_quadrant,
            "terrain_trap": self.terrain_trap,
            "elevation_m": self.elevation_m,
            "diversity_position": self.diversity_position,
            "diversity_adjusted_score": self.diversity_adjusted_score,
            "freshness_age_hours": self.freshness_age_hours,
            "freshness_score": self.freshness_score,
            "final_score": self.final_score,
            "calibrated_prob": self.calibrated_prob,
            "free_energy": self.free_energy,
        }


@dataclass(frozen=True)
class ExcludedHazardChute:
    """Couloir excluded because dispatch_utc falls inside active [start, end) window."""

    chute_id: str
    aspect_quadrant: str
    elevation_m: float
    window_id: str
    window_start_utc: str
    window_end_utc: str
    hazard_level: str
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "chute_id": self.chute_id,
            "aspect_quadrant": self.aspect_quadrant,
            "elevation_m": self.elevation_m,
            "window_id": self.window_id,
            "window_start_utc": self.window_start_utc,
            "window_end_utc": self.window_end_utc,
            "hazard_level": self.hazard_level,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class RerankCacheStats:
    """Cache invalidation statistics for avalanche window reranking."""

    active_config_hash: str
    hits: int
    misses: int
    invalidations: int
    cached_entries: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_config_hash": self.active_config_hash,
            "hits": self.hits,
            "misses": self.misses,
            "invalidations": self.invalidations,
            "cached_entries": self.cached_entries,
        }


@dataclass(frozen=True)
class AvalancheRerankResult:
    """Final dispatchable slate and half-open avalanche window exclusions."""

    config_hash: str
    dispatch_utc: str
    final_slate: tuple[FinalRankedChute, ...]
    excluded_by_window: tuple[ExcludedHazardChute, ...] = field(default_factory=tuple)
    cache_stats: RerankCacheStats | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "dispatch_utc": self.dispatch_utc,
            "final_count": len(self.final_slate),
            "excluded_count": len(self.excluded_by_window),
            "final_slate": [item.to_dict() for item in self.final_slate],
            "excluded_by_window": [item.to_dict() for item in self.excluded_by_window],
            "cache_stats": self.cache_stats.to_dict() if self.cache_stats else None,
        }
