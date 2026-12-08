"""Contracts for fine couloir ranking, calibration, and OOD energy gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_SCORING_WEIGHTS: dict[str, float] = {
    "powder_depth_z": 0.42,
    "slab_density_z": -0.28,
    "wind_loading_z": -0.34,
    "pitch_match": 0.31,
    "hoar_layer_z": -0.39,
    "solar_flux_z": -0.24,
    "trap_penalty": -0.45,
}


@dataclass(frozen=True)
class RankedChuteScore:
    """Fine ranker output for a single couloir candidate."""

    chute_id: str
    aspect_quadrant: str
    terrain_trap: str
    raw_logit: float
    class_logits: tuple[float, float, float]
    calibrated_prob: float
    listwise_attention_weight: float
    free_energy: float
    ood_rejected: bool
    ood_reason: str | None
    rank_score: float
    storm_deposited_utc: str
    valid: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "chute_id": self.chute_id,
            "aspect_quadrant": self.aspect_quadrant,
            "terrain_trap": self.terrain_trap,
            "raw_logit": self.raw_logit,
            "class_logits": list(self.class_logits),
            "calibrated_prob": self.calibrated_prob,
            "listwise_attention_weight": self.listwise_attention_weight,
            "free_energy": self.free_energy,
            "ood_rejected": self.ood_rejected,
            "ood_reason": self.ood_reason,
            "rank_score": self.rank_score,
            "storm_deposited_utc": self.storm_deposited_utc,
            "valid": self.valid,
        }


@dataclass(frozen=True)
class RankerCacheStats:
    """Cache telemetry tracking config_hash invalidation."""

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
class FineRankBatchResult:
    """Batch fine-ranking result separated into eligible and OOD-rejected items."""

    config_hash: str
    temperature: float
    energy_ood_threshold: float
    scored_items: tuple[RankedChuteScore, ...]
    ood_rejected_items: tuple[RankedChuteScore, ...] = field(default_factory=tuple)
    cache_stats: RankerCacheStats | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "temperature": self.temperature,
            "energy_ood_threshold": self.energy_ood_threshold,
            "scored_count": len(self.scored_items),
            "ood_rejected_count": len(self.ood_rejected_items),
            "scored_items": [item.to_dict() for item in self.scored_items],
            "ood_rejected_items": [item.to_dict() for item in self.ood_rejected_items],
            "cache_stats": self.cache_stats.to_dict() if self.cache_stats else None,
        }
