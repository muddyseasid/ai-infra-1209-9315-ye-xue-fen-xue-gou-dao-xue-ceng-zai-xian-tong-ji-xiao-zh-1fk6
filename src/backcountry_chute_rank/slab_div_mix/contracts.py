"""Data contracts for aspect quota apportionment and sliding-window diversity mixing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ASPECT_QUADRANTS: tuple[str, ...] = ("N", "E", "S", "W")


@dataclass(frozen=True)
class ScatteredChuteSlot:
    """Ranked couloir annotated with its diversity-scattered position and aspect quota state."""

    position: int
    chute_id: str
    aspect_quadrant: str
    terrain_trap: str
    fine_rank_score: float
    diversity_adjusted_score: float
    calibrated_prob: float
    free_energy: float
    storm_deposited_utc: str
    quota_bucket_satisfied: bool
    window_constraint_relaxed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": self.position,
            "chute_id": self.chute_id,
            "aspect_quadrant": self.aspect_quadrant,
            "terrain_trap": self.terrain_trap,
            "fine_rank_score": self.fine_rank_score,
            "diversity_adjusted_score": self.diversity_adjusted_score,
            "calibrated_prob": self.calibrated_prob,
            "free_energy": self.free_energy,
            "storm_deposited_utc": self.storm_deposited_utc,
            "quota_bucket_satisfied": self.quota_bucket_satisfied,
            "window_constraint_relaxed": self.window_constraint_relaxed,
        }


@dataclass(frozen=True)
class SlabMixPlan:
    """Complete snowpack aspect-scattered slate with quota conservation telemetry."""

    slate_size_requested: int
    total_allocated_quota: int
    target_quotas: dict[str, int]
    realized_counts: dict[str, int]
    sliding_window_size: int
    max_aspect_per_window: int
    scattered_slots: tuple[ScatteredChuteSlot, ...]
    diagnostics: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slate_size_requested": self.slate_size_requested,
            "total_allocated_quota": self.total_allocated_quota,
            "target_quotas": dict(self.target_quotas),
            "realized_counts": dict(self.realized_counts),
            "sliding_window_size": self.sliding_window_size,
            "max_aspect_per_window": self.max_aspect_per_window,
            "scattered_count": len(self.scattered_slots),
            "diagnostics": list(self.diagnostics),
            "scattered_slots": [slot.to_dict() for slot in self.scattered_slots],
        }
