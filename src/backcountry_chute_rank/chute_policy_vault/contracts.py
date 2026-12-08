"""Data contracts for versioned chute policies and avalanche hazard windows."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AvalancheHazardWindow:
    """Half-open UTC [start_utc, end_utc) wet-slide or solar-warming hazard window."""

    window_id: str
    aspect_quadrants: tuple[str, ...]
    min_elevation_m: float
    max_elevation_m: float
    start_utc: str
    end_utc: str
    hazard_level: str
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "aspect_quadrants": list(self.aspect_quadrants),
            "min_elevation_m": self.min_elevation_m,
            "max_elevation_m": self.max_elevation_m,
            "start_utc": self.start_utc,
            "end_utc": self.end_utc,
            "hazard_level": self.hazard_level,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class ChutePolicySnapshot:
    """Immutable snapshot of ranking, diversity, and avalanche window configuration."""

    policy_id: str
    version: int
    config_hash: str
    effective_from_utc: str
    slate_size: int
    sliding_window_size: int
    max_aspect_per_window: int
    max_trap_per_window: int
    aspect_quotas: dict[str, str]
    temperature: float
    energy_ood_threshold: float
    zscore_norm_ood_limit: float
    freshness_half_life_hours: float
    freshness_weight: float
    min_beacon_battery_pct: float
    scoring_weights: dict[str, float]
    avalanche_windows: tuple[AvalancheHazardWindow, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "version": self.version,
            "config_hash": self.config_hash,
            "effective_from_utc": self.effective_from_utc,
            "slate_size": self.slate_size,
            "sliding_window_size": self.sliding_window_size,
            "max_aspect_per_window": self.max_aspect_per_window,
            "max_trap_per_window": self.max_trap_per_window,
            "aspect_quotas": dict(self.aspect_quotas),
            "temperature": self.temperature,
            "energy_ood_threshold": self.energy_ood_threshold,
            "zscore_norm_ood_limit": self.zscore_norm_ood_limit,
            "freshness_half_life_hours": self.freshness_half_life_hours,
            "freshness_weight": self.freshness_weight,
            "min_beacon_battery_pct": self.min_beacon_battery_pct,
            "scoring_weights": dict(self.scoring_weights),
            "avalanche_windows": [w.to_dict() for w in self.avalanche_windows],
        }


@dataclass(frozen=True)
class PolicyPublishResult:
    """Result returned after policy publish or rollback with broadcast telemetry."""

    snapshot: ChutePolicySnapshot
    storage_mode: str
    degraded_reason: str | None
    listeners_notified: int
    created_utc: str
    author: str
    note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot": self.snapshot.to_dict(),
            "storage_mode": self.storage_mode,
            "degraded_reason": self.degraded_reason,
            "listeners_notified": self.listeners_notified,
            "created_utc": self.created_utc,
            "author": self.author,
            "note": self.note,
        }
