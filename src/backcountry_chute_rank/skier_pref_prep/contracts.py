"""Data contracts for guide profile readiness and couloir candidate intake."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ASPECT_QUADRANT_MAP: dict[str, str] = {
    "N": "N",
    "NE": "E",
    "E": "E",
    "SE": "S",
    "S": "S",
    "SW": "W",
    "W": "W",
    "NW": "N",
}

TERRAIN_TRAP_PENALTIES: dict[str, float] = {
    "OPEN_BOWL": 0.05,
    "GULLY": 0.35,
    "CLIFF_BAND": 0.65,
    "CREVASSE_CONVERGENCE": 0.85,
}

VALID_TERRAIN_TRAPS: frozenset[str] = frozenset(TERRAIN_TRAP_PENALTIES.keys())

REQUIRED_CANDIDATE_FIELDS: tuple[str, ...] = (
    "chute_id",
    "name",
    "aspect",
    "elevation_m",
    "vertical_m",
    "pitch_deg",
    "required_tier",
    "terrain_trap",
    "powder_depth_cm",
    "slab_density_kg_m3",
    "wind_loading_index",
    "hoar_layer_cm",
    "solar_flux_wm2",
    "storm_deposited_utc",
)


@dataclass(frozen=True)
class GuideProfile:
    """Validated alpine guide capability and safety gear telemetry."""

    guide_id: str
    cert_tier: int
    beacon_battery_pct: float
    beacon_freq_khz: int
    airbag_ready: bool
    airbag_psi: float
    party_size: int
    preferred_pitch_deg: float
    max_pitch_deg: float
    max_vertical_m: float
    preferred_aspects: tuple[str, ...] = ("N", "W", "E")

    def gear_ready_for_steep(self, min_beacon_pct: float = 60.0) -> tuple[bool, list[str]]:
        """Check transceiver battery, 457kHz frequency, and airbag cartridge pressure."""
        issues: list[str] = []
        if self.beacon_freq_khz != 457:
            issues.append("ERR_BEACON_FREQ_INVALID")
        if self.beacon_battery_pct < min_beacon_pct:
            issues.append("ERR_BEACON_LOW")
        if not self.airbag_ready or self.airbag_psi < 2000.0:
            issues.append("ERR_AIRBAG_UNARMED")
        return (len(issues) == 0, issues)


@dataclass(frozen=True)
class PreparedCouloir:
    """Normalized couloir candidate passing intake and guide-safety gating."""

    chute_id: str
    name: str
    raw_aspect: str
    aspect_quadrant: str
    elevation_m: float
    vertical_m: float
    pitch_deg: float
    required_tier: int
    terrain_trap: str
    trap_penalty: float
    powder_depth_cm: float
    slab_density_kg_m3: float
    wind_loading_index: float
    hoar_layer_cm: float
    solar_flux_wm2: float
    storm_deposited_utc: str
    pitch_match_score: float
    aspect_affinity: float
    party_exposure_factor: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "chute_id": self.chute_id,
            "name": self.name,
            "raw_aspect": self.raw_aspect,
            "aspect_quadrant": self.aspect_quadrant,
            "elevation_m": self.elevation_m,
            "vertical_m": self.vertical_m,
            "pitch_deg": self.pitch_deg,
            "required_tier": self.required_tier,
            "terrain_trap": self.terrain_trap,
            "trap_penalty": self.trap_penalty,
            "powder_depth_cm": self.powder_depth_cm,
            "slab_density_kg_m3": self.slab_density_kg_m3,
            "wind_loading_index": self.wind_loading_index,
            "hoar_layer_cm": self.hoar_layer_cm,
            "solar_flux_wm2": self.solar_flux_wm2,
            "storm_deposited_utc": self.storm_deposited_utc,
            "pitch_match_score": self.pitch_match_score,
            "aspect_affinity": self.aspect_affinity,
            "party_exposure_factor": self.party_exposure_factor,
        }


@dataclass(frozen=True)
class QuarantinedCandidate:
    """Candidate rejected during intake validation or safety readiness gating."""

    chute_id: str
    reason_codes: tuple[str, ...]
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "chute_id": self.chute_id,
            "reason_codes": list(self.reason_codes),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class IntakeBatchReport:
    """Output of guide validation and couloir intake filtering."""

    guide_id: str
    dispatch_utc: str
    accepted: tuple[PreparedCouloir, ...]
    quarantined: tuple[QuarantinedCandidate, ...] = field(default_factory=tuple)
    gear_warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "guide_id": self.guide_id,
            "dispatch_utc": self.dispatch_utc,
            "accepted_count": len(self.accepted),
            "quarantined_count": len(self.quarantined),
            "gear_warnings": list(self.gear_warnings),
            "accepted": [item.to_dict() for item in self.accepted],
            "quarantined": [item.to_dict() for item in self.quarantined],
        }
