"""Alpine guide readiness verification and backcountry couloir intake service."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from .contracts import (
    ASPECT_QUADRANT_MAP,
    GuideProfile,
    IntakeBatchReport,
    PreparedCouloir,
    QuarantinedCandidate,
    REQUIRED_CANDIDATE_FIELDS,
    TERRAIN_TRAP_PENALTIES,
    VALID_TERRAIN_TRAPS,
)


def parse_utc_timestamp(raw_ts: str) -> datetime:
    """Normalize ISO-8601 UTC/offset timestamp strings into timezone-aware UTC."""
    text = str(raw_ts).strip()
    if not text:
        raise ValueError("ERR_TIMESTAMP_EMPTY")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        raise ValueError(f"ERR_TIMESTAMP_NAIVE: {raw_ts}")
    return dt.astimezone(timezone.utc)


def normalize_aspect_quadrant(raw_aspect: str) -> str:
    """Map 8-point compass aspect onto primary N/E/S/W snowpack quadrants."""
    key = str(raw_aspect).strip().upper()
    if key not in ASPECT_QUADRANT_MAP:
        raise ValueError(f"ERR_INVALID_ASPECT: {raw_aspect}")
    return ASPECT_QUADRANT_MAP[key]


class SkierPrefPrepService:
    """Validates alpine guide equipment and gates backcountry couloir candidates."""

    def __init__(self, min_beacon_battery_pct: float = 60.0) -> None:
        self.min_beacon_battery_pct = float(min_beacon_battery_pct)

    def parse_guide_profile(self, raw_profile: dict[str, Any]) -> GuideProfile:
        """Build and validate a GuideProfile from request JSON."""
        if not isinstance(raw_profile, dict):
            raise ValueError("ERR_GUIDE_PROFILE_INVALID")
        guide_id = str(raw_profile.get("guide_id", "")).strip()
        if not guide_id:
            raise ValueError("ERR_GUIDE_ID_MISSING")
        cert_tier = int(raw_profile.get("cert_tier", 1))
        if cert_tier < 1 or cert_tier > 4:
            raise ValueError(f"ERR_CERT_TIER_RANGE: {cert_tier}")
        beacon_battery = float(raw_profile.get("beacon_battery_pct", 0.0))
        beacon_freq = int(raw_profile.get("beacon_freq_khz", 457))
        airbag_ready = bool(raw_profile.get("airbag_ready", False))
        airbag_psi = float(raw_profile.get("airbag_psi", 0.0))
        party_size = int(raw_profile.get("party_size", 1))
        if party_size < 1 or party_size > 12:
            raise ValueError(f"ERR_PARTY_SIZE_RANGE: {party_size}")
        preferred_pitch = float(raw_profile.get("preferred_pitch_deg", 35.0))
        max_pitch = float(raw_profile.get("max_pitch_deg", 42.0))
        max_vertical = float(raw_profile.get("max_vertical_m", 1200.0))
        if not (0.0 < preferred_pitch <= max_pitch < 75.0):
            raise ValueError("ERR_GUIDE_PITCH_LIMITS_INVALID")
        if max_vertical <= 0.0:
            raise ValueError("ERR_GUIDE_VERTICAL_INVALID")

        raw_pref_aspects = raw_profile.get("preferred_aspects", ["N", "W", "E"])
        pref_quads: list[str] = []
        for item in raw_pref_aspects:
            q = normalize_aspect_quadrant(str(item))
            if q not in pref_quads:
                pref_quads.append(q)
        if not pref_quads:
            pref_quads = ["N"]

        return GuideProfile(
            guide_id=guide_id,
            cert_tier=cert_tier,
            beacon_battery_pct=beacon_battery,
            beacon_freq_khz=beacon_freq,
            airbag_ready=airbag_ready,
            airbag_psi=airbag_psi,
            party_size=party_size,
            preferred_pitch_deg=preferred_pitch,
            max_pitch_deg=max_pitch,
            max_vertical_m=max_vertical,
            preferred_aspects=tuple(pref_quads),
        )

    def _validate_candidate_fields(
        self, raw: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, list[str]]:
        if not isinstance(raw, dict):
            return None, ["ERR_CANDIDATE_NOT_OBJECT"]
        missing = [f for f in REQUIRED_CANDIDATE_FIELDS if f not in raw or raw[f] is None]
        if missing:
            return None, [f"ERR_MISSING_FIELD:{','.join(missing)}"]

        reasons: list[str] = []
        chute_id = str(raw["chute_id"]).strip()
        name = str(raw["name"]).strip()
        if not chute_id or not name:
            reasons.append("ERR_EMPTY_IDENTIFIER")

        try:
            aspect_quad = normalize_aspect_quadrant(str(raw["aspect"]))
        except ValueError:
            aspect_quad = "N"
            reasons.append("ERR_INVALID_ASPECT")

        terrain_trap = str(raw["terrain_trap"]).strip().upper()
        if terrain_trap not in VALID_TERRAIN_TRAPS:
            reasons.append("ERR_INVALID_TERRAIN_TRAP")

        numeric_vals: dict[str, float] = {}
        for key in (
            "elevation_m",
            "vertical_m",
            "pitch_deg",
            "powder_depth_cm",
            "slab_density_kg_m3",
            "wind_loading_index",
            "hoar_layer_cm",
            "solar_flux_wm2",
        ):
            try:
                val = float(raw[key])
            except (TypeError, ValueError):
                reasons.append(f"ERR_NON_NUMERIC:{key}")
                val = 0.0
            if not math.isfinite(val):
                reasons.append(f"ERR_NON_FINITE:{key}")
            numeric_vals[key] = val

        if numeric_vals["elevation_m"] <= 0.0 or numeric_vals["vertical_m"] <= 0.0:
            reasons.append("ERR_NON_POSITIVE_TERRAIN")
        if not (5.0 <= numeric_vals["pitch_deg"] <= 70.0):
            reasons.append("ERR_PITCH_OUT_OF_RANGE")
        if numeric_vals["powder_depth_cm"] < 0.0 or numeric_vals["slab_density_kg_m3"] <= 0.0:
            reasons.append("ERR_SNOWPACK_PHYSICAL_BOUNDS")
        if numeric_vals["hoar_layer_cm"] < 0.0 or numeric_vals["solar_flux_wm2"] < 0.0:
            reasons.append("ERR_SNOWPACK_NEGATIVE_METRIC")

        try:
            req_tier = int(raw["required_tier"])
        except (TypeError, ValueError):
            req_tier = 4
            reasons.append("ERR_REQUIRED_TIER_INVALID")
        if not (1 <= req_tier <= 4):
            reasons.append("ERR_REQUIRED_TIER_RANGE")

        try:
            storm_dt = parse_utc_timestamp(str(raw["storm_deposited_utc"]))
            storm_iso = storm_dt.isoformat().replace("+00:00", "Z")
        except ValueError:
            storm_iso = ""
            reasons.append("ERR_INVALID_STORM_TIMESTAMP")

        if reasons:
            return None, reasons

        parsed = dict(numeric_vals)
        parsed["chute_id"] = chute_id
        parsed["name"] = name
        parsed["raw_aspect"] = str(raw["aspect"]).strip().upper()
        parsed["aspect_quadrant"] = aspect_quad
        parsed["required_tier"] = req_tier
        parsed["terrain_trap"] = terrain_trap
        parsed["storm_deposited_utc"] = storm_iso
        return parsed, []

    def prepare_batch(
        self,
        guide_raw: dict[str, Any],
        candidates_raw: list[dict[str, Any]],
        dispatch_utc: str,
    ) -> IntakeBatchReport:
        """Validate guide equipment, gate hazardous candidates, and compute affinity."""
        guide = self.parse_guide_profile(guide_raw)
        dispatch_dt = parse_utc_timestamp(dispatch_utc)
        dispatch_iso = dispatch_dt.isoformat().replace("+00:00", "Z")
        gear_ok, gear_issues = guide.gear_ready_for_steep(self.min_beacon_battery_pct)

        accepted: list[PreparedCouloir] = []
        quarantined: list[QuarantinedCandidate] = []
        seen_ids: set[str] = set()

        for idx, raw in enumerate(candidates_raw):
            fallback_id = (
                str(raw.get("chute_id", f"row-{idx}")) if isinstance(raw, dict) else f"row-{idx}"
            )
            parsed, field_errors = self._validate_candidate_fields(raw)
            if parsed is None:
                quarantined.append(
                    QuarantinedCandidate(
                        chute_id=fallback_id,
                        reason_codes=tuple(field_errors),
                        detail="Candidate telemetry failed physical/schema validation",
                    )
                )
                continue

            chute_id = parsed["chute_id"]
            if chute_id in seen_ids:
                quarantined.append(
                    QuarantinedCandidate(
                        chute_id=chute_id,
                        reason_codes=("ERR_DUPLICATE_CHUTE_ID",),
                        detail=f"Duplicate couloir identifier '{chute_id}' in batch",
                    )
                )
                continue
            seen_ids.add(chute_id)

            gate_reasons: list[str] = []
            if parsed["required_tier"] > guide.cert_tier:
                gate_reasons.append("ERR_CERT_MISMATCH")
            if parsed["pitch_deg"] > guide.max_pitch_deg:
                gate_reasons.append("ERR_PITCH_EXCEEDS_MAX")
            if parsed["vertical_m"] > guide.max_vertical_m:
                gate_reasons.append("ERR_VERTICAL_EXCEEDS_MAX")

            is_steep_or_trap = (
                parsed["pitch_deg"] >= 35.0
                or parsed["required_tier"] >= 3
                or parsed["terrain_trap"] in {"CLIFF_BAND", "CREVASSE_CONVERGENCE"}
            )
            if is_steep_or_trap and not gear_ok:
                gate_reasons.extend(gear_issues)

            if gate_reasons:
                quarantined.append(
                    QuarantinedCandidate(
                        chute_id=chute_id,
                        reason_codes=tuple(dict.fromkeys(gate_reasons)),
                        detail=(
                            f"Safety gating rejected {chute_id} for guide "
                            f"{guide.guide_id}"
                        ),
                    )
                )
                continue

            pitch_delta = abs(parsed["pitch_deg"] - guide.preferred_pitch_deg)
            pitch_match = math.exp(-0.5 * (pitch_delta / 6.0) ** 2)
            if parsed["aspect_quadrant"] in guide.preferred_aspects:
                pref_idx = guide.preferred_aspects.index(parsed["aspect_quadrant"])
                aspect_affinity = max(0.5, 1.0 - 0.15 * pref_idx)
            else:
                aspect_affinity = 0.35

            trap_base = TERRAIN_TRAP_PENALTIES[parsed["terrain_trap"]]
            party_exposure = round(trap_base * (1.0 + 0.08 * max(0, guide.party_size - 2)), 6)

            accepted.append(
                PreparedCouloir(
                    chute_id=chute_id,
                    name=parsed["name"],
                    raw_aspect=parsed["raw_aspect"],
                    aspect_quadrant=parsed["aspect_quadrant"],
                    elevation_m=parsed["elevation_m"],
                    vertical_m=parsed["vertical_m"],
                    pitch_deg=parsed["pitch_deg"],
                    required_tier=parsed["required_tier"],
                    terrain_trap=parsed["terrain_trap"],
                    trap_penalty=round(trap_base, 6),
                    powder_depth_cm=parsed["powder_depth_cm"],
                    slab_density_kg_m3=parsed["slab_density_kg_m3"],
                    wind_loading_index=parsed["wind_loading_index"],
                    hoar_layer_cm=parsed["hoar_layer_cm"],
                    solar_flux_wm2=parsed["solar_flux_wm2"],
                    storm_deposited_utc=parsed["storm_deposited_utc"],
                    pitch_match_score=round(pitch_match, 6),
                    aspect_affinity=round(aspect_affinity, 6),
                    party_exposure_factor=party_exposure,
                )
            )

        return IntakeBatchReport(
            guide_id=guide.guide_id,
            dispatch_utc=dispatch_iso,
            accepted=tuple(accepted),
            quarantined=tuple(quarantined),
            gear_warnings=tuple(gear_issues),
        )
