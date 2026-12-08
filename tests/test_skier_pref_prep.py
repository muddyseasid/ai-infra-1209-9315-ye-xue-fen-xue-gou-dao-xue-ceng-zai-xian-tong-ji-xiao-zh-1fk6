"""Unit tests for alpine guide readiness and couloir candidate intake."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from backcountry_chute_rank.skier_pref_prep import (
    SkierPrefPrepService,
)


def _sample_guide(**overrides):
    base = {
        "guide_id": "guide-ifmga-101",
        "cert_tier": 3,
        "beacon_battery_pct": 85.0,
        "beacon_freq_khz": 457,
        "airbag_ready": True,
        "airbag_psi": 2800.0,
        "party_size": 3,
        "preferred_pitch_deg": 36.0,
        "max_pitch_deg": 43.0,
        "max_vertical_m": 1300.0,
        "preferred_aspects": ["N", "W", "E"],
    }
    base.update(overrides)
    return base


def _sample_candidate(**overrides):
    base = {
        "chute_id": "chute-alpha-01",
        "name": "Alpha North Couloir",
        "aspect": "NW",
        "elevation_m": 2900.0,
        "vertical_m": 720.0,
        "pitch_deg": 37.5,
        "required_tier": 3,
        "terrain_trap": "GULLY",
        "powder_depth_cm": 38.0,
        "slab_density_kg_m3": 182.0,
        "wind_loading_index": 0.29,
        "hoar_layer_cm": 1.1,
        "solar_flux_wm2": 180.0,
        "storm_deposited_utc": "2026-02-15T12:00:00Z",
    }
    base.update(overrides)
    return base


class TestSkierPrefPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SkierPrefPrepService(min_beacon_battery_pct=60.0)

    def test_valid_intake_maps_compass_quadrants_and_affinity(self) -> None:
        report = self.svc.prepare_batch(
            _sample_guide(),
            [_sample_candidate(aspect="NW"), _sample_candidate(chute_id="c2", aspect="SE")],
            "2026-02-15T20:00:00Z",
        )
        self.assertEqual(len(report.accepted), 2)
        self.assertEqual(len(report.quarantined), 0)
        self.assertEqual(report.accepted[0].aspect_quadrant, "N")
        self.assertEqual(report.accepted[1].aspect_quadrant, "S")
        self.assertGreater(report.accepted[0].aspect_affinity, report.accepted[1].aspect_affinity)

    def test_low_beacon_and_unarmed_airbag_gate_steep_couloirs(self) -> None:
        guide = _sample_guide(beacon_battery_pct=42.0, airbag_ready=False, airbag_psi=800.0)
        steep = _sample_candidate(chute_id="steep-1", pitch_deg=39.0, required_tier=3)
        mellow = _sample_candidate(
            chute_id="mellow-1",
            pitch_deg=29.0,
            required_tier=1,
            terrain_trap="OPEN_BOWL",
        )
        report = self.svc.prepare_batch(guide, [steep, mellow], "2026-02-15T20:00:00Z")
        self.assertEqual([c.chute_id for c in report.accepted], ["mellow-1"])
        self.assertEqual(len(report.quarantined), 1)
        self.assertIn("ERR_BEACON_LOW", report.quarantined[0].reason_codes)
        self.assertIn("ERR_AIRBAG_UNARMED", report.quarantined[0].reason_codes)

    def test_cert_tier_and_vertical_limits_quarantine_ineligible_lines(self) -> None:
        guide = _sample_guide(cert_tier=2, max_vertical_m=600.0)
        over_tier = _sample_candidate(chute_id="tier4", required_tier=4, vertical_m=500.0)
        over_vert = _sample_candidate(chute_id="vert900", required_tier=2, vertical_m=900.0)
        report = self.svc.prepare_batch(guide, [over_tier, over_vert], "2026-02-15T20:00:00Z")
        self.assertEqual(len(report.accepted), 0)
        codes_by_id = {q.chute_id: q.reason_codes for q in report.quarantined}
        self.assertIn("ERR_CERT_MISMATCH", codes_by_id["tier4"])
        self.assertIn("ERR_VERTICAL_EXCEEDS_MAX", codes_by_id["vert900"])

    def test_physical_bounds_and_duplicate_chute_ids_rejected(self) -> None:
        bad_pitch = _sample_candidate(chute_id="bad-p", pitch_deg=88.0)
        dup_a = _sample_candidate(chute_id="dup-1")
        dup_b = _sample_candidate(chute_id="dup-1", name="Duplicate Copy")
        report = self.svc.prepare_batch(
            _sample_guide(), [bad_pitch, dup_a, dup_b], "2026-02-15T20:00:00Z"
        )
        self.assertEqual([c.chute_id for c in report.accepted], ["dup-1"])
        q_codes = {q.chute_id: q.reason_codes for q in report.quarantined}
        self.assertIn("ERR_PITCH_OUT_OF_RANGE", q_codes["bad-p"])
        self.assertIn("ERR_DUPLICATE_CHUTE_ID", q_codes["dup-1"])

    def test_invalid_guide_profile_raises_clear_error(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.parse_guide_profile(_sample_guide(cert_tier=9))
        with self.assertRaises(ValueError):
            self.svc.parse_guide_profile(_sample_guide(preferred_pitch_deg=48.0, max_pitch_deg=40.0))

    def test_normal_sample_dataset_loads_all_twelve_couloirs(self) -> None:
        sample_path = (
            Path(__file__).resolve().parents[1] / "sample_data/couloir_candidates_normal.json"
        )
        payload = json.loads(sample_path.read_text(encoding="utf-8"))
        report = self.svc.prepare_batch(
            payload["guide_profile"], payload["candidates"], payload["dispatch_utc"]
        )
        self.assertEqual(len(report.accepted), 12)
        self.assertEqual(len(report.quarantined), 0)


if __name__ == "__main__":
    unittest.main()
