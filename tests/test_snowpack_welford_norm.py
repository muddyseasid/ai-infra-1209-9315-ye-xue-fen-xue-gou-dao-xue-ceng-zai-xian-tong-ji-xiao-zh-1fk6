"""Unit tests for Welford one-pass snowpack normalization and numerical stability."""

from __future__ import annotations

import math
import statistics
import unittest

from backcountry_chute_rank.snowpack_welford_norm import (
    SNOWPACK_FEATURE_NAMES,
    SnowpackWelfordNormService,
    WelfordAccumulator,
)


def _row(
    chute_id: str,
    density: float,
    wind: float,
    pitch: float = 36.0,
    powder: float = 35.0,
    hoar: float = 1.5,
    solar: float = 220.0,
):
    return {
        "chute_id": chute_id,
        "aspect_quadrant": "N",
        "terrain_trap": "OPEN_BOWL",
        "powder_depth_cm": powder,
        "slab_density_kg_m3": density,
        "wind_loading_index": wind,
        "pitch_deg": pitch,
        "hoar_layer_cm": hoar,
        "solar_flux_wm2": solar,
        "pitch_match_score": 0.9,
        "aspect_affinity": 0.85,
        "trap_penalty": 0.05,
        "storm_deposited_utc": "2026-02-15T12:00:00Z",
    }


class TestSnowpackWelfordNorm(unittest.TestCase):
    def test_large_offset_avoids_catastrophic_cancellation(self) -> None:
        offset = 1e6
        perturbations = [0.001, 0.002, 0.003, 0.004, 0.005, 0.006]
        acc = WelfordAccumulator("slab_density_kg_m3", eps=1e-8)
        for p in perturbations:
            acc.update(offset + p)
        snap = acc.snapshot()
        expected_var = statistics.pvariance(perturbations)
        self.assertGreaterEqual(snap.variance, 0.0)
        self.assertTrue(math.isfinite(snap.std_eps))
        self.assertAlmostEqual(snap.variance, expected_var, places=10)

    def test_zero_variance_constant_feature_avoids_div_zero(self) -> None:
        samples = [
            _row("c1", density=200.0, wind=0.45),
            _row("c2", density=200.0, wind=0.45),
            _row("c3", density=200.0, wind=0.45),
        ]
        svc = SnowpackWelfordNormService(eps=1e-8)
        state = svc.fit_reference(samples)
        self.assertIn("slab_density_kg_m3", state.zero_variance_features)
        self.assertIn("wind_loading_index", state.zero_variance_features)
        vec = svc.transform_single(samples[0])
        for feat in SNOWPACK_FEATURE_NAMES:
            self.assertTrue(math.isfinite(vec.zscores[feat]))
            self.assertAlmostEqual(vec.zscores[feat], 0.0, places=9)
        self.assertIn("ZERO_VAR_GUARD:slab_density_kg_m3", vec.diagnostics)

    def test_parallel_welford_merge_matches_single_pass(self) -> None:
        values = [165.0, 180.5, 212.3, 195.2, 240.8, 177.1, 205.0]
        full = WelfordAccumulator("slab_density_kg_m3", eps=1e-8)
        left = WelfordAccumulator("slab_density_kg_m3", eps=1e-8)
        right = WelfordAccumulator("slab_density_kg_m3", eps=1e-8)
        for v in values:
            full.update(v)
        for v in values[:3]:
            left.update(v)
        for v in values[3:]:
            right.update(v)
        merged = left.merge(right).snapshot()
        full_snap = full.snapshot()
        self.assertEqual(merged.count, full_snap.count)
        self.assertAlmostEqual(merged.mean, full_snap.mean, places=12)
        self.assertAlmostEqual(merged.variance, full_snap.variance, places=12)

    def test_batch_transform_matches_single_transform_with_padding_mask(self) -> None:
        samples = [
            _row("ref-1", density=170.0, wind=0.25, powder=30.0),
            _row("ref-2", density=210.0, wind=0.45, powder=42.0),
            _row("ref-3", density=190.0, wind=0.35, powder=36.0),
        ]
        svc = SnowpackWelfordNormService()
        svc.fit_reference(samples)

        target = _row("target-a", density=205.0, wind=0.41, powder=40.0)
        pad = _row("pad-slot", density=9999.0, wind=99.0, powder=999.0)
        single_vec = svc.transform_single(target)
        batch_vecs = svc.transform_batch([pad, target, pad], valid_mask=[False, True, False])

        self.assertFalse(batch_vecs[0].valid)
        self.assertTrue(batch_vecs[1].valid)
        self.assertFalse(batch_vecs[2].valid)
        for feat in SNOWPACK_FEATURE_NAMES:
            self.assertAlmostEqual(
                single_vec.zscores[feat], batch_vecs[1].zscores[feat], places=12
            )

    def test_transform_before_fit_or_empty_samples_raises(self) -> None:
        svc = SnowpackWelfordNormService()
        with self.assertRaises(RuntimeError):
            svc.transform_single(_row("c1", density=180.0, wind=0.3))
        with self.assertRaises(ValueError):
            svc.fit_reference([])

    def test_non_finite_observation_rejected(self) -> None:
        acc = WelfordAccumulator("pitch_deg")
        with self.assertRaises(ValueError):
            acc.update(float("nan"))
        with self.assertRaises(ValueError):
            acc.update(float("inf"))


if __name__ == "__main__":
    unittest.main()
