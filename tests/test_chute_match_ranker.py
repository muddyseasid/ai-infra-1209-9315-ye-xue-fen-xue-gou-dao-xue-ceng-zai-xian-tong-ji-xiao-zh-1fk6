"""Unit tests for fine ranker shifted LogSumExp/Softmax, ECE calibration, and OOD gating."""

from __future__ import annotations

import math
import unittest

from backcountry_chute_rank.chute_match_ranker import (
    ChuteMatchRankerService,
    compute_ece,
    fit_temperature_ece,
    helmholtz_free_energy,
    oracle_logsumexp_decimal,
    oracle_softmax_decimal,
    stable_logsumexp,
    stable_softmax,
)
from backcountry_chute_rank.snowpack_welford_norm import NormalizedSnowpackVector


def _vec(
    chute_id: str,
    *,
    powder_z: float = 0.8,
    density_z: float = -0.3,
    wind_z: float = -0.4,
    pitch_z: float = 0.2,
    hoar_z: float = -0.5,
    solar_z: float = -0.4,
    valid: bool = True,
) -> NormalizedSnowpackVector:
    zscores = {
        "powder_depth_cm": powder_z,
        "slab_density_kg_m3": density_z,
        "wind_loading_index": wind_z,
        "pitch_deg": pitch_z,
        "hoar_layer_cm": hoar_z,
        "solar_flux_wm2": solar_z,
    }
    l2 = math.sqrt(sum(v * v for v in zscores.values()))
    return NormalizedSnowpackVector(
        chute_id=chute_id,
        aspect_quadrant="N",
        terrain_trap="OPEN_BOWL",
        zscores=zscores,
        l2_norm=l2,
        pitch_match_score=0.92,
        aspect_affinity=0.85,
        trap_penalty=0.05,
        storm_deposited_utc="2026-02-15T12:00:00Z",
        valid=valid,
    )


class TestChuteMatchRanker(unittest.TestCase):
    def test_shifted_logsumexp_and_softmax_match_decimal_oracle_at_plus_minus_500(self) -> None:
        logits = [500.0, 498.5, -500.0, 495.2]
        lse = stable_logsumexp(logits, temperature=1.0)
        oracle_lse = float(oracle_logsumexp_decimal(logits, temperature=1.0))
        self.assertTrue(math.isfinite(lse))
        self.assertLess(abs(lse - oracle_lse), 1e-6)

        probs = stable_softmax(logits, temperature=1.2)
        oracle_probs = oracle_softmax_decimal(logits, temperature=1.2)
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        for p, op in zip(probs, oracle_probs):
            self.assertTrue(math.isfinite(p))
            self.assertLess(abs(p - op), 1e-6)

    def test_all_masked_softmax_returns_zeros_without_nan(self) -> None:
        probs = stable_softmax([120.0, -50.0, 0.0], mask=[False, False, False])
        self.assertEqual(probs, [0.0, 0.0, 0.0])

    def test_temperature_scaling_reduces_ece(self) -> None:
        samples = [
            {"logit": 4.2, "label": 1},
            {"logit": 3.5, "label": 0},
            {"logit": 2.9, "label": 1},
            {"logit": 2.6, "label": 0},
            {"logit": -3.1, "label": 0},
            {"logit": -2.7, "label": 1},
            {"logit": 1.9, "label": 1},
            {"logit": -2.1, "label": 0},
        ]
        best_t, raw_ece, cal_ece = fit_temperature_ece(
            samples, grid=(0.75, 1.0, 1.5, 2.0, 2.5, 3.0)
        )
        self.assertGreater(best_t, 1.0)
        self.assertLess(cal_ece, raw_ece)
        self.assertAlmostEqual(
            compute_ece([0.9, 0.1], [1, 0], num_bins=5), 0.1, places=9
        )

    def test_helmholtz_free_energy_rejects_ood_telemetry_spike(self) -> None:
        svc = ChuteMatchRankerService(
            config_hash="hash-v1", temperature=1.45, energy_ood_threshold=-1.25
        )
        in_dist = _vec("normal-north")
        ood_spike = _vec(
            "sensor-glitch",
            powder_z=12.0,
            density_z=18.0,
            wind_z=14.0,
            hoar_z=11.0,
            solar_z=9.0,
        )
        res = svc.score_batch([in_dist, ood_spike])
        self.assertEqual([x.chute_id for x in res.scored_items], ["normal-north"])
        self.assertEqual([x.chute_id for x in res.ood_rejected_items], ["sensor-glitch"])
        self.assertTrue(res.ood_rejected_items[0].ood_rejected)
        self.assertIsNotNone(res.ood_rejected_items[0].ood_reason)
        self.assertLess(
            helmholtz_free_energy([2.0, 1.0, -1.0], temperature=1.0), 0.0
        )

    def test_batch_invariance_single_vs_mixed_padded_batch(self) -> None:
        svc = ChuteMatchRankerService(config_hash="hash-inv", temperature=1.45)
        v1 = _vec("chute-1", powder_z=1.1, density_z=-0.5)
        v2 = _vec("chute-2", powder_z=0.4, density_z=0.2)
        pad = _vec("pad-x", valid=False)

        s1 = svc.score_single(v1)
        s2 = svc.score_single(v2)
        batch_res = svc.score_batch([pad, v1, pad, v2, pad], valid_mask=[False, True, False, True, False])

        by_id = {item.chute_id: item for item in batch_res.scored_items}
        for single_item in (s1, s2):
            batched = by_id[single_item.chute_id]
            self.assertLess(abs(single_item.raw_logit - batched.raw_logit), 1e-9)
            self.assertLess(abs(single_item.calibrated_prob - batched.calibrated_prob), 1e-9)
            self.assertLess(abs(single_item.free_energy - batched.free_energy), 1e-9)
            self.assertLess(abs(single_item.rank_score - batched.rank_score), 1e-9)

    def test_config_hash_update_invalidates_ranker_cache(self) -> None:
        svc = ChuteMatchRankerService(config_hash="hash-v1", temperature=1.4)
        v1 = _vec("chute-cache")
        first = svc.score_single(v1)
        second = svc.score_single(v1)
        self.assertEqual(first, second)
        self.assertEqual(svc.cache_stats().hits, 1)
        self.assertEqual(svc.cache_stats().misses, 1)

        changed = svc.update_policy_config(config_hash="hash-v2", temperature=2.1)
        self.assertTrue(changed)
        self.assertEqual(svc.cache_stats().cached_entries, 0)
        self.assertEqual(svc.cache_stats().invalidations, 1)
        third = svc.score_single(v1)
        self.assertNotAlmostEqual(first.calibrated_prob, third.calibrated_prob, places=4)
        self.assertEqual(svc.cache_stats().misses, 2)


if __name__ == "__main__":
    unittest.main()
