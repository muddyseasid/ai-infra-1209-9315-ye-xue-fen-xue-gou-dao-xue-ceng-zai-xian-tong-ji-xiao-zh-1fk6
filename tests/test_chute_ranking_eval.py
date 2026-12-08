"""Unit tests for offline NDCG@k, ILD@k, safety-window precision, and ECE eval."""

from __future__ import annotations

import unittest

from backcountry_chute_rank.avalanche_win_rerank.contracts import (
    AvalancheRerankResult,
    ExcludedHazardChute,
    FinalRankedChute,
)
from backcountry_chute_rank.chute_match_ranker.contracts import RankedChuteScore
from backcountry_chute_rank.chute_ranking_eval import (
    ChuteRankingEvalService,
    compute_ild_at_k,
    compute_ndcg_at_k,
    compute_safety_window_precision,
)


def _final(
    rank: int, chute_id: str, aspect: str, trap: str, elev: float
) -> FinalRankedChute:
    return FinalRankedChute(
        final_rank=rank,
        chute_id=chute_id,
        aspect_quadrant=aspect,
        terrain_trap=trap,
        elevation_m=elev,
        diversity_position=rank,
        diversity_adjusted_score=0.9 - 0.05 * rank,
        freshness_age_hours=2.0,
        freshness_score=0.92,
        final_score=1.0 - 0.05 * rank,
        calibrated_prob=0.85,
        free_energy=-2.1,
    )


class TestChuteRankingEval(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ChuteRankingEvalService()

    def test_ndcg_perfect_ordering_equals_one(self) -> None:
        ndcg, empty, status = compute_ndcg_at_k(
            ["c1", "c2", "c3"],
            {"c1": 3, "c2": 2, "c3": 1},
            k=3,
        )
        self.assertFalse(empty)
        self.assertEqual(status, "OK")
        self.assertAlmostEqual(ndcg, 1.0, places=6)

    def test_ndcg_empty_relevant_labels_does_not_divide_by_zero(self) -> None:
        ndcg, empty, status = compute_ndcg_at_k(
            ["c1", "c2"],
            {"c1": 0, "c2": 0},
            k=2,
        )
        self.assertTrue(empty)
        self.assertEqual(ndcg, 0.0)
        self.assertEqual(status, "EMPTY_RELEVANT_LABELS")

    def test_ild_rewards_aspect_and_trap_diversity(self) -> None:
        diverse = [
            _final(1, "n1", "N", "OPEN_BOWL", 2900.0),
            _final(2, "e1", "E", "GULLY", 2500.0),
            _final(3, "w1", "W", "CLIFF_BAND", 3100.0),
        ]
        homogeneous = [
            _final(1, "n1", "N", "OPEN_BOWL", 2900.0),
            _final(2, "n2", "N", "OPEN_BOWL", 2900.0),
            _final(3, "n3", "N", "OPEN_BOWL", 2900.0),
        ]
        self.assertGreater(compute_ild_at_k(diverse, k=3), compute_ild_at_k(homogeneous, k=3))
        self.assertEqual(compute_ild_at_k(homogeneous, k=3), 0.0)

    def test_safety_window_precision_verifies_hazard_exclusion(self) -> None:
        slate = [_final(1, "n1", "N", "OPEN_BOWL", 2900.0)]
        self.assertAlmostEqual(
            compute_safety_window_precision(slate, ["s1", "e1"], ["s1", "e1"]),
            1.0,
        )
        self.assertAlmostEqual(
            compute_safety_window_precision(
                [_final(1, "s1", "S", "GULLY", 2800.0)], [], ["s1", "e1"]
            ),
            0.0,
        )

    def test_benchmark_aggregation_separates_empty_queries_and_tracks_calibration(self) -> None:
        res_ok = AvalancheRerankResult(
            config_hash="cfg-1",
            dispatch_utc="2026-02-15T20:00:00Z",
            final_slate=(
                _final(1, "n1", "N", "OPEN_BOWL", 2950.0),
                _final(2, "w1", "W", "CLIFF_BAND", 3040.0),
                _final(3, "e1", "E", "GULLY", 2740.0),
            ),
            excluded_by_window=(
                ExcludedHazardChute(
                    chute_id="s1",
                    aspect_quadrant="S",
                    elevation_m=2890.0,
                    window_id="wet-s",
                    window_start_utc="2026-02-15T19:00:00Z",
                    window_end_utc="2026-02-15T23:00:00Z",
                    hazard_level="HIGH",
                    reason_code="WET_SLIDE_SOLAR_WARMING",
                ),
            ),
        )
        report = self.svc.evaluate_benchmark(
            benchmark_id="test-bench",
            config_hash="cfg-1",
            temperature=2.0,
            k=3,
            query_runs=[
                {
                    "query_id": "q-normal",
                    "rerank_result": res_ok,
                    "relevance_labels": {"n1": 3, "w1": 2, "e1": 1},
                    "hazard_ground_truth": ["s1"],
                    "calibration_samples": [
                        {"logit": 3.5, "label": 1},
                        {"logit": 2.9, "label": 0},
                        {"logit": -2.5, "label": 0},
                    ],
                },
                {
                    "query_id": "q-empty",
                    "rerank_result": res_ok,
                    "relevance_labels": {"n1": 0},
                    "hazard_ground_truth": ["s1"],
                },
            ],
        )
        self.assertEqual(report.query_count, 2)
        self.assertEqual(report.empty_relevant_queries, 1)
        self.assertAlmostEqual(report.mean_ndcg_non_empty, 1.0, places=6)
        self.assertAlmostEqual(report.mean_safety_window_precision, 1.0, places=6)
        self.assertLess(report.mean_calibrated_ece, report.mean_raw_ece)

    def test_batch_invariance_diff_computed_accurately(self) -> None:
        s1 = RankedChuteScore(
            chute_id="c1",
            aspect_quadrant="N",
            terrain_trap="OPEN_BOWL",
            raw_logit=1.2,
            class_logits=(1.2, 0.5, -0.3),
            calibrated_prob=0.72,
            listwise_attention_weight=0.5,
            free_energy=-2.2,
            ood_rejected=False,
            ood_reason=None,
            rank_score=0.81,
            storm_deposited_utc="2026-02-15T12:00:00Z",
        )
        res = AvalancheRerankResult(
            config_hash="cfg-1",
            dispatch_utc="2026-02-15T20:00:00Z",
            final_slate=(_final(1, "c1", "N", "OPEN_BOWL", 2900.0),),
        )
        report = self.svc.evaluate_benchmark(
            benchmark_id="inv-check",
            config_hash="cfg-1",
            query_runs=[
                {
                    "query_id": "q1",
                    "rerank_result": res,
                    "relevance_labels": {"c1": 2},
                    "hazard_ground_truth": [],
                }
            ],
            single_scores=[s1],
            batch_scores=[s1],
        )
        self.assertEqual(report.batch_invariance_max_diff, 0.0)


if __name__ == "__main__":
    unittest.main()
