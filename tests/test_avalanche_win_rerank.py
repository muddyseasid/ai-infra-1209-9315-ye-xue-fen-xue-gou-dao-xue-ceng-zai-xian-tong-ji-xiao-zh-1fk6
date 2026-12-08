"""Unit tests for half-open UTC avalanche hazard windows and freshness reranking."""

from __future__ import annotations

import unittest

from backcountry_chute_rank.avalanche_win_rerank import (
    AvalancheWinRerankService,
    is_in_half_open_utc_window,
)
from backcountry_chute_rank.chute_policy_vault.contracts import (
    AvalancheHazardWindow,
    ChutePolicySnapshot,
)
from backcountry_chute_rank.slab_div_mix.contracts import ScatteredChuteSlot


def _slot(
    chute_id: str,
    aspect: str,
    *,
    pos: int = 1,
    score: float = 0.80,
    storm_ts: str = "2026-02-15T12:00:00Z",
) -> ScatteredChuteSlot:
    return ScatteredChuteSlot(
        position=pos,
        chute_id=chute_id,
        aspect_quadrant=aspect,
        terrain_trap="GULLY",
        fine_rank_score=score,
        diversity_adjusted_score=score,
        calibrated_prob=0.82,
        free_energy=-2.3,
        storm_deposited_utc=storm_ts,
        quota_bucket_satisfied=True,
    )


def _window(
    wid: str = "wet-south-pm",
    aspects: tuple[str, ...] = ("S", "E"),
    start: str = "2026-02-15T19:00:00Z",
    end: str = "2026-02-15T23:00:00Z",
) -> AvalancheHazardWindow:
    return AvalancheHazardWindow(
        window_id=wid,
        aspect_quadrants=aspects,
        min_elevation_m=1800.0,
        max_elevation_m=3200.0,
        start_utc=start,
        end_utc=end,
        hazard_level="HIGH",
        reason_code="WET_SLIDE_SOLAR_WARMING",
    )


class TestAvalancheWinRerank(unittest.TestCase):
    def test_half_open_utc_interval_includes_start_and_excludes_end(self) -> None:
        start = "2026-02-15T19:00:00Z"
        end = "2026-02-15T23:00:00Z"
        self.assertTrue(is_in_half_open_utc_window("2026-02-15T19:00:00Z", start, end))
        self.assertTrue(is_in_half_open_utc_window("2026-02-15T22:59:59Z", start, end))
        self.assertFalse(is_in_half_open_utc_window("2026-02-15T23:00:00Z", start, end))
        self.assertFalse(is_in_half_open_utc_window("2026-02-15T18:59:59Z", start, end))

    def test_adjacent_windows_and_mixed_timezone_offsets_no_overlap_no_gap(self) -> None:
        w1_start, w1_end = "2026-02-15T19:00:00Z", "2026-02-15T21:00:00Z"
        w2_start, w2_end = "2026-02-15T21:00:00Z", "2026-02-15T23:00:00Z"
        # 21:00:00Z is equivalent to 14:00:00-07:00
        boundary_mst = "2026-02-15T14:00:00-07:00"
        self.assertFalse(is_in_half_open_utc_window(boundary_mst, w1_start, w1_end))
        self.assertTrue(is_in_half_open_utc_window(boundary_mst, w2_start, w2_end))

    def test_rerank_excludes_south_in_active_window_and_allows_north_or_low_elev(self) -> None:
        svc = AvalancheWinRerankService(
            config_hash="h1",
            avalanche_windows=[_window()],
        )
        slots = [
            _slot("south-high", "S", pos=1, score=0.90),
            _slot("south-low", "S", pos=2, score=0.70),
            _slot("north-high", "N", pos=3, score=0.85),
        ]
        res = svc.rerank(
            slots,
            elevation_by_chute={"south-high": 2800.0, "south-low": 1650.0, "north-high": 2900.0},
            dispatch_utc="2026-02-15T19:00:00Z",
        )
        self.assertEqual([x.chute_id for x in res.excluded_by_window], ["south-high"])
        self.assertEqual([x.chute_id for x in res.final_slate], ["north-high", "south-low"])

    def test_freshness_decay_boosts_recently_deposited_powder(self) -> None:
        svc = AvalancheWinRerankService(
            config_hash="h1",
            freshness_half_life_hours=6.0,
            freshness_weight=0.35,
            avalanche_windows=[],
        )
        stale_line = _slot(
            "old-storm", "N", pos=1, score=0.82, storm_ts="2026-02-14T20:00:00Z"
        )
        fresh_line = _slot(
            "fresh-storm", "N", pos=2, score=0.80, storm_ts="2026-02-15T19:30:00Z"
        )
        res = svc.rerank(
            [stale_line, fresh_line],
            elevation_by_chute={"old-storm": 2700.0, "fresh-storm": 2700.0},
            dispatch_utc="2026-02-15T20:00:00Z",
        )
        self.assertEqual([x.chute_id for x in res.final_slate], ["fresh-storm", "old-storm"])

    def test_config_hash_rotation_invalidates_rerank_cache(self) -> None:
        svc = AvalancheWinRerankService(config_hash="hash-v1", avalanche_windows=[_window()])
        slots = [_slot("south-1", "S")]
        svc.rerank(slots, elevation_by_chute={"south-1": 2600.0}, dispatch_utc="2026-02-15T20:00:00Z")
        svc.rerank(slots, elevation_by_chute={"south-1": 2600.0}, dispatch_utc="2026-02-15T20:00:00Z")
        self.assertEqual(svc.cache_stats().hits, 1)

        snap = ChutePolicySnapshot(
            policy_id="alpine",
            version=2,
            config_hash="hash-v2",
            effective_from_utc="2026-01-01T00:00:00Z",
            slate_size=8,
            sliding_window_size=3,
            max_aspect_per_window=1,
            max_trap_per_window=2,
            aspect_quotas={"N": "0.35", "E": "0.25", "S": "0.15", "W": "0.25"},
            temperature=1.45,
            energy_ood_threshold=-1.25,
            zscore_norm_ood_limit=6.5,
            freshness_half_life_hours=18.0,
            freshness_weight=0.22,
            min_beacon_battery_pct=60.0,
            scoring_weights={"powder_depth_z": 0.42},
            avalanche_windows=(),
        )
        self.assertTrue(svc.update_policy_config(snap))
        self.assertEqual(svc.cache_stats().invalidations, 1)
        self.assertEqual(svc.cache_stats().cached_entries, 0)
        res2 = svc.rerank(slots, elevation_by_chute={"south-1": 2600.0}, dispatch_utc="2026-02-15T20:00:00Z")
        self.assertEqual([x.chute_id for x in res2.final_slate], ["south-1"])

    def test_invalid_interval_order_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            is_in_half_open_utc_window(
                "2026-02-15T20:00:00Z",
                "2026-02-15T22:00:00Z",
                "2026-02-15T21:00:00Z",
            )


if __name__ == "__main__":
    unittest.main()
