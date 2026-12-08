"""Unit tests for snowpack aspect largest-remainder quotas and sliding-window diversity."""

from __future__ import annotations

import unittest
from decimal import Decimal

from backcountry_chute_rank.chute_match_ranker.contracts import RankedChuteScore
from backcountry_chute_rank.slab_div_mix import (
    SlabDivMixService,
    allocate_aspect_quotas,
)


def _ranked(
    chute_id: str,
    aspect: str,
    trap: str,
    score: float,
    *,
    ood: bool = False,
) -> RankedChuteScore:
    return RankedChuteScore(
        chute_id=chute_id,
        aspect_quadrant=aspect,
        terrain_trap=trap,
        raw_logit=score,
        class_logits=(score, 0.2, -0.5),
        calibrated_prob=min(0.99, max(0.01, score)),
        listwise_attention_weight=0.1,
        free_energy=-2.1,
        ood_rejected=ood,
        ood_reason="OOD_FREE_ENERGY_EXCEEDED" if ood else None,
        rank_score=score,
        storm_deposited_utc="2026-02-15T12:00:00Z",
        valid=True,
    )


class TestSlabDivMix(unittest.TestCase):
    def test_largest_remainder_conserves_exact_total_across_slate_sizes(self) -> None:
        shares = {"N": Decimal("0.35"), "E": Decimal("0.25"), "S": Decimal("0.15"), "W": Decimal("0.25")}
        for k in (1, 3, 7, 8, 10, 11, 17):
            quotas = allocate_aspect_quotas(k, shares)
            self.assertEqual(sum(quotas.values()), k)
            self.assertTrue(all(v >= 0 for v in quotas.values()))
        # For k=10, exact shares 3.5, 2.5, 1.5, 2.5 -> floor 3,2,1,2 (sum=8), deficit=2 -> N and E get +1
        q10 = allocate_aspect_quotas(10, shares)
        self.assertEqual(q10, {"N": 4, "E": 3, "S": 1, "W": 2})

    def test_sliding_window_prevents_adjacent_same_aspect_stacking(self) -> None:
        svc = SlabDivMixService(
            slate_size=6,
            sliding_window_size=3,
            max_aspect_per_window=1,
            max_trap_per_window=2,
            aspect_shares={"N": "0.34", "E": "0.22", "S": "0.22", "W": "0.22"},
        )
        candidates = [
            _ranked("n1", "N", "OPEN_BOWL", 0.95),
            _ranked("n2", "N", "GULLY", 0.94),
            _ranked("n3", "N", "CLIFF_BAND", 0.93),
            _ranked("e1", "E", "OPEN_BOWL", 0.80),
            _ranked("w1", "W", "GULLY", 0.79),
            _ranked("s1", "S", "OPEN_BOWL", 0.78),
        ]
        plan = svc.scatter(candidates)
        aspects = [slot.aspect_quadrant for slot in plan.scattered_slots]
        self.assertEqual(len(aspects), 6)
        # Every consecutive 3-slot window must have 3 distinct aspects before supply forces repeat
        self.assertEqual(len(set(aspects[0:3])), 3)
        self.assertEqual(len(set(aspects[1:4])), 3)

    def test_ood_rejected_items_excluded_from_mix_pool(self) -> None:
        svc = SlabDivMixService(slate_size=4)
        candidates = [
            _ranked("ood-1", "N", "OPEN_BOWL", 0.99, ood=True),
            _ranked("ok-1", "N", "OPEN_BOWL", 0.85),
            _ranked("ok-2", "E", "GULLY", 0.82),
        ]
        plan = svc.scatter(candidates)
        self.assertEqual([s.chute_id for s in plan.scattered_slots], ["ok-1", "ok-2"])
        self.assertTrue(any(d.startswith("UNDER_SUPPLY:") for d in plan.diagnostics))

    def test_under_supplied_aspect_triggers_quota_backfill_while_conserving_count(self) -> None:
        svc = SlabDivMixService(
            slate_size=4,
            sliding_window_size=2,
            max_aspect_per_window=1,
            aspect_shares={"N": "0.25", "E": "0.25", "S": "0.25", "W": "0.25"},
        )
        candidates = [
            _ranked("n1", "N", "OPEN_BOWL", 0.91),
            _ranked("n2", "N", "GULLY", 0.88),
            _ranked("e1", "E", "OPEN_BOWL", 0.85),
            _ranked("w1", "W", "CLIFF_BAND", 0.81),
        ]
        plan = svc.scatter(candidates)
        self.assertEqual(len(plan.scattered_slots), 4)
        self.assertEqual(sum(plan.realized_counts.values()), 4)
        self.assertTrue(any(d.startswith("QUOTA_BACKFILL:") for d in plan.diagnostics))

    def test_terrain_trap_scattering_prefers_diverse_trap_in_window(self) -> None:
        svc = SlabDivMixService(
            slate_size=4,
            sliding_window_size=3,
            max_aspect_per_window=2,
            max_trap_per_window=1,
            aspect_shares={"N": "0.25", "E": "0.25", "S": "0.25", "W": "0.25"},
        )
        candidates = [
            _ranked("n-gully", "N", "GULLY", 0.90),
            _ranked("e-gully", "E", "GULLY", 0.89),
            _ranked("w-bowl", "W", "OPEN_BOWL", 0.86),
            _ranked("s-cliff", "S", "CLIFF_BAND", 0.84),
        ]
        plan = svc.scatter(candidates)
        traps = [s.terrain_trap for s in plan.scattered_slots[:3]]
        self.assertEqual(len(set(traps)), 3)

    def test_invalid_quota_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            allocate_aspect_quotas(-1, {"N": "1.0"})
        with self.assertRaises(ValueError):
            allocate_aspect_quotas(5, {"N": "0", "E": "0", "S": "0", "W": "0"})


if __name__ == "__main__":
    unittest.main()
