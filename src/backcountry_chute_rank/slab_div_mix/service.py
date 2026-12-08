"""Largest-remainder aspect quota conservation and sliding-window terrain-trap scattering."""

from __future__ import annotations

from decimal import Decimal, ROUND_FLOOR
from typing import Mapping, Sequence

from ..chute_match_ranker.contracts import RankedChuteScore
from .contracts import ASPECT_QUADRANTS, ScatteredChuteSlot, SlabMixPlan


def allocate_aspect_quotas(
    slate_size: int,
    aspect_shares: Mapping[str, Decimal | float | int | str],
) -> dict[str, int]:
    """Apportion exact integer aspect quotas via Hamilton largest-remainder method."""
    if slate_size < 0:
        raise ValueError("ERR_NEGATIVE_SLATE_SIZE")
    if slate_size == 0:
        return {q: 0 for q in ASPECT_QUADRANTS}

    weights: dict[str, Decimal] = {}
    for quadrant in ASPECT_QUADRANTS:
        raw = aspect_shares.get(quadrant, 0)
        dec = Decimal(str(raw))
        if dec < 0:
            raise ValueError(f"ERR_NEGATIVE_ASPECT_SHARE: {quadrant}")
        weights[quadrant] = dec

    total_weight = sum(weights.values())
    if total_weight <= Decimal("0"):
        raise ValueError("ERR_ZERO_ASPECT_WEIGHTS")

    exact_quotas = {
        q: (weights[q] / total_weight) * Decimal(slate_size)
        for q in ASPECT_QUADRANTS
    }
    floors = {
        q: int(exact_quotas[q].to_integral_value(rounding=ROUND_FLOOR))
        for q in ASPECT_QUADRANTS
    }
    remainders = {q: exact_quotas[q] - Decimal(floors[q]) for q in ASPECT_QUADRANTS}

    deficit = slate_size - sum(floors.values())
    order = sorted(
        ASPECT_QUADRANTS,
        key=lambda q: (-remainders[q], -weights[q], q),
    )
    for idx in range(deficit):
        floors[order[idx % len(order)]] += 1

    if sum(floors.values()) != slate_size:
        raise AssertionError("Quota conservation invariant violated")
    return floors


class SlabDivMixService:
    """Balances snowpack aspects and terrain traps across a sliding recommendation window."""

    def __init__(
        self,
        *,
        slate_size: int = 8,
        sliding_window_size: int = 3,
        max_aspect_per_window: int = 1,
        max_trap_per_window: int = 2,
        aspect_shares: Mapping[str, Decimal | float | int | str] | None = None,
    ) -> None:
        if slate_size < 0:
            raise ValueError("ERR_NEGATIVE_SLATE_SIZE")
        if sliding_window_size < 1:
            raise ValueError("ERR_WINDOW_SIZE_INVALID")
        if max_aspect_per_window < 1 or max_trap_per_window < 1:
            raise ValueError("ERR_MAX_PER_WINDOW_INVALID")

        self.slate_size = int(slate_size)
        self.sliding_window_size = int(sliding_window_size)
        self.max_aspect_per_window = int(max_aspect_per_window)
        self.max_trap_per_window = int(max_trap_per_window)
        self.aspect_shares: dict[str, Decimal | float | int | str] = dict(
            aspect_shares or {"N": "0.35", "E": "0.25", "S": "0.15", "W": "0.25"}
        )

    def update_parameters(
        self,
        *,
        slate_size: int | None = None,
        sliding_window_size: int | None = None,
        max_aspect_per_window: int | None = None,
        max_trap_per_window: int | None = None,
        aspect_shares: Mapping[str, Decimal | float | int | str] | None = None,
    ) -> None:
        if slate_size is not None:
            if slate_size < 0:
                raise ValueError("ERR_NEGATIVE_SLATE_SIZE")
            self.slate_size = int(slate_size)
        if sliding_window_size is not None:
            if sliding_window_size < 1:
                raise ValueError("ERR_WINDOW_SIZE_INVALID")
            self.sliding_window_size = int(sliding_window_size)
        if max_aspect_per_window is not None:
            if max_aspect_per_window < 1:
                raise ValueError("ERR_MAX_PER_WINDOW_INVALID")
            self.max_aspect_per_window = int(max_aspect_per_window)
        if max_trap_per_window is not None:
            if max_trap_per_window < 1:
                raise ValueError("ERR_MAX_PER_WINDOW_INVALID")
            self.max_trap_per_window = int(max_trap_per_window)
        if aspect_shares is not None:
            self.aspect_shares = dict(aspect_shares)

    def scatter(
        self,
        ranked_candidates: Sequence[RankedChuteScore],
        *,
        slate_size_override: int | None = None,
    ) -> SlabMixPlan:
        """Select and reorder couloirs with quota conservation and sliding-window diversity."""
        eligible = [c for c in ranked_candidates if c.valid and not c.ood_rejected]
        requested = self.slate_size if slate_size_override is None else int(slate_size_override)
        target_quotas = allocate_aspect_quotas(requested, self.aspect_shares)
        effective_limit = min(requested, len(eligible))

        remaining_pool = sorted(
            eligible,
            key=lambda item: (-item.rank_score, item.chute_id),
        )
        selected: list[ScatteredChuteSlot] = []
        realized: dict[str, int] = {q: 0 for q in ASPECT_QUADRANTS}
        diagnostics: list[str] = []

        if len(eligible) < requested:
            diagnostics.append(
                f"UNDER_SUPPLY:eligible={len(eligible)}<requested={requested}"
            )

        for pos in range(effective_limit):
            win_start = max(0, len(selected) - (self.sliding_window_size - 1))
            recent_window = selected[win_start:]
            recent_aspects = [slot.aspect_quadrant for slot in recent_window]
            recent_traps = [slot.terrain_trap for slot in recent_window]

            best_idx: int | None = None
            best_key: tuple[int, int, float, str] | None = None
            best_relaxed = False
            best_quota_ok = False
            best_adj_score = 0.0

            # Priority tiering:
            # Tier 0: satisfies remaining aspect quota AND sliding window constraints
            # Tier 1: satisfies sliding window constraints (backfill over exhausted quota)
            # Tier 2: satisfies remaining aspect quota (relaxes sliding window)
            # Tier 3: unconstrained fallback to preserve total count
            for idx, cand in enumerate(remaining_pool):
                asp = cand.aspect_quadrant
                trap = cand.terrain_trap
                quota_rem = target_quotas.get(asp, 0) - realized.get(asp, 0)
                quota_ok = quota_rem > 0
                asp_win_ok = recent_aspects.count(asp) < self.max_aspect_per_window
                trap_win_ok = recent_traps.count(trap) < self.max_trap_per_window
                win_ok = asp_win_ok and trap_win_ok

                if quota_ok and win_ok:
                    tier = 0
                elif win_ok:
                    tier = 1
                elif quota_ok:
                    tier = 2
                else:
                    tier = 3

                trap_repeat_penalty = 0.06 * recent_traps.count(trap)
                asp_repeat_penalty = 0.12 * recent_aspects.count(asp)
                quota_bonus = 0.08 if quota_ok else 0.0
                adj_score = cand.rank_score + quota_bonus - trap_repeat_penalty - asp_repeat_penalty

                sort_key = (tier, 0 if quota_ok else 1, -adj_score, cand.chute_id)
                if best_key is None or sort_key < best_key:
                    best_key = sort_key
                    best_idx = idx
                    best_relaxed = not win_ok
                    best_quota_ok = quota_ok
                    best_adj_score = round(adj_score, 8)

            assert best_idx is not None
            chosen = remaining_pool.pop(best_idx)
            realized[chosen.aspect_quadrant] = realized.get(chosen.aspect_quadrant, 0) + 1
            if best_relaxed:
                diagnostics.append(
                    f"WINDOW_RELAXED:pos={pos}:chute={chosen.chute_id}"
                )
            if not best_quota_ok:
                diagnostics.append(
                    f"QUOTA_BACKFILL:pos={pos}:aspect={chosen.aspect_quadrant}"
                )

            selected.append(
                ScatteredChuteSlot(
                    position=pos + 1,
                    chute_id=chosen.chute_id,
                    aspect_quadrant=chosen.aspect_quadrant,
                    terrain_trap=chosen.terrain_trap,
                    fine_rank_score=chosen.rank_score,
                    diversity_adjusted_score=best_adj_score,
                    calibrated_prob=chosen.calibrated_prob,
                    free_energy=chosen.free_energy,
                    storm_deposited_utc=chosen.storm_deposited_utc,
                    quota_bucket_satisfied=best_quota_ok,
                    window_constraint_relaxed=best_relaxed,
                )
            )

        return SlabMixPlan(
            slate_size_requested=requested,
            total_allocated_quota=sum(target_quotas.values()),
            target_quotas=target_quotas,
            realized_counts=realized,
            sliding_window_size=self.sliding_window_size,
            max_aspect_per_window=self.max_aspect_per_window,
            scattered_slots=tuple(selected),
            diagnostics=tuple(diagnostics),
        )
