"""Half-open UTC [start, end) avalanche window gating and freshness reranking service."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Mapping, Sequence

from ..chute_policy_vault.contracts import AvalancheHazardWindow, ChutePolicySnapshot
from ..slab_div_mix.contracts import ScatteredChuteSlot
from .contracts import (
    AvalancheRerankResult,
    ExcludedHazardChute,
    FinalRankedChute,
    RerankCacheStats,
)


def to_utc_datetime(raw_ts: str) -> datetime:
    """Convert ISO-8601 timestamp with Z or explicit offset into UTC datetime."""
    text = str(raw_ts).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        raise ValueError(f"ERR_TIMESTAMP_NAIVE: {raw_ts}")
    return dt.astimezone(timezone.utc)


def is_in_half_open_utc_window(
    dispatch_ts: str | datetime,
    start_ts: str | datetime,
    end_ts: str | datetime,
) -> bool:
    """Check half-open interval membership: start_utc <= dispatch_utc < end_utc."""
    dispatch_dt = (
        dispatch_ts.astimezone(timezone.utc)
        if isinstance(dispatch_ts, datetime)
        else to_utc_datetime(dispatch_ts)
    )
    start_dt = (
        start_ts.astimezone(timezone.utc)
        if isinstance(start_ts, datetime)
        else to_utc_datetime(start_ts)
    )
    end_dt = (
        end_ts.astimezone(timezone.utc)
        if isinstance(end_ts, datetime)
        else to_utc_datetime(end_ts)
    )
    if start_dt >= end_dt:
        raise ValueError("ERR_INVALID_HALF_OPEN_INTERVAL")
    return start_dt <= dispatch_dt < end_dt


class AvalancheWinRerankService:
    """Excludes active solar-warming wet-slide windows and reranks by powder freshness."""

    def __init__(
        self,
        *,
        config_hash: str = "seed-v1",
        freshness_half_life_hours: float = 18.0,
        freshness_weight: float = 0.22,
        avalanche_windows: Sequence[AvalancheHazardWindow] = (),
        enable_cache: bool = True,
    ) -> None:
        if freshness_half_life_hours <= 0.0:
            raise ValueError("freshness_half_life_hours must be positive")
        self.config_hash = str(config_hash)
        self.freshness_half_life_hours = float(freshness_half_life_hours)
        self.freshness_weight = float(freshness_weight)
        self.avalanche_windows: tuple[AvalancheHazardWindow, ...] = tuple(avalanche_windows)
        self._cache_enabled = bool(enable_cache)
        self._window_eval_cache: dict[
            tuple[str, str, str, float], tuple[AvalancheHazardWindow | None, float, float]
        ] = {}
        self._hits = 0
        self._misses = 0
        self._invalidations = 0

    def update_policy_config(self, snapshot: ChutePolicySnapshot) -> bool:
        """Apply policy snapshot and invalidate cached window/freshness decisions."""
        changed = str(snapshot.config_hash) != self.config_hash
        self.freshness_half_life_hours = float(snapshot.freshness_half_life_hours)
        self.freshness_weight = float(snapshot.freshness_weight)
        self.avalanche_windows = tuple(snapshot.avalanche_windows)
        if changed:
            self.config_hash = str(snapshot.config_hash)
            self._window_eval_cache.clear()
            self._invalidations += 1
        return changed

    def cache_stats(self) -> RerankCacheStats:
        return RerankCacheStats(
            active_config_hash=self.config_hash,
            hits=self._hits,
            misses=self._misses,
            invalidations=self._invalidations,
            cached_entries=len(self._window_eval_cache),
        )

    def _find_matching_window(
        self,
        *,
        aspect_quadrant: str,
        elevation_m: float,
        dispatch_dt: datetime,
    ) -> AvalancheHazardWindow | None:
        for win in self.avalanche_windows:
            if aspect_quadrant not in win.aspect_quadrants:
                continue
            if not (win.min_elevation_m <= elevation_m <= win.max_elevation_m):
                continue
            if is_in_half_open_utc_window(dispatch_dt, win.start_utc, win.end_utc):
                return win
        return None

    def rerank(
        self,
        scattered_slots: Sequence[ScatteredChuteSlot],
        *,
        elevation_by_chute: Mapping[str, float],
        dispatch_utc: str,
    ) -> AvalancheRerankResult:
        """Filter couloirs inside half-open UTC avalanche windows and apply freshness decay."""
        dispatch_dt = to_utc_datetime(dispatch_utc)
        dispatch_iso = dispatch_dt.isoformat().replace("+00:00", "Z")

        surviving: list[dict[str, object]] = []
        excluded: list[ExcludedHazardChute] = []

        for slot in scattered_slots:
            elevation_m = float(elevation_by_chute.get(slot.chute_id, 2600.0))
            cache_key = (self.config_hash, slot.chute_id, dispatch_iso, round(elevation_m, 2))
            cached = (
                self._window_eval_cache.get(cache_key) if self._cache_enabled else None
            )
            if cached is not None:
                self._hits += 1
                matched_window, age_hours, freshness_score = cached
            else:
                self._misses += 1
                matched_window = self._find_matching_window(
                    aspect_quadrant=slot.aspect_quadrant,
                    elevation_m=elevation_m,
                    dispatch_dt=dispatch_dt,
                )
                storm_dt = to_utc_datetime(slot.storm_deposited_utc)
                age_hours = max(0.0, (dispatch_dt - storm_dt).total_seconds() / 3600.0)
                decay_rate = math.log(2.0) / self.freshness_half_life_hours
                freshness_score = math.exp(-age_hours * decay_rate)
                if self._cache_enabled:
                    self._window_eval_cache[cache_key] = (
                        matched_window,
                        age_hours,
                        freshness_score,
                    )

            if matched_window is not None:
                excluded.append(
                    ExcludedHazardChute(
                        chute_id=slot.chute_id,
                        aspect_quadrant=slot.aspect_quadrant,
                        elevation_m=elevation_m,
                        window_id=matched_window.window_id,
                        window_start_utc=matched_window.start_utc,
                        window_end_utc=matched_window.end_utc,
                        hazard_level=matched_window.hazard_level,
                        reason_code=matched_window.reason_code,
                    )
                )
                continue

            final_score = (
                slot.diversity_adjusted_score + self.freshness_weight * freshness_score
            )
            surviving.append(
                {
                    "slot": slot,
                    "elevation_m": elevation_m,
                    "age_hours": round(age_hours, 6),
                    "freshness_score": round(freshness_score, 8),
                    "final_score": round(final_score, 8),
                }
            )

        # Preserve aspect scatter ordering on mild tie-bands while boosting fresh snow
        surviving.sort(
            key=lambda row: (
                -float(row["final_score"]),
                int(row["slot"].position),  # type: ignore[union-attr]
                str(row["slot"].chute_id),  # type: ignore[union-attr]
            )
        )

        final_slate = tuple(
            FinalRankedChute(
                final_rank=idx + 1,
                chute_id=row["slot"].chute_id,  # type: ignore[union-attr]
                aspect_quadrant=row["slot"].aspect_quadrant,  # type: ignore[union-attr]
                terrain_trap=row["slot"].terrain_trap,  # type: ignore[union-attr]
                elevation_m=float(row["elevation_m"]),
                diversity_position=int(row["slot"].position),  # type: ignore[union-attr]
                diversity_adjusted_score=float(row["slot"].diversity_adjusted_score),  # type: ignore[union-attr]
                freshness_age_hours=float(row["age_hours"]),
                freshness_score=float(row["freshness_score"]),
                final_score=float(row["final_score"]),
                calibrated_prob=float(row["slot"].calibrated_prob),  # type: ignore[union-attr]
                free_energy=float(row["slot"].free_energy),  # type: ignore[union-attr]
            )
            for idx, row in enumerate(surviving)
        )

        return AvalancheRerankResult(
            config_hash=self.config_hash,
            dispatch_utc=dispatch_iso,
            final_slate=final_slate,
            excluded_by_window=tuple(excluded),
            cache_stats=self.cache_stats(),
        )
