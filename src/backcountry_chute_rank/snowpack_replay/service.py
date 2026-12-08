"""Streaming snow-condition replayer: calibration -> robust channel health -> rank -> mix -> rerank.

The replayer is intentionally streaming: frames are processed one at a time with
bounded rolling state and a cache-disabled ranker, so peak memory stays flat and
throughput scales with frame count.  It returns a :class:`ReplayReport` with
latency percentiles, RSS, performance gates, and the auditable hold trail.
"""

from __future__ import annotations

import math
import random
import resource
import time
from array import array
from collections import deque
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping, Sequence

from ..avalanche_win_rerank import AvalancheWinRerankService
from ..chute_match_ranker import ChuteMatchRankerService
from ..skier_pref_prep import SkierPrefPrepService
from ..slab_div_mix import SlabDivMixService
from ..snowpack_welford_norm import SnowpackWelfordNormService
from .channel_health import ChannelHealthTracker
from .contracts import (
    DYNAMIC_FEATURES,
    SNOW_FEATURES,
    ChannelEvent,
    FrameReplaySummary,
    HoldDecision,
    ReplayConfig,
    ReplayLatencyStats,
    ReplayReport,
)
from .hold_policy import FrameAssessment, RecommendationHoldPolicy
from .scenario import config_from_payload, frames_from_payload


def peak_rss_mb() -> float:
    """Current process peak resident set in MB (Linux ru_maxrss is KiB)."""
    try:
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except (AttributeError, ValueError):
        return 0.0


def percentile_ms(sorted_latencies: Sequence[float], percentile: float) -> float:
    if not sorted_latencies:
        return 0.0
    idx = math.ceil(percentile / 100.0 * len(sorted_latencies)) - 1
    idx = max(0, min(len(sorted_latencies) - 1, idx))
    return float(sorted_latencies[idx])


def _latency_stats(samples: array["d"]) -> ReplayLatencyStats:
    if not samples:
        return ReplayLatencyStats(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    ordered = sorted(samples)
    return ReplayLatencyStats(
        count=len(ordered),
        mean_ms=sum(ordered) / len(ordered),
        p50_ms=percentile_ms(ordered, 50),
        p95_ms=percentile_ms(ordered, 95),
        p99_ms=percentile_ms(ordered, 99),
        max_ms=ordered[-1],
    )


# ---------------------------------------------------------------------------
# Synthetic peak-replay workload generator (deterministic, stdlib only)
# ---------------------------------------------------------------------------

_FEATURE_AMPLITUDE: Mapping[str, float] = {
    "powder_depth_cm": 3.0,
    "slab_density_kg_m3": 9.0,
    "wind_loading_index": 0.05,
    "hoar_layer_cm": 0.12,
    "solar_flux_wm2": 18.0,
}

_SPIKE_MULTIPLIER: Mapping[str, float] = {
    "powder_depth_cm": 12.0,
    "slab_density_kg_m3": 18.0,
    "wind_loading_index": 22.0,
    "hoar_layer_cm": 16.0,
    "solar_flux_wm2": 7.0,
}


def _catalog_bases(candidates_payload: Mapping[str, Any] | None, limit: int) -> list[dict[str, Any]]:
    if candidates_payload and isinstance(candidates_payload.get("candidates"), list):
        rows = candidates_payload["candidates"]
    else:
        from pathlib import Path

        import json

        root = Path(__file__).resolve().parents[3]
        rows = json.loads(
            (root / "sample_data/couloir_candidates_normal.json").read_text(encoding="utf-8")
        )["candidates"]
    catalog: list[dict[str, Any]] = []
    for row in rows[: max(1, limit)]:
        features = {
            name: float(row[name])
            for name in DYNAMIC_FEATURES
            if name in row and math.isfinite(float(row[name]))
        }
        catalog.append({"chute_id": str(row["chute_id"]), "features": features})
    return catalog


def iter_synthetic_frames(
    *,
    frame_count: int = 3000,
    chute_count: int = 12,
    scenario: str = "mixed",
    seed: int = 20260215,
    candidates_payload: Mapping[str, Any] | None = None,
    interval_minutes: float = 5.0,
) -> Iterable[dict[str, Any]]:
    """Yield deterministic snow-condition frames with injected fault patterns.

    Scenarios: ``normal`` (quiet variation), ``frozen`` (one stuck hoar probe),
    ``spike`` (isolated blast spikes), ``drift`` (steep late weak-layer ramp),
    ``extreme`` (astronomic readings), ``mixed`` (all faults), ``stress``
    (dense faults + wider variation).
    """
    rng = random.Random(seed)
    catalog = _catalog_bases(candidates_payload, chute_count)
    start = datetime(2026, 2, 15, 12, 0, 0, tzinfo=timezone.utc)

    frozen_target = catalog[min(3, len(catalog) - 1)]
    drift_target = catalog[min(1, len(catalog) - 1)]
    freeze_at = max(3, int(frame_count * 0.25))
    drift_window = min(24, max(8, frame_count // 4))
    spike_prob = {
        "normal": 0.0,
        "frozen": 0.01,
        "spike": 0.05,
        "drift": 0.01,
        "extreme": 0.02,
        "mixed": 0.03,
        "stress": 0.08,
    }.get(scenario, 0.03)
    noise_scale = 1.6 if scenario == "stress" else 1.0

    for i in range(frame_count):
        ts = start + timedelta(minutes=interval_minutes * i)
        readings: dict[str, dict[str, float]] = {}
        wave_period = max(8.0, frame_count / 10.0)
        for ci, chute in enumerate(catalog):
            cid = chute["chute_id"]
            phase = rng.uniform(0.0, math.tau)
            vals: dict[str, float] = {}
            for feature, base in chute["features"].items():
                amp = _FEATURE_AMPLITUDE.get(feature, max(0.05, 0.05 * abs(base)))
                wave = math.sin(i / wave_period * math.tau + phase)
                noise = rng.uniform(-0.35, 0.35) * noise_scale
                value = base + amp * (0.6 * wave + noise)

                # Frozen probe: exact constant from freeze_at onward.
                is_frozen_channel = (
                    scenario in ("frozen", "mixed", "stress")
                    and cid == frozen_target["chute_id"]
                    and feature == "hoar_layer_cm"
                    and i >= freeze_at
                )
                if is_frozen_channel:
                    value = frozen_target["features"]["hoar_layer_cm"]

                # Slow weak-layer destabilization: a clean steep ramp in the
                # final window so rolling trend detection fires HIGH.
                if scenario in ("drift", "mixed", "stress") and (
                    cid == drift_target["chute_id"] and feature == "hoar_layer_cm"
                    and i >= frame_count - drift_window
                ):
                    ramp = (i - (frame_count - drift_window)) / max(1, drift_window - 1)
                    value = drift_target["features"]["hoar_layer_cm"] + ramp * 2.6

                # Isolated blast spikes (single-frame outliers); never on a
                # channel that is already stuck frozen.
                if (
                    not is_frozen_channel
                    and rng.random() < spike_prob
                    and feature in _SPIKE_MULTIPLIER
                ):
                    if scenario == "extreme" and rng.random() < 0.5:
                        value = rng.choice([1e308, -1e308, 1.79e308])
                    else:
                        value = base * _SPIKE_MULTIPLIER[feature] * rng.uniform(0.8, 1.2)

                vals[feature] = round(value, 6) if math.isfinite(value) else value
            readings[cid] = vals
        yield {"seq": i, "ts": ts.strftime("%Y-%m-%dT%H:%M:%SZ"), "readings": readings}


def generate_synthetic_frames(**kwargs: Any) -> list[dict[str, Any]]:
    return list(iter_synthetic_frames(**kwargs))


# ---------------------------------------------------------------------------
# Replayer
# ---------------------------------------------------------------------------


class SnowConditionReplayer:
    """Streaming calibration + health + ranking + scatter + window replay."""

    def __init__(
        self,
        norm_service: SnowpackWelfordNormService,
        *,
        prep_service: SkierPrefPrepService | None = None,
        mix_service: SlabDivMixService | None = None,
        rerank_service: AvalancheWinRerankService | None = None,
        ranker: ChuteMatchRankerService | None = None,
        config: ReplayConfig | Mapping[str, Any] | None = None,
    ) -> None:
        self.norm_service = norm_service
        self.prep_service = prep_service or SkierPrefPrepService()
        self.mix_service = mix_service or SlabDivMixService()
        self.rerank_service = rerank_service or AvalancheWinRerankService()
        self.ranker = ranker
        self.config = config if isinstance(config, ReplayConfig) else ReplayConfig.from_mapping(config)

    def _build_ranker(self, temperature: float | None) -> ChuteMatchRankerService:
        if self.ranker is not None:
            return self.ranker
        policy_weights = getattr(self.norm_service, "_policy_weights", None)
        return ChuteMatchRankerService(
            config_hash="snow-replay",
            temperature=float(temperature or 1.45),
            weights=policy_weights,
            enable_cache=False,
        )

    def run(
        self,
        frames: Iterable[Mapping[str, Any]],
        *,
        candidates_payload: Mapping[str, Any],
        scaler_state: Any = None,
        dispatch_utc: str | None = None,
        temperature: float | None = None,
        scenario_id: str = "snow-replay",
        config_overrides: Mapping[str, Any] | None = None,
    ) -> ReplayReport:
        cfg = (
            self.config
            if not config_overrides
            else ReplayConfig.from_mapping(
                {**_config_dict(self.config), **dict(config_overrides)}
            )
        )
        tracker = ChannelHealthTracker(cfg)
        policy = RecommendationHoldPolicy(cfg)
        ranker = self._build_ranker(temperature)

        guide_raw = candidates_payload.get("guide_profile") or {}
        cands_raw = list(candidates_payload.get("candidates", []))
        fallback_ts = dispatch_utc or "2026-02-15T20:00:00Z"
        intake = self.prep_service.prepare_batch(guide_raw, cands_raw, fallback_ts)
        catalog = {c.chute_id: c for c in intake.accepted}
        accepted_order = [c.chute_id for c in intake.accepted]

        latency_samples: array["d"] = array("d")
        hold_events: deque[HoldDecision] = deque(maxlen=cfg.alert_timeline_limit)
        drift_buckets: dict[tuple[str, str], dict[str, Any]] = {}
        channel_totals: dict[str, int] = {}

        frames_processed = 0
        conditions_processed = 0
        feature_observations = 0
        frames_held = 0
        frames_caution = 0
        last_summary: FrameReplaySummary | None = None
        last_assessment: FrameAssessment | None = None
        last_decision: HoldDecision | None = None
        started = time.perf_counter()

        for frame in frames:
            frame_started = time.perf_counter()
            seq = int(frame.get("seq", frames_processed))
            ts = frame.get("ts")
            ts_iso = str(ts) if ts is not None else None
            readings = frame.get("readings") or {}

            events: list[ChannelEvent] = []
            overrides: dict[str, dict[str, float]] = {}
            masked: dict[str, set[str]] = {}
            observed_channels = 0

            for cid, feature_map in readings.items():
                cid = str(cid)
                if cid not in catalog:
                    # Unknown chute (e.g. already quarantined at intake); keep
                    # counting the condition but do not score it.
                    continue
                if not isinstance(feature_map, Mapping):
                    continue
                for feature, raw_value in feature_map.items():
                    feature = str(feature)
                    if feature not in SNOW_FEATURES:
                        continue
                    observed_channels += 1
                    event = tracker.observe(
                        cid, feature, raw_value, seq=seq, timestamp_utc=ts_iso
                    )
                    events.append(event)
                    channel_totals[event.state] = channel_totals.get(event.state, 0) + 1
                    feature_observations += 1
                    if event.mask_channel:
                        masked.setdefault(cid, set()).add(feature)
                    elif feature in DYNAMIC_FEATURES:
                        overrides.setdefault(cid, {})[feature] = event.usable_value
                    if event.drift_alert:
                        bucket = drift_buckets.setdefault(
                            (cid, feature),
                            {
                                "chute_id": cid,
                                "feature": feature,
                                "max_strength": 0.0,
                                "severity": "WATCH",
                                "last_slope_per_hour": 0.0,
                                "frames": 0,
                            },
                        )
                        bucket["frames"] += 1
                        bucket["max_strength"] = max(
                            bucket["max_strength"], round(event.trend_strength, 4)
                        )
                        bucket["last_slope_per_hour"] = round(event.slope_per_hour, 6)
                        if event.drift_severity == "HIGH":
                            bucket["severity"] = "HIGH"

            # Build calibrated candidate rows with healed/filtered values.
            adjusted: list[Any] = []
            channel_active: list[frozenset[str] | None] = []
            for cid in accepted_order:
                base = catalog[cid]
                changes = overrides.get(cid, {})
                row = replace(base, **changes) if changes else base
                adjusted.append(row)
                masks = masked.get(cid)
                if masks:
                    channel_active.append(frozenset(SNOW_FEATURES) - masks)
                else:
                    channel_active.append(None)

            vectors = self.norm_service.transform_batch(adjusted, scaler_state=scaler_state)
            active_arg = channel_active if any(a is not None for a in channel_active) else None
            fine = ranker.score_batch(vectors, channel_active=active_arg)

            mix_plan = self.mix_service.scatter(fine.scored_items)
            elevation_map = {cid: catalog[cid].elevation_m for cid in accepted_order}
            frame_dispatch = ts_iso or fallback_ts
            rerank_result = self.rerank_service.rerank(
                mix_plan.scattered_slots,
                elevation_by_chute=elevation_map,
                dispatch_utc=frame_dispatch,
            )

            assessment = FrameAssessment(
                events=tuple(events),
                scored_count=len(fine.scored_items) + len(fine.ood_rejected_items),
                eligible_count=len(fine.scored_items),
                ood_count=len(fine.ood_rejected_items),
                known_channel_count=observed_channels,
                final_slate_ids=tuple(item.chute_id for item in rerank_result.final_slate),
            )
            decision = policy.evaluate(
                assessment, scope="frame", subject_id=f"{scenario_id}:frame-{seq}",
                timestamp_utc=frame_dispatch,
            )

            latency_samples.append((time.perf_counter() - frame_started) * 1000.0)
            frames_processed += 1
            conditions_processed += sum(
                1 for cid in readings if str(cid) in catalog
            )

            if decision.held:
                frames_held += 1
                hold_events.append(decision)
            elif decision.status == "RECOMMEND_WITH_CAUTION":
                frames_caution += 1
                hold_events.append(decision)

            last_assessment = assessment
            last_decision = decision
            last_summary = FrameReplaySummary(
                seq=seq,
                timestamp_utc=frame_dispatch,
                ranked_ids=tuple(item.chute_id for item in fine.scored_items),
                final_slate_ids=assessment.final_slate_ids,
                excluded_ids=tuple(item.chute_id for item in rerank_result.excluded_by_window),
                scored_count=assessment.scored_count,
                ood_ids=tuple(item.chute_id for item in fine.ood_rejected_items),
                frozen_channels=tuple(e.channel_key for e in assessment.frozen_channels),
                spike_channels=tuple(e.channel_key for e in assessment.spike_channels),
                drift_alerts=assessment.drift_alerts,
                corrupt_channels=tuple(e.channel_key for e in assessment.corrupt_channels),
                hold=decision,
                final_slate=rerank_result.final_slate,
                excluded_by_window=rerank_result.excluded_by_window,
            )

        elapsed = time.perf_counter() - started
        latency = _latency_stats(latency_samples)
        rss_mb = peak_rss_mb()

        final_decision: HoldDecision | None = None
        if last_assessment is not None:
            final_decision = policy.evaluate(
                last_assessment, scope="replay_run", subject_id=scenario_id,
                timestamp_utc=last_summary.timestamp_utc if last_summary else None,
            )
            # Ensure the run-level verdict is always in the audit trail.
            if final_decision.held or final_decision.status != "RECOMMEND":
                hold_events.append(final_decision)

        throughput_frames = frames_processed / elapsed if elapsed > 0 else 0.0
        throughput_conditions = (
            conditions_processed / elapsed if elapsed > 0 else 0.0
        )
        baseline_limits = {
            "p95_latency_ms": cfg.p95_latency_limit_ms,
            "peak_rss_mb": cfg.peak_memory_limit_mb,
            "min_throughput_conditions_per_second": cfg.min_throughput_conditions_per_sec,
        }
        violations: list[str] = []
        if frames_processed and latency.p95_ms > cfg.p95_latency_limit_ms:
            violations.append(
                f"P95 latency {latency.p95_ms:.3f}ms > previous-version cap "
                f"{cfg.p95_latency_limit_ms:.1f}ms"
            )
        if rss_mb > cfg.peak_memory_limit_mb:
            violations.append(
                f"peak RSS {rss_mb:.1f}MB > previous-version cap {cfg.peak_memory_limit_mb:.1f}MB"
            )
        if frames_processed and throughput_conditions < cfg.min_throughput_conditions_per_sec:
            violations.append(
                f"throughput {throughput_conditions:.0f} conditions/s < previous-version floor "
                f"{cfg.min_throughput_conditions_per_sec:.0f}/s"
            )

        drift_summary = tuple(drift_buckets.values())
        return ReplayReport(
            scenario_id=str(scenario_id),
            frames_processed=frames_processed,
            conditions_processed=conditions_processed,
            feature_observations=feature_observations,
            elapsed_seconds=elapsed,
            throughput_frames_per_second=throughput_frames,
            throughput_conditions_per_second=throughput_conditions,
            latency=latency,
            peak_rss_mb=rss_mb,
            config=cfg,
            gates_passed=not violations,
            gate_violations=tuple(violations),
            frames_held=frames_held,
            frames_with_caution=frames_caution,
            hold_events=tuple(hold_events),
            channel_totals=dict(channel_totals),
            drift_alert_summary=drift_summary,
            final_frame=last_summary,
            final_hold_decision=final_decision,
            baseline_limits=baseline_limits,
        )


def _config_dict(config: ReplayConfig) -> dict[str, Any]:
    return {
        "window": config.window,
        "frozen_run_length": config.frozen_run_length,
        "frozen_range_rel_tol": config.frozen_range_rel_tol,
        "spike_k": config.spike_k,
        "spike_rel_floor": config.spike_rel_floor,
        "drift_min_samples": config.drift_min_samples,
        "drift_strength_threshold": config.drift_strength_threshold,
        "drift_high_strength": config.drift_high_strength,
        "drift_min_monotonic_fraction": config.drift_min_monotonic_fraction,
        "failure_ratio_hold": config.failure_ratio_hold,
        "hold_on_high_drift": config.hold_on_high_drift,
        "z_clip": config.z_clip,
        "alert_timeline_limit": config.alert_timeline_limit,
        "p95_latency_limit_ms": config.p95_latency_limit_ms,
        "peak_memory_limit_mb": config.peak_memory_limit_mb,
        "min_throughput_conditions_per_sec": config.min_throughput_conditions_per_sec,
    }


def run_replay_payload(
    payload: Mapping[str, Any],
    candidates_payload: Mapping[str, Any],
    *,
    norm_service: SnowpackWelfordNormService,
    prep_service: SkierPrefPrepService | None = None,
    mix_service: SlabDivMixService | None = None,
    rerank_service: AvalancheWinRerankService | None = None,
    ranker: ChuteMatchRankerService | None = None,
    scaler_state: Any = None,
) -> ReplayReport:
    """Convenience entry point used by the CLI ``fault-replay`` command."""
    frames = frames_from_payload(payload)
    config = ReplayConfig.from_mapping(config_from_payload(payload))
    replayer = SnowConditionReplayer(
        norm_service,
        prep_service=prep_service,
        mix_service=mix_service,
        rerank_service=rerank_service,
        ranker=ranker,
        config=config,
    )
    return replayer.run(
        frames,
        candidates_payload=candidates_payload,
        scaler_state=scaler_state,
        dispatch_utc=str(payload.get("dispatch_utc") or "2026-02-15T20:00:00Z"),
        scenario_id=str(payload.get("scenario_id") or payload.get("benchmark_id") or "fault-replay"),
    )
