"""Tests for streaming snow-condition replay, channel health, hold policy, and eval reporting."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from backcountry_chute_rank.chute_match_ranker import ChuteMatchRankerService
from backcountry_chute_rank.pipeline import BackcountryChutePipeline
from backcountry_chute_rank.snowpack_replay import (
    HOLD_WEAK_LAYER_DRIFT,
    HOLD_NO_SCORABLE_CHUTES,
    ChannelHealthTracker,
    FrameAssessment,
    RecommendationHoldPolicy,
    ReplayConfig,
    SnowConditionReplayer,
    frames_from_payload,
    iter_synthetic_frames,
    run_peak_replay,
)
from backcountry_chute_rank.snowpack_replay.contracts import (
    REASON_FROZEN_CHANNEL,
    REASON_SPIKE_FILTERED,
)
from backcountry_chute_rank.snowpack_welford_norm import (
    SNOWPACK_FEATURE_NAMES,
    SnowpackWelfordNormService,
)
from backcountry_chute_rank.snowpack_welford_norm.contracts import NormalizedSnowpackVector

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _vec(chute_id: str, z: dict[str, float], **over) -> NormalizedSnowpackVector:
    zscores = {name: float(z.get(name, 0.0)) for name in SNOWPACK_FEATURE_NAMES}
    l2 = math.sqrt(sum(v * v for v in zscores.values()))
    return NormalizedSnowpackVector(
        chute_id=chute_id,
        aspect_quadrant=over.get("aspect_quadrant", "N"),
        terrain_trap=over.get("terrain_trap", "OPEN_BOWL"),
        zscores=zscores,
        l2_norm=l2,
        pitch_match_score=0.9,
        aspect_affinity=0.85,
        trap_penalty=0.05,
        storm_deposited_utc="2026-02-15T12:00:00Z",
        valid=True,
    )


def _guide() -> dict:
    return {
        "guide_id": "guide-test-01",
        "cert_tier": 4,
        "beacon_battery_pct": 90.0,
        "beacon_freq_khz": 457,
        "airbag_ready": True,
        "airbag_psi": 2900.0,
        "party_size": 3,
        "preferred_pitch_deg": 36.0,
        "max_pitch_deg": 45.0,
        "max_vertical_m": 1600.0,
        "preferred_aspects": ["N", "W", "E"],
    }


def _candidate(cid: str, **over) -> dict:
    base = {
        "chute_id": cid,
        "name": f"Test {cid}",
        "aspect": "N",
        "elevation_m": 2900,
        "vertical_m": 700,
        "pitch_deg": 37.0,
        "required_tier": 3,
        "terrain_trap": "OPEN_BOWL",
        "powder_depth_cm": 38.0,
        "slab_density_kg_m3": 190.0,
        "wind_loading_index": 0.32,
        "hoar_layer_cm": 1.4,
        "solar_flux_wm2": 220.0,
        "storm_deposited_utc": "2026-02-15T11:00:00Z",
    }
    base.update(over)
    return base


def _candidates_payload(chutes: list[dict] | None = None) -> dict:
    return {
        "request_id": "replay-test",
        "dispatch_utc": "2026-02-15T20:00:00Z",
        "guide_profile": _guide(),
        "candidates": chutes or [_candidate("chute-a"), _candidate("chute-b", aspect="W")],
    }


def _ts(seq: int, start_minutes: int = 12 * 60, step: int = 5) -> str:
    total = start_minutes + seq * step
    return f"2026-02-15T{total // 60:02d}:{total % 60:02d}:00Z"


class TestChannelHealth(unittest.TestCase):
    def test_frozen_channel_detected_after_constant_run(self) -> None:
        tracker = ChannelHealthTracker(ReplayConfig(frozen_run_length=4))
        events = []
        for i in range(6):
            events.append(
                tracker.observe(
                    "c1", "hoar_layer_cm", 2.0, seq=i, timestamp_utc=_ts(i)
                )
            )
        self.assertFalse(events[2].frozen)
        self.assertTrue(events[-1].frozen)
        self.assertEqual(events[-1].state, "FROZEN")
        self.assertTrue(events[-1].mask_channel)
        self.assertIn(REASON_FROZEN_CHANNEL, events[-1].reason_codes)

    def test_isolated_spike_is_winsorized_not_poisoning(self) -> None:
        tracker = ChannelHealthTracker(ReplayConfig())
        values = [0.30, 0.31, 0.29, 0.32, 0.30, 0.31, 0.30, 0.31]
        events = [
            tracker.observe("c1", "wind_loading_index", v, seq=i, timestamp_utc=_ts(i))
            for i, v in enumerate(values)
        ]
        spike = tracker.observe(
            "c1", "wind_loading_index", 9.5, seq=len(values), timestamp_utc=_ts(len(values))
        )
        self.assertTrue(spike.spike)
        self.assertEqual(spike.state, "SPIKE_FILTERED")
        self.assertIn(REASON_SPIKE_FILTERED, spike.reason_codes)
        self.assertTrue(math.isfinite(spike.usable_value))
        self.assertLess(abs(spike.usable_value), 2.0)
        self.assertFalse(spike.mask_channel)
        # The following normal reading is healthy again.
        after = tracker.observe(
            "c1", "wind_loading_index", 0.31, seq=len(values) + 1,
            timestamp_utc=_ts(len(values) + 1),
        )
        self.assertEqual(after.state, "OK")
        self.assertFalse(after.spike)

    def test_slow_hoar_ramp_triggers_high_drift_but_no_spike(self) -> None:
        tracker = ChannelHealthTracker(ReplayConfig())
        alerts = []
        for i in range(24):
            if i < 8:
                value = 1.1
            else:
                r = (i - 8) / 15.0
                value = 1.1 + 2.4 * r  # clean monotone slow destabilization
            event = tracker.observe(
                "c-drift", "hoar_layer_cm", round(value, 4), seq=i, timestamp_utc=_ts(i)
            )
            if event.drift_alert:
                alerts.append(event)
        self.assertTrue(alerts, "slow ramp should produce drift alerts")
        last = alerts[-1]
        self.assertEqual(last.drift_severity, "HIGH")
        self.assertGreaterEqual(last.trend_strength, 2.4)
        self.assertFalse(last.spike)

    def test_non_finite_reading_masks_channel(self) -> None:
        tracker = ChannelHealthTracker()
        event = tracker.observe(
            "c1", "solar_flux_wm2", float("nan"), seq=0, timestamp_utc=_ts(0)
        )
        self.assertEqual(event.state, "CORRUPT")
        self.assertTrue(event.mask_channel)
        self.assertEqual(tracker.corrupt_events, 1)


class TestFrozenChannelScoring(unittest.TestCase):
    """Clause: a frozen probe must not silence the other readings' changes."""

    def setUp(self) -> None:
        self.svc = ChuteMatchRankerService(config_hash="t", enable_cache=False)
        self.all_channels = frozenset(SNOWPACK_FEATURE_NAMES)
        self.active_without_hoar = frozenset(
            name for name in SNOWPACK_FEATURE_NAMES if name != "hoar_layer_cm"
        )

    def test_varying_other_channel_still_changes_masked_score(self) -> None:
        low = _vec("c-frozen", {"powder_depth_cm": 0.5, "hoar_layer_cm": 6.0})
        high = _vec("c-frozen", {"powder_depth_cm": 2.5, "hoar_layer_cm": 6.0})
        s_low = self.svc.score_single(low, active_features=self.active_without_hoar)
        s_high = self.svc.score_single(high, active_features=self.active_without_hoar)
        self.assertTrue(math.isfinite(s_low.rank_score))
        self.assertGreater(s_high.rank_score, s_low.rank_score)
        # The frozen hoar value itself is neutralized by the mask.
        frozen_high = self.svc.score_single(
            _vec("c-frozen", {"powder_depth_cm": 1.0, "hoar_layer_cm": 9.0}),
            active_features=self.active_without_hoar,
        )
        hoar_zero = self.svc.score_single(
            _vec("c-frozen", {"powder_depth_cm": 1.0, "hoar_layer_cm": 0.0}),
            active_features=self.active_without_hoar,
        )
        self.assertAlmostEqual(frozen_high.raw_logit, hoar_zero.raw_logit, places=9)

    def test_batch_with_inf_and_nan_extremes_keeps_normal_chute(self) -> None:
        normal = _vec("c-normal", {"powder_depth_cm": 0.8, "wind_loading_index": -0.4})
        inf_vec = _vec("c-inf", {name: float("inf") for name in SNOWPACK_FEATURE_NAMES})
        nan_vec = _vec("c-nan", {name: float("nan") for name in SNOWPACK_FEATURE_NAMES})
        huge = _vec("c-huge", {name: 1e308 for name in SNOWPACK_FEATURE_NAMES})
        result = self.svc.score_batch([inf_vec, nan_vec, huge, normal])
        scored_ids = [item.chute_id for item in result.scored_items]
        ood_ids = {item.chute_id: item.ood_reason for item in result.ood_rejected_items}
        self.assertIn("c-normal", scored_ids)
        self.assertNotIn("c-normal", ood_ids)
        for bad in ("c-inf", "c-nan", "c-huge"):
            self.assertIn(bad, ood_ids)
            self.assertTrue(ood_ids[bad])
        for item in result.scored_items + result.ood_rejected_items:
            self.assertTrue(math.isfinite(item.raw_logit))
            self.assertTrue(math.isfinite(item.rank_score))
            self.assertTrue(math.isfinite(item.free_energy))


class TestReplayerHoldDecisions(unittest.TestCase):
    def _norm_service(self) -> SnowpackWelfordNormService:
        svc = SnowpackWelfordNormService(basin_id="test")
        svc.fit_reference(
            [
                {"powder_depth_cm": 36, "slab_density_kg_m3": 190, "wind_loading_index": 0.32,
                 "pitch_deg": 36, "hoar_layer_cm": 1.4, "solar_flux_wm2": 220},
                {"powder_depth_cm": 40, "slab_density_kg_m3": 210, "wind_loading_index": 0.42,
                 "pitch_deg": 38, "hoar_layer_cm": 2.0, "solar_flux_wm2": 260},
                {"powder_depth_cm": 32, "slab_density_kg_m3": 175, "wind_loading_index": 0.26,
                 "pitch_deg": 34, "hoar_layer_cm": 1.0, "solar_flux_wm2": 180},
            ]
        )
        return svc

    def test_frozen_only_yields_caution_not_hold_and_chute_kept(self) -> None:
        payload = _candidates_payload([_candidate("c-frozen")])
        frames = []
        for i in range(12):
            frames.append(
                {
                    "seq": i,
                    "ts": _ts(i),
                    "readings": {
                        "c-frozen": {
                            "powder_depth_cm": round(38.0 + i * 0.8, 3),  # live channel
                            "slab_density_kg_m3": round(190.0 + 6.0 * math.sin(i / 2.0), 2),
                            "wind_loading_index": round(0.32 + 0.04 * math.sin(i / 1.7), 4),
                            "hoar_layer_cm": 1.5,  # exact constant -> frozen probe
                            "solar_flux_wm2": round(220.0 + 25.0 * math.sin(i / 2.3), 1),
                        }
                    },
                }
            )
        replayer = SnowConditionReplayer(
            self._norm_service(),
            config=ReplayConfig(frozen_run_length=4, alert_timeline_limit=50),
        )
        report = replayer.run(frames, candidates_payload=payload, scenario_id="frozen-only")
        decision = report.final_hold_decision
        self.assertIsNotNone(decision)
        self.assertFalse(decision.held)
        self.assertEqual(decision.status, "RECOMMEND_WITH_CAUTION")
        self.assertIn(REASON_FROZEN_CHANNEL, decision.reason_codes)
        self.assertIn("c-frozen", report.final_frame.ranked_ids)
        self.assertIn("c-frozen:hoar_layer_cm", report.final_frame.frozen_channels)
        # Report is plain JSON-serializable with Chinese reasons.
        encoded = json.dumps(report.to_dict(), ensure_ascii=False)
        self.assertIn("冻住通道", encoded)

    def test_drift_ramp_and_spike_scenario_holds_with_reasons(self) -> None:
        payload = _candidates_payload(
            [
                _candidate("c-drift", aspect="N", hoar_layer_cm=1.1),
                _candidate("c-spike", aspect="E", wind_loading_index=0.4),
            ]
        )
        frames = []
        for i in range(24):
            if i < 8:
                hoar = 1.1
            else:
                r = (i - 8) / 15.0
                hoar = 1.1 + 2.4 * r
            spike_wind = 9.0 if i == 5 else 0.4
            frames.append(
                {
                    "seq": i,
                    "ts": _ts(i, step=5),
                    "readings": {
                        "c-drift": {
                            "powder_depth_cm": 40.0,
                            "slab_density_kg_m3": 190.0 + i * 1.5,
                            "wind_loading_index": 0.32 + i * 0.004,
                            "hoar_layer_cm": round(hoar, 4),
                            "solar_flux_wm2": 220.0,
                        },
                        "c-spike": {
                            "powder_depth_cm": 35.0,
                            "slab_density_kg_m3": 200.0,
                            "wind_loading_index": spike_wind,
                            "hoar_layer_cm": 1.5,
                            "solar_flux_wm2": 240.0,
                        },
                    },
                }
            )
        replayer = SnowConditionReplayer(
            self._norm_service(),
            config=ReplayConfig(
                p95_latency_limit_ms=1000.0,
                peak_memory_limit_mb=512.0,
                min_throughput_conditions_per_sec=1.0,
            ),
        )
        report = replayer.run(frames, candidates_payload=payload, scenario_id="drift-spike")
        d = report.to_dict()
        decision = report.final_hold_decision
        self.assertTrue(decision.held)
        self.assertEqual(decision.status, "HOLD")
        self.assertIn(HOLD_WEAK_LAYER_DRIFT, decision.reason_codes)
        self.assertTrue(decision.reasons)
        self.assertIn("弱层", "".join(decision.reasons))
        # Spike was filtered (not a crash / not an OOD seal).
        self.assertGreaterEqual(d["channel_totals"].get("SPIKE_FILTERED", 0), 1)
        # The spike chute is still present in the final ranked list at the end
        # (its last-frame readings are normal).
        self.assertIn("c-spike", report.final_frame.ranked_ids)
        # Audit trail contains a spike caution decision somewhere.
        codes_seen = {code for event in report.hold_events for code in event.reason_codes}
        self.assertIn(REASON_SPIKE_FILTERED, codes_seen)
        # Performance gates are comfortable for this tiny workload.
        self.assertTrue(report.gates_passed, report.gate_violations)

    def test_no_scorable_chutes_holds(self) -> None:
        policy = RecommendationHoldPolicy(ReplayConfig())
        decision = policy.evaluate(
            FrameAssessment(events=(), scored_count=0, eligible_count=0, ood_count=0),
            scope="query",
            subject_id="q-dead",
        )
        self.assertTrue(decision.held)
        self.assertIn(HOLD_NO_SCORABLE_CHUTES, decision.reason_codes)
        self.assertTrue(decision.reasons)


class TestPeakBenchmark(unittest.TestCase):
    def test_synthetic_peak_run_reports_metrics_and_passes_default_gates(self) -> None:
        report = run_peak_replay(
            frame_count=300,
            chute_count=12,
            scenario="mixed",
            seed=11,
            config=ReplayConfig(
                p95_latency_limit_ms=200.0,
                peak_memory_limit_mb=512.0,
                min_throughput_conditions_per_sec=100.0,
            ),
        )
        d = report.to_dict()
        self.assertEqual(d["frames_processed"], 300)
        self.assertEqual(d["conditions_processed"], 300 * 12)
        self.assertGreater(d["throughput_conditions_per_second"], 1000.0)
        self.assertGreater(d["latency_ms"]["p95_ms"], 0.0)
        self.assertGreater(d["peak_rss_mb"], 0.0)
        self.assertTrue(d["gates_passed"], d["gate_violations"])
        self.assertIn("p95_latency_ms", d["baseline_limits"])

    def test_default_baseline_gate_constants_are_generous(self) -> None:
        cfg = ReplayConfig()
        self.assertGreaterEqual(cfg.p95_latency_limit_ms, 50.0)
        self.assertGreaterEqual(cfg.peak_memory_limit_mb, 256.0)
        self.assertLessEqual(cfg.min_throughput_conditions_per_sec, 5000.0)

    def test_tight_gate_limits_are_enforced(self) -> None:
        report = run_peak_replay(
            frame_count=40,
            chute_count=4,
            scenario="normal",
            config=ReplayConfig(p95_latency_limit_ms=0.0001, peak_memory_limit_mb=1.0),
        )
        self.assertFalse(report.gates_passed)
        joined = " ".join(report.gate_violations)
        self.assertIn("P95", joined)
        self.assertIn("RSS", joined)

    def test_synthetic_generator_is_deterministic(self) -> None:
        a = list(iter_synthetic_frames(frame_count=10, chute_count=3, scenario="drift", seed=5))
        b = list(iter_synthetic_frames(frame_count=10, chute_count=3, scenario="drift", seed=5))
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))


class TestScenarioLoader(unittest.TestCase):
    def test_loads_list_frames_and_column_series(self) -> None:
        payload = {
            "frames": [
                {"ts": "2026-02-15T12:00:00Z", "readings": {"c1": {"hoar_layer_cm": 1.0}}},
                {"timestamp": "2026-02-15T12:05:00Z", "values": {"c1": {"hoar_layer_cm": 1.2}}},
            ]
        }
        frames = frames_from_payload(payload)
        self.assertEqual(len(frames), 2)
        self.assertAlmostEqual(frames[1]["readings"]["c1"]["hoar_layer_cm"], 1.2)

        column = {
            "series": {
                "c1": {"hoar_layer_cm": [1.0, 1.1, 1.2], "wind_loading_index": [0.3, 0.31, 0.32]}
            }
        }
        col_frames = frames_from_payload(column)
        self.assertEqual(len(col_frames), 3)
        self.assertAlmostEqual(col_frames[2]["readings"]["c1"]["hoar_layer_cm"], 1.2)


class TestEvalReportHoldAudit(unittest.TestCase):
    def test_run_eval_benchmark_reports_hold_reasons_for_telemetry(self) -> None:
        scenario = json.loads(
            (PROJECT_ROOT / "sample_data" / "snow_replay_scenario.json").read_text(encoding="utf-8")
        )
        candidates = json.loads(
            (PROJECT_ROOT / "sample_data" / "couloir_candidates_normal.json").read_text(
                encoding="utf-8"
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = BackcountryChutePipeline(db_path=Path(tmp) / "eval_replay.sqlite")
            bench = {
                "benchmark_id": "hold-audit-test",
                "k": 5,
                "queries": [
                    {
                        "query_id": "q-hold-drift",
                        "dispatch_utc": "2026-02-15T20:00:00Z",
                        "relevance_labels": {"chute-north-deep-02": 3},
                        "hazard_ground_truth": [],
                        "config": scenario["config"],
                        "frames": scenario["frames"],
                    }
                ],
            }
            report = pipeline.run_eval_benchmark(bench, candidates)
            self.assertEqual(report["query_count"], 1)
            self.assertGreaterEqual(report["hold_count"], 1)
            codes = report["hold_decisions"][0]["reason_codes"]
            self.assertIn(HOLD_WEAK_LAYER_DRIFT, codes)
            self.assertTrue(report["hold_decisions"][0]["reasons"])
            metric = report["query_metrics"][0]
            self.assertTrue(metric["hold_held"])
            self.assertIn(HOLD_WEAK_LAYER_DRIFT, metric["hold_reason_codes"])
            self.assertTrue(metric["hold_reasons"])
            self.assertIsNotNone(metric["snow_calibration"])
            self.assertEqual(metric["snow_calibration"]["telemetry_frames"], 49)
            # Report must remain strict-JSON-ish serializable.
            json.dumps(report, ensure_ascii=False)

    def test_overflow_candidate_keeps_eval_grading_other_chutes(self) -> None:
        candidates = json.loads(
            (PROJECT_ROOT / "sample_data" / "couloir_candidates_normal.json").read_text(
                encoding="utf-8"
            )
        )
        candidates["candidates"][0]["powder_depth_cm"] = 1e308
        bench = {
            "benchmark_id": "overflow-eval-test",
            "k": 5,
            "queries": [
                {
                    "query_id": "q-overflow",
                    "dispatch_utc": "2026-02-15T20:00:00Z",
                    "relevance_labels": {
                        "chute-north-deep-02": 3,
                        "chute-north-tree-10": 2,
                        "chute-west-alpine-12": 2,
                    },
                    "hazard_ground_truth": [],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = BackcountryChutePipeline(db_path=Path(tmp) / "overflow.sqlite")
            report = pipeline.run_eval_benchmark(bench, candidates)
            self.assertEqual(report["query_count"], 1)
            self.assertGreater(report["query_metrics"][0]["ndcg_at_k"], 0.0)
            self.assertEqual(report["batch_invariance_max_diff"], 0.0)
            # The extreme chute is isolated as OOD; the query still gets a slate.
            hold = report["hold_decisions"][0]
            self.assertFalse(hold["held"])
            self.assertTrue(any("OOD" in code for code in hold["reason_codes"]))


class TestReplayCli(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
        return subprocess.run(
            [sys.executable, "-m", "backcountry_chute_rank.cli", *args],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_fault_replay_cli_reports_hold_reasons_and_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "replay_cli.sqlite")
            proc = self._run_cli(
                "--db-path", db,
                "fault-replay",
                "--scenario",
                str(PROJECT_ROOT / "sample_data" / "snow_replay_scenario.json"),
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            report = json.loads(proc.stdout)
            self.assertTrue(report["gates_passed"], report["gate_violations"])
            final_hold = report["final_hold_decision"]
            self.assertTrue(final_hold["held"])
            self.assertIn(HOLD_WEAK_LAYER_DRIFT, final_hold["reason_codes"])
            codes_trail = {
                code
                for decision in report["hold_decisions"]
                for code in decision["reason_codes"]
            }
            self.assertIn(REASON_SPIKE_FILTERED, codes_trail)
            self.assertIn(REASON_FROZEN_CHANNEL, codes_trail)
            self.assertLess(report["latency_ms"]["p95_ms"], 50.0)
            self.assertLess(report["peak_rss_mb"], 256.0)

    def test_bench_cli_and_fuzz_cli_are_robust(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "bench_cli.sqlite")
            bench = self._run_cli(
                "--db-path", db, "bench", "--frames", "80", "--scenario", "mixed",
                "--p95-limit-ms", "1000", "--memory-limit-mb", "512",
                "--min-throughput-cps", "1",
            )
            self.assertEqual(bench.returncode, 0, msg=bench.stderr)
            bench_report = json.loads(bench.stdout)
            self.assertEqual(bench_report["frames_processed"], 80)
            self.assertTrue(bench_report["gates_passed"], bench_report["gate_violations"])

            fuzz = self._run_cli("--db-path", db, "fuzz", "--iterations", "20", "--seed", "7")
            self.assertEqual(fuzz.returncode, 0, msg=fuzz.stderr)
            fuzz_report = json.loads(fuzz.stdout)
            self.assertEqual(fuzz_report["crashes"], 0)
            self.assertGreater(fuzz_report["healthy_chutes_scored_last_frame"], 0)


if __name__ == "__main__":
    unittest.main()
