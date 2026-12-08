"""End-to-end orchestration pipeline wiring all eight domain subsystems."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import replace as dataclass_replace
from pathlib import Path
from typing import Any, Mapping

from .avalanche_win_rerank import AvalancheWinRerankService
from .avalanche_win_rerank.contracts import (
    AvalancheRerankResult,
    ExcludedHazardChute,
    FinalRankedChute,
)
from .chute_db import ChuteVaultStore
from .chute_match_ranker import ChuteMatchRankerService, fit_temperature_ece
from .chute_policy_vault import ChutePolicySnapshot, ChutePolicyVaultService
from .chute_ranking_eval import ChuteRankingEvalService
from .couloir_rank_journal import CouloirRankJournalService
from .fault_replay import run_fault_replay
from .skier_pref_prep import SkierPrefPrepService
from .slab_div_mix import SlabDivMixService
from .snowpack_replay import (
    HoldDecision,
    ReplayConfig,
    SnowConditionReplayer,
    config_from_payload,
    frames_from_payload,
    run_peak_replay,
)
from .snowpack_welford_norm import SnowpackWelfordNormService


def default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class BackcountryChutePipeline:
    """Orchestrates intake, Welford norm, fine rank, scatter, avalanche window, and journal."""

    def __init__(
        self,
        *,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
        seed_path: str | Path | None = None,
    ) -> None:
        root = default_project_root()
        resolved_db = (
            Path(db_path)
            if db_path is not None
            else Path(os.environ.get("CHUTE_VAULT_DB", "/tmp/backcountry_chute_vault.sqlite"))
        )
        resolved_policy = (
            Path(policy_path)
            if policy_path is not None
            else Path(os.environ.get("CHUTE_POLICY_CONFIG", root / "configs/chute_policy.json"))
        )
        resolved_seed = (
            Path(seed_path)
            if seed_path is not None
            else Path(os.environ.get("CHUTE_SEED_CONFIG", root / "configs/chute_seed.json"))
        )

        self.seed_data = json.loads(resolved_seed.read_text(encoding="utf-8"))
        self.store = ChuteVaultStore(resolved_db)
        self.policy_vault = ChutePolicyVaultService.from_config_file(
            self.store, resolved_policy
        )
        active = self.policy_vault.get_active_policy()

        self.prep_service = SkierPrefPrepService(
            min_beacon_battery_pct=active.min_beacon_battery_pct
        )
        self.norm_service = SnowpackWelfordNormService(
            basin_id=str(self.seed_data.get("basin_id", "wasatch-teton-corridor")),
            eps=1e-8,
        )
        self.norm_service.fit_reference(self.seed_data["reference_snowpack_samples"])

        self.ranker_service = ChuteMatchRankerService(
            config_hash=active.config_hash,
            temperature=active.temperature,
            energy_ood_threshold=active.energy_ood_threshold,
            zscore_norm_ood_limit=active.zscore_norm_ood_limit,
            weights=active.scoring_weights,
        )
        self.mix_service = SlabDivMixService(
            slate_size=active.slate_size,
            sliding_window_size=active.sliding_window_size,
            max_aspect_per_window=active.max_aspect_per_window,
            max_trap_per_window=active.max_trap_per_window,
            aspect_shares=active.aspect_quotas,
        )
        self.rerank_service = AvalancheWinRerankService(
            config_hash=active.config_hash,
            freshness_half_life_hours=active.freshness_half_life_hours,
            freshness_weight=active.freshness_weight,
            avalanche_windows=active.avalanche_windows,
        )
        self.journal_service = CouloirRankJournalService(
            store=self.store, active_config_hash=active.config_hash
        )
        self.eval_service = ChuteRankingEvalService()

        self.policy_vault.register_invalidation_listener(self._on_policy_rotated)

    def _on_policy_rotated(self, snapshot: ChutePolicySnapshot) -> None:
        """Broadcast policy version & config_hash rotation across downstream modules."""
        self.prep_service.min_beacon_battery_pct = float(snapshot.min_beacon_battery_pct)
        self.ranker_service.update_policy_config(
            config_hash=snapshot.config_hash,
            temperature=snapshot.temperature,
            energy_ood_threshold=snapshot.energy_ood_threshold,
            zscore_norm_ood_limit=snapshot.zscore_norm_ood_limit,
            weights=snapshot.scoring_weights,
        )
        self.mix_service.update_parameters(
            slate_size=snapshot.slate_size,
            sliding_window_size=snapshot.sliding_window_size,
            max_aspect_per_window=snapshot.max_aspect_per_window,
            max_trap_per_window=snapshot.max_trap_per_window,
            aspect_shares=snapshot.aspect_quotas,
        )
        self.rerank_service.update_policy_config(snapshot)
        self.journal_service.update_policy_config(snapshot)

    def rank_dispatch(
        self,
        request_payload: dict[str, Any],
        *,
        record_journal: bool = True,
    ) -> dict[str, Any]:
        """Execute full 7-stage online ranking pipeline and return structured verdict."""
        if not isinstance(request_payload, dict):
            raise ValueError("ERR_REQUEST_NOT_OBJECT")
        if "guide_profile" not in request_payload or "candidates" not in request_payload:
            raise ValueError("ERR_MISSING_RANK_INPUTS")
        if not isinstance(request_payload["candidates"], list):
            raise ValueError("ERR_CANDIDATES_NOT_LIST")

        dispatch_utc = str(
            request_payload.get("dispatch_utc", "2026-02-15T20:15:00Z")
        )
        req_id = str(request_payload.get("request_id") or "").strip()
        run_id = (
            f"{req_id}-{uuid.uuid4().hex[:8]}"
            if req_id
            else f"run-{uuid.uuid4().hex[:12]}"
        )
        policy = self.policy_vault.get_active_policy()

        intake = self.prep_service.prepare_batch(
            guide_raw=request_payload["guide_profile"],
            candidates_raw=request_payload["candidates"],
            dispatch_utc=dispatch_utc,
        )
        vectors = self.norm_service.transform_batch(intake.accepted)
        fine_result = self.ranker_service.score_batch(vectors)
        mix_plan = self.mix_service.scatter(fine_result.scored_items)
        elevation_map = {c.chute_id: c.elevation_m for c in intake.accepted}
        rerank_result = self.rerank_service.rerank(
            mix_plan.scattered_slots,
            elevation_by_chute=elevation_map,
            dispatch_utc=dispatch_utc,
        )

        journal_entry = None
        if record_journal:
            journal_entry = self.journal_service.append_dispatch(
                run_id=run_id,
                policy=policy,
                rerank_result=rerank_result,
                ood_rejected_ids=[item.chute_id for item in fine_result.ood_rejected_items],
                quarantined_ids=[item.chute_id for item in intake.quarantined],
            )

        return {
            "run_id": run_id,
            "request_id": req_id or run_id,
            "storage_mode": self.store.storage_mode,
            "degraded_reason": self.store.degraded_reason,
            "policy_version": policy.version,
            "config_hash": policy.config_hash,
            "intake": intake.to_dict(),
            "scaler_state": self.norm_service.state.to_dict()
            if self.norm_service.state
            else None,
            "fine_rank": fine_result.to_dict(),
            "aspect_mix": mix_plan.to_dict(),
            "final_rerank": rerank_result.to_dict(),
            "journal_entry": journal_entry.to_dict() if journal_entry else None,
            "cache_telemetry": {
                "ranker": self.ranker_service.cache_stats().to_dict(),
                "reranker": self.rerank_service.cache_stats().to_dict(),
                "journal": self.journal_service.cache_stats().to_dict(),
            },
        }

    def _default_candidates_payload(self) -> dict[str, Any]:
        root = default_project_root()
        return json.loads(
            (root / "sample_data/couloir_candidates_normal.json").read_text(encoding="utf-8")
        )

    @staticmethod
    def _extract_snow_reference(query: Mapping[str, Any]) -> list[dict[str, Any]] | None:
        """Find per-query snow-layer Welford reference rows under common schema names."""
        direct_keys = (
            "snow_reference_samples",
            "reference_snowpack_samples",
            "snow_calibration_samples",
            "calibration_snow_samples",
            "snowpack_reference",
            "snow_calibration",
            "snow_reference",
        )
        for key in direct_keys:
            value = query.get(key)
            if isinstance(value, list) and value:
                return [row for row in value if isinstance(row, Mapping)]
            if isinstance(value, Mapping):
                for nested_key in (
                    "reference_samples",
                    "samples",
                    "reference_snowpack_samples",
                    "snow_reference_samples",
                ):
                    nested = value.get(nested_key)
                    if isinstance(nested, list) and nested:
                        return [row for row in nested if isinstance(row, Mapping)]
        calibration = query.get("calibration")
        if isinstance(calibration, Mapping):
            for nested_key in ("snow_reference_samples", "reference_snowpack_samples", "samples"):
                nested = calibration.get(nested_key)
                if isinstance(nested, list) and nested:
                    return [row for row in nested if isinstance(row, Mapping)]
        return None

    def _plain_query_hold(self, query_id: str, ranked: dict[str, Any]) -> HoldDecision:
        """Build the automatic hold verdict for a query run through the classic path."""
        fine = ranked.get("fine_rank", {}) or {}
        ood_items = fine.get("ood_rejected_items", []) or []
        slate = (ranked.get("final_rerank", {}) or {}).get("final_slate", []) or []
        quarantined = (ranked.get("intake", {}) or {}).get("quarantined", []) or []
        evidence = {
            "final_slate_count": len(slate),
            "ood_rejected": [item.get("chute_id") for item in ood_items],
            "quarantined": [item.get("chute_id") for item in quarantined],
        }
        if not slate:
            return HoldDecision(
                scope="query",
                subject_id=query_id,
                held=True,
                status="HOLD",
                reason_codes=("HOLD_NO_SCORABLE_CHUTES",),
                reasons=("该查询没有产出任何可推荐沟道，系统暂缓推荐。",),
                evidence=evidence,
            )
        if ood_items:
            return HoldDecision(
                scope="query",
                subject_id=query_id,
                held=False,
                status="RECOMMEND_WITH_CAUTION",
                reason_codes=("CAUTION_OOD_TELEMETRY_ISOLATED",),
                reasons=(
                    f"{len(ood_items)} 条极端/OOD 沟道已单条隔离，其余沟道正常出分："
                    + "、".join(str(item.get("chute_id")) for item in ood_items[:6])
                    + "。",
                ),
                evidence=evidence,
            )
        return HoldDecision(
            scope="query",
            subject_id=query_id,
            held=False,
            status="RECOMMEND",
            reason_codes=(),
            reasons=(),
            evidence=evidence,
        )

    def replay_ranker(self, temperature: float | None = None) -> ChuteMatchRankerService:
        """Cache-disabled ranker configured from the active policy for streaming replay."""
        policy = self.policy_vault.get_active_policy()
        return ChuteMatchRankerService(
            config_hash=policy.config_hash,
            temperature=float(temperature if temperature is not None else policy.temperature),
            energy_ood_threshold=policy.energy_ood_threshold,
            zscore_norm_ood_limit=policy.zscore_norm_ood_limit,
            weights=policy.scoring_weights,
            enable_cache=False,
        )

    def replay_reranker(self) -> AvalancheWinRerankService:
        """Cache-disabled window reranker for streaming replay (per-frame timestamps)."""
        policy = self.policy_vault.get_active_policy()
        return AvalancheWinRerankService(
            config_hash=policy.config_hash,
            freshness_half_life_hours=policy.freshness_half_life_hours,
            freshness_weight=policy.freshness_weight,
            avalanche_windows=policy.avalanche_windows,
            enable_cache=False,
        )

    def _run_rich_eval_query(
        self,
        *,
        query_id: str,
        dispatch_utc: str,
        guide_raw: dict[str, Any],
        cands_raw: list[dict[str, Any]],
        snow_reference_samples: list[dict[str, Any]] | None,
        frames: list[dict[str, Any]],
        temperature: float,
        replay_config: ReplayConfig | None = None,
    ) -> tuple[AvalancheRerankResult, HoldDecision, dict[str, Any]]:
        """Run a query whose snow calibration comes from reference rows and/or replay frames."""
        policy = self.policy_vault.get_active_policy()

        scaler_state = None
        calibration_source = "seed_reference_welford"
        if snow_reference_samples:
            query_norm = SnowpackWelfordNormService(
                basin_id=self.norm_service.basin_id, eps=self.norm_service.eps
            )
            scaler_state = query_norm.fit_reference(snow_reference_samples)
            calibration_source = "query_snow_reference_welford"

        replay_ranker = self.replay_ranker(temperature)
        replayer = SnowConditionReplayer(
            self.norm_service,
            prep_service=self.prep_service,
            mix_service=self.mix_service,
            rerank_service=self.replay_reranker(),
            ranker=replay_ranker,
            config=replay_config or ReplayConfig(),
        )
        if not frames:
            # Calibration-only query: score the current candidate rows as one frame.
            frames = [
                {
                    "seq": 0,
                    "ts": dispatch_utc,
                    "readings": {
                        str(row["chute_id"]): {
                            name: float(row[name])
                            for name in (
                                "powder_depth_cm",
                                "slab_density_kg_m3",
                                "wind_loading_index",
                                "hoar_layer_cm",
                                "solar_flux_wm2",
                            )
                            if name in row
                        }
                        for row in cands_raw
                        if isinstance(row, dict) and row.get("chute_id")
                    },
                }
            ]

        report = replayer.run(
            frames,
            candidates_payload={"guide_profile": guide_raw, "candidates": cands_raw},
            scaler_state=scaler_state,
            dispatch_utc=dispatch_utc,
            temperature=float(temperature),
            scenario_id=f"eval-{query_id}",
        )
        last = report.final_frame
        if last is None:  # pragma: no cover - frames always produce a summary
            hold = HoldDecision(
                scope="query",
                subject_id=query_id,
                held=True,
                status="HOLD",
                reason_codes=("HOLD_NO_SCORABLE_CHUTES",),
                reasons=("雪况回放未产生任何帧，系统暂缓推荐。",),
            )
            rerank_obj = AvalancheRerankResult(
                config_hash=policy.config_hash,
                dispatch_utc=dispatch_utc,
                final_slate=(),
                excluded_by_window=(),
            )
        else:
            rerank_obj = AvalancheRerankResult(
                config_hash=policy.config_hash,
                dispatch_utc=last.timestamp_utc or dispatch_utc,
                final_slate=tuple(last.final_slate),
                excluded_by_window=tuple(last.excluded_by_window),
            )
            base_hold = report.final_hold_decision or last.hold
            hold = dataclass_replace(base_hold, scope="query", subject_id=query_id)

        calibration_info: dict[str, Any] = {
            "snow_calibration_source": calibration_source,
            "temperature_source": "policy" if temperature == policy.temperature else "fitted_ece_grid",
            "temperature": float(temperature),
            "telemetry_frames": report.frames_processed,
            "channel_totals": dict(report.channel_totals),
            "frozen_channels_last_frame": list(last.frozen_channels if last else ()),
            "spike_channels_last_frame": list(last.spike_channels if last else ()),
            "drift_alerts": list(report.drift_alert_summary),
            "replay_gates_passed": report.gates_passed,
        }
        return rerank_obj, hold, calibration_info

    def run_eval_benchmark(self, bench_payload: dict[str, Any], candidates_payload: dict[str, Any]) -> dict[str, Any]:
        """Run offline NDCG@k, ILD, safety-window, calibration, hold, and replay evaluation."""
        policy = self.policy_vault.get_active_policy()
        k = int(bench_payload.get("k", 5))
        default_dispatch = str(candidates_payload.get("dispatch_utc", "2026-02-15T20:00:00Z"))
        guide_raw = candidates_payload["guide_profile"]
        cands_raw = candidates_payload["candidates"]

        query_runs: list[dict[str, Any]] = []
        hold_decisions: list[HoldDecision] = []
        calibration_queries: list[dict[str, Any]] = []

        # Batch-invariance check on the frozen seed calibration + shared ranker.
        intake = self.prep_service.prepare_batch(
            guide_raw=guide_raw,
            candidates_raw=cands_raw,
            dispatch_utc=default_dispatch,
        )
        vecs = self.norm_service.transform_batch(intake.accepted)
        single_scores = [self.ranker_service.score_single(v) for v in vecs]
        batch_scores = list(self.ranker_service.score_batch(vecs).scored_items)

        # Temperature grid fitting is opt-in (bench flag or CLI --fit-temperature);
        # the policy temperature remains the ranking temperature for the classic
        # path so shipped benchmark invariants stay byte-stable.
        auto_temperature = bool(
            bench_payload.get(
                "fit_temperature",
                bench_payload.get("auto_calibrate_temperature", False),
            )
        )
        grid = (
            bench_payload.get("temperature_grid")
            or bench_payload.get("calibration_grid")
            or self.seed_data.get("temperature_calibration_grid")
        )

        for q in bench_payload.get("queries", []):
            qid = str(q["query_id"])
            dispatch_ts = str(q.get("dispatch_utc", default_dispatch))
            q_guide = q.get("guide_profile") or guide_raw
            q_cands = (
                q.get("candidates")
                or q.get("candidate_payload")
                or q.get("candidates_payload")
                or q.get("candidate_list")
                or cands_raw
            )
            calibration_samples = q.get("calibration_samples", [])

            t_used = float(policy.temperature)
            cal_info: dict[str, Any] = {
                "snow_calibration_source": "seed_reference_welford",
                "temperature_source": "policy",
                "temperature": t_used,
            }
            if calibration_samples and auto_temperature:
                best_t, raw_ece, fitted_ece = fit_temperature_ece(
                    calibration_samples, grid=tuple(grid or ())
                )
                t_used = float(best_t)
                cal_info.update(
                    {
                        "temperature_source": "fitted_ece_grid",
                        "fitted_temperature": t_used,
                        "temperature_grid": list(grid or []),
                        "raw_ece": raw_ece,
                        "calibrated_ece_fitted": fitted_ece,
                    }
                )

            snow_ref = self._extract_snow_reference(q)
            frames = frames_from_payload(q)

            if snow_ref or frames:
                # New calibration-aware path: query Welford reference and/or
                # streaming telemetry replay drive the list and the hold verdict.
                rerank_obj, hold, rich_cal = self._run_rich_eval_query(
                    query_id=qid,
                    dispatch_utc=dispatch_ts,
                    guide_raw=q_guide,
                    cands_raw=q_cands,
                    snow_reference_samples=list(snow_ref) if snow_ref else None,
                    frames=frames,
                    temperature=t_used,
                    replay_config=ReplayConfig.from_mapping(config_from_payload(q)),
                )
                cal_info.update(rich_cal)
            else:
                # Classic offline path: identical stage wiring to the online
                # dispatch so existing NDCG / safety / invariance contracts hold.
                ranked = self.rank_dispatch(
                    {
                        "request_id": f"eval-{qid}",
                        "dispatch_utc": dispatch_ts,
                        "guide_profile": q_guide,
                        "candidates": q_cands,
                    },
                    record_journal=False,
                )
                rerank_dict = ranked["final_rerank"]
                rerank_obj = AvalancheRerankResult(
                    config_hash=rerank_dict["config_hash"],
                    dispatch_utc=rerank_dict["dispatch_utc"],
                    final_slate=tuple(
                        FinalRankedChute(**item) for item in rerank_dict["final_slate"]
                    ),
                    excluded_by_window=tuple(
                        ExcludedHazardChute(**item)
                        for item in rerank_dict["excluded_by_window"]
                    ),
                )
                hold = self._plain_query_hold(qid, ranked)

            query_runs.append(
                {
                    "query_id": qid,
                    "rerank_result": rerank_obj,
                    "relevance_labels": q.get("relevance_labels", {}),
                    "hazard_ground_truth": q.get("hazard_ground_truth", []),
                    "calibration_samples": calibration_samples,
                    "k": k,
                    "temperature": t_used,
                    "hold_decision": hold,
                    "calibration_info": cal_info,
                }
            )
            hold_decisions.append(hold)
            calibration_queries.append({"query_id": qid, **cal_info})

        replay_summary = None
        replay_cfg = bench_payload.get("replay") or bench_payload.get("peak_replay")
        if isinstance(replay_cfg, Mapping) and replay_cfg:
            replay_report = self.run_eval_replay_section(replay_cfg, candidates_payload)
            replay_summary = replay_report.to_dict()

        calibration_summary = {
            "auto_temperature_fit": auto_temperature,
            "temperature_grid": list(grid or []),
            "queries": calibration_queries,
        }

        report = self.eval_service.evaluate_benchmark(
            benchmark_id=str(bench_payload.get("benchmark_id", "offline-bench")),
            config_hash=policy.config_hash,
            query_runs=query_runs,
            temperature=policy.temperature,
            k=k,
            single_scores=single_scores,
            batch_scores=batch_scores,
            hold_decisions=hold_decisions,
            replay_summary=replay_summary,
            calibration_summary=calibration_summary,
        )
        result = report.to_dict()
        status_counts: dict[str, int] = {}
        code_counts: dict[str, int] = {}
        for decision in hold_decisions:
            status_counts[decision.status] = status_counts.get(decision.status, 0) + 1
            for code in decision.reason_codes:
                code_counts[code] = code_counts.get(code, 0) + 1
        result["hold_summary"] = {
            "query_count": len(hold_decisions),
            "held_count": sum(1 for d in hold_decisions if d.held),
            "status_counts": status_counts,
            "reason_code_counts": code_counts,
            "decisions": [d.to_dict() for d in hold_decisions],
        }
        return result

    def run_eval_replay_section(
        self, replay_cfg: Mapping[str, Any], candidates_payload: dict[str, Any]
    ):
        """Run the optional ``replay`` block embedded in an eval bench payload."""
        inline_frames = replay_cfg.get("frames")
        if isinstance(inline_frames, list) and inline_frames:
            scenario_payload = dict(replay_cfg)
            scenario_payload.setdefault("frames", inline_frames)
            return run_fault_replay(scenario_payload, candidates_payload, pipeline=self)
        return self.run_peak_benchmark(
            frame_count=int(
                replay_cfg.get("frame_count", replay_cfg.get("frames_count", 3000))
            ),
            chute_count=int(replay_cfg.get("chute_count", replay_cfg.get("chutes", 12))),
            scenario=str(replay_cfg.get("scenario", "mixed")),
            seed=int(replay_cfg.get("seed", 20260215)),
            candidates_payload=candidates_payload,
            config=dict(replay_cfg),
        )

    def run_peak_benchmark(
        self,
        *,
        frame_count: int = 3000,
        chute_count: int = 12,
        scenario: str = "mixed",
        seed: int = 20260215,
        candidates_payload: dict[str, Any] | None = None,
        frames: list[dict[str, Any]] | None = None,
        config: Mapping[str, Any] | ReplayConfig | None = None,
    ):
        """Run the high-rate peak replay benchmark used by the ``bench`` CLI."""
        return run_peak_replay(
            frame_count=frame_count,
            chute_count=chute_count,
            scenario=scenario,
            seed=seed,
            candidates_payload=candidates_payload or self._default_candidates_payload(),
            frames=frames,
            config=config,
            pipeline=self,
        )

    def run_fault_replay_scenario(
        self,
        scenario_payload: dict[str, Any],
        candidates_payload: dict[str, Any] | None = None,
    ):
        """Run a fault-replay scenario file through the shared pipeline."""
        return run_fault_replay(
            scenario_payload,
            candidates_payload or self._default_candidates_payload(),
            pipeline=self,
        )
