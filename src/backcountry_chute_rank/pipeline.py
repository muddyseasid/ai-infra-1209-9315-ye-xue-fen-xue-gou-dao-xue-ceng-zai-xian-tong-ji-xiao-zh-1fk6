"""End-to-end orchestration pipeline wiring all eight domain subsystems."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

from .avalanche_win_rerank import AvalancheWinRerankService
from .chute_db import ChuteVaultStore
from .chute_match_ranker import ChuteMatchRankerService
from .chute_policy_vault import ChutePolicySnapshot, ChutePolicyVaultService
from .chute_ranking_eval import ChuteRankingEvalService
from .couloir_rank_journal import CouloirRankJournalService
from .skier_pref_prep import SkierPrefPrepService
from .slab_div_mix import SlabDivMixService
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

    def run_eval_benchmark(self, bench_payload: dict[str, Any], candidates_payload: dict[str, Any]) -> dict[str, Any]:
        """Run offline NDCG@k, ILD, safety-window, and batch-invariance evaluation."""
        policy = self.policy_vault.get_active_policy()
        k = int(bench_payload.get("k", 5))
        query_runs: list[dict[str, Any]] = []
        single_scores = []
        batch_scores = []

        guide_raw = candidates_payload["guide_profile"]
        cands_raw = candidates_payload["candidates"]
        intake = self.prep_service.prepare_batch(
            guide_raw=guide_raw,
            candidates_raw=cands_raw,
            dispatch_utc=str(candidates_payload.get("dispatch_utc", "2026-02-15T20:00:00Z")),
        )
        vecs = self.norm_service.transform_batch(intake.accepted)
        single_scores = [self.ranker_service.score_single(v) for v in vecs]
        batch_scores = list(self.ranker_service.score_batch(vecs).scored_items)

        for q in bench_payload.get("queries", []):
            dispatch_ts = str(q.get("dispatch_utc", "2026-02-15T20:00:00Z"))
            ranked = self.rank_dispatch(
                {
                    "request_id": f"eval-{q['query_id']}",
                    "dispatch_utc": dispatch_ts,
                    "guide_profile": guide_raw,
                    "candidates": cands_raw,
                },
                record_journal=False,
            )
            rerank_dict = ranked["final_rerank"]
            from .avalanche_win_rerank.contracts import (
                AvalancheRerankResult,
                ExcludedHazardChute,
                FinalRankedChute,
            )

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
            query_runs.append(
                {
                    "query_id": q["query_id"],
                    "rerank_result": rerank_obj,
                    "relevance_labels": q.get("relevance_labels", {}),
                    "hazard_ground_truth": q.get("hazard_ground_truth", []),
                    "calibration_samples": q.get("calibration_samples", []),
                    "k": k,
                }
            )

        report = self.eval_service.evaluate_benchmark(
            benchmark_id=str(bench_payload.get("benchmark_id", "offline-bench")),
            config_hash=policy.config_hash,
            query_runs=query_runs,
            temperature=policy.temperature,
            k=k,
            single_scores=single_scores,
            batch_scores=batch_scores,
        )
        return report.to_dict()
