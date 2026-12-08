"""Offline NDCG@k, ILD, avalanche safety-window precision, and ECE benchmark service."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from ..avalanche_win_rerank.contracts import AvalancheRerankResult, FinalRankedChute
from ..chute_match_ranker.contracts import RankedChuteScore
from .contracts import BenchEvaluationReport, QueryEvalMetric


def _stable_sigmoid(logit: float) -> float:
    x = float(logit)
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _compute_ece_local(probs: Sequence[float], labels: Sequence[int], bins: int = 10) -> float:
    if not probs:
        return 0.0
    n = len(probs)
    ece = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        bucket = [
            i
            for i, p in enumerate(probs)
            if (lo <= p <= hi if b == bins - 1 else lo <= p < hi)
        ]
        if not bucket:
            continue
        conf = sum(probs[i] for i in bucket) / len(bucket)
        acc = sum(labels[i] for i in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(acc - conf)
    return ece


def compute_ndcg_at_k(
    ranked_ids: Sequence[str],
    relevance_labels: Mapping[str, float | int],
    k: int,
) -> tuple[float, bool, str]:
    """Compute NDCG@k with safe zero-relevant handling (no 0/0 division)."""
    if k <= 0:
        raise ValueError("k must be positive")
    top_ids = list(ranked_ids[:k])
    ideal_gains = sorted((float(v) for v in relevance_labels.values() if float(v) > 0.0), reverse=True)
    if not ideal_gains:
        return 0.0, True, "EMPTY_RELEVANT_LABELS"

    def dcg(gains: Sequence[float]) -> float:
        total = 0.0
        for idx, g in enumerate(gains):
            total += (2.0 ** g - 1.0) / math.log2(idx + 2.0)
        return total

    idcg = dcg(ideal_gains[:k])
    if idcg <= 0.0:
        return 0.0, True, "ZERO_IDCG"
    actual_gains = [max(0.0, float(relevance_labels.get(cid, 0.0))) for cid in top_ids]
    ndcg = dcg(actual_gains) / idcg
    return round(ndcg, 8), False, "OK"


def _chute_pair_distance(a: FinalRankedChute, b: FinalRankedChute) -> float:
    aspect_diff = 1.0 if a.aspect_quadrant != b.aspect_quadrant else 0.0
    trap_diff = 1.0 if a.terrain_trap != b.terrain_trap else 0.0
    elev_diff = min(1.0, abs(a.elevation_m - b.elevation_m) / 600.0)
    return 0.50 * aspect_diff + 0.30 * trap_diff + 0.20 * elev_diff


def compute_ild_at_k(slate: Sequence[FinalRankedChute], k: int) -> float:
    """Compute Intra-List Diversity across snowpack aspect, terrain trap, and elevation."""
    top = list(slate[:k])
    n = len(top)
    if n < 2:
        return 0.0
    total_dist = 0.0
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            total_dist += _chute_pair_distance(top[i], top[j])
            pairs += 1
    return round(total_dist / pairs, 8) if pairs else 0.0


def compute_safety_window_precision(
    final_slate: Sequence[FinalRankedChute],
    excluded_ids: Sequence[str],
    hazard_ground_truth: Sequence[str],
) -> float:
    """Fraction of known hazard-window couloirs kept out of final slate and explicitly excluded."""
    truth = set(hazard_ground_truth)
    if not truth:
        return 1.0
    final_set = {item.chute_id for item in final_slate}
    excluded_set = set(excluded_ids)
    correctly_blocked = sum(
        1 for cid in truth if cid not in final_set and cid in excluded_set
    )
    return round(correctly_blocked / len(truth), 8)


class ChuteRankingEvalService:
    """Evaluates ranking relevance, diversity, avalanche safety gating, and calibration."""

    def evaluate_query(
        self,
        *,
        query_id: str,
        rerank_result: AvalancheRerankResult,
        relevance_labels: Mapping[str, float | int],
        hazard_ground_truth: Sequence[str],
        calibration_samples: Sequence[Mapping[str, float | int]] = (),
        temperature: float = 1.45,
        k: int = 5,
        hold_decision: Any = None,
        calibration_info: Mapping[str, Any] | None = None,
    ) -> QueryEvalMetric:
        """Evaluate a single reranked couloir slate against offline relevance and safety ground truth."""
        ranked_ids = [item.chute_id for item in rerank_result.final_slate]
        ndcg, empty_rel, status = compute_ndcg_at_k(ranked_ids, relevance_labels, k=k)
        ild = compute_ild_at_k(rerank_result.final_slate, k=k)
        excluded_ids = [item.chute_id for item in rerank_result.excluded_by_window]
        safety_prec = compute_safety_window_precision(
            rerank_result.final_slate, excluded_ids, hazard_ground_truth
        )

        if calibration_samples:
            logits = [float(row["logit"]) for row in calibration_samples]
            labels = [int(row["label"]) for row in calibration_samples]
            raw_probs = [_stable_sigmoid(x) for x in logits]
            cal_probs = [_stable_sigmoid(x / max(1e-6, temperature)) for x in logits]
            raw_ece = round(_compute_ece_local(raw_probs, labels), 8)
            cal_ece = round(_compute_ece_local(cal_probs, labels), 8)
        else:
            raw_ece = 0.0
            cal_ece = 0.0

        hold_status = "RECOMMEND"
        hold_held = False
        hold_codes: tuple[str, ...] = ()
        hold_reasons: tuple[str, ...] = ()
        if hold_decision is not None:
            hold_status = str(getattr(hold_decision, "status", "RECOMMEND"))
            hold_held = bool(getattr(hold_decision, "held", False))
            hold_codes = tuple(getattr(hold_decision, "reason_codes", ()) or ())
            hold_reasons = tuple(getattr(hold_decision, "reasons", ()) or ())

        return QueryEvalMetric(
            query_id=query_id,
            k=k,
            ndcg_at_k=ndcg,
            ild_at_k=ild,
            safety_window_precision=safety_prec,
            raw_ece=raw_ece,
            calibrated_ece=cal_ece,
            empty_relevant_flag=empty_rel,
            status_code=status,
            hold_status=hold_status,
            hold_held=hold_held,
            hold_reason_codes=hold_codes,
            hold_reasons=hold_reasons,
            snow_calibration=dict(calibration_info) if calibration_info else None,
        )

    def evaluate_benchmark(
        self,
        *,
        benchmark_id: str,
        config_hash: str,
        query_runs: Sequence[dict[str, Any]],
        temperature: float = 1.45,
        k: int = 5,
        single_scores: Sequence[RankedChuteScore] = (),
        batch_scores: Sequence[RankedChuteScore] = (),
        hold_decisions: Sequence[Any] = (),
        replay_summary: Mapping[str, Any] | None = None,
        calibration_summary: Mapping[str, Any] | None = None,
    ) -> BenchEvaluationReport:
        """Aggregate query evaluations and optional single-vs-batch invariance check."""
        metrics: list[QueryEvalMetric] = []
        for run in query_runs:
            metrics.append(
                self.evaluate_query(
                    query_id=str(run["query_id"]),
                    rerank_result=run["rerank_result"],
                    relevance_labels=run.get("relevance_labels", {}),
                    hazard_ground_truth=run.get("hazard_ground_truth", ()),
                    calibration_samples=run.get("calibration_samples", ()),
                    temperature=float(run.get("temperature", temperature)),
                    k=int(run.get("k", k)),
                    hold_decision=run.get("hold_decision"),
                    calibration_info=run.get("calibration_info"),
                )
            )

        non_empty = [m.ndcg_at_k for m in metrics if not m.empty_relevant_flag]
        empty_count = sum(1 for m in metrics if m.empty_relevant_flag)
        mean_ndcg = round(sum(non_empty) / len(non_empty), 8) if non_empty else 0.0
        mean_ild = (
            round(sum(m.ild_at_k for m in metrics) / len(metrics), 8) if metrics else 0.0
        )
        mean_safety = (
            round(sum(m.safety_window_precision for m in metrics) / len(metrics), 8)
            if metrics
            else 1.0
        )
        mean_raw_ece = (
            round(sum(m.raw_ece for m in metrics) / len(metrics), 8) if metrics else 0.0
        )
        mean_cal_ece = (
            round(sum(m.calibrated_ece for m in metrics) / len(metrics), 8)
            if metrics
            else 0.0
        )

        max_diff = 0.0
        if single_scores and batch_scores:
            by_id = {s.chute_id: s for s in batch_scores}
            for s in single_scores:
                if s.chute_id in by_id:
                    other = by_id[s.chute_id]
                    max_diff = max(
                        max_diff,
                        abs(s.raw_logit - other.raw_logit),
                        abs(s.free_energy - other.free_energy),
                        abs(s.calibrated_prob - other.calibrated_prob),
                    )

        hold_count = sum(1 for decision in hold_decisions if getattr(decision, "held", False))
        return BenchEvaluationReport(
            benchmark_id=benchmark_id,
            config_hash=config_hash,
            query_count=len(metrics),
            empty_relevant_queries=empty_count,
            mean_ndcg_non_empty=mean_ndcg,
            mean_ild_at_k=mean_ild,
            mean_safety_window_precision=mean_safety,
            mean_raw_ece=mean_raw_ece,
            mean_calibrated_ece=mean_cal_ece,
            batch_invariance_max_diff=round(max_diff, 12),
            query_metrics=tuple(metrics),
            hold_decisions=tuple(hold_decisions),
            replay_summary=dict(replay_summary) if replay_summary else None,
            calibration_summary=dict(calibration_summary) if calibration_summary else None,
            hold_count=hold_count,
        )


# Compatibility re-exports: the streaming replay / hold machinery is implemented
# in ``backcountry_chute_rank.snowpack_replay`` and also reachable here for
# harnesses that import the offline evaluation service module directly.
from ..snowpack_replay import (  # noqa: E402
    HoldDecision,
    PeakReplayBenchmark,
    RecommendationHoldPolicy,
    ReplayConfig,
    ReplayReport,
    SnowConditionReplayer,
    frames_from_payload,
    run_peak_replay,
    run_replay_payload,
)

SnowReplayService = SnowConditionReplayer
ReplayBenchmark = PeakReplayBenchmark
HoldPolicy = RecommendationHoldPolicy

