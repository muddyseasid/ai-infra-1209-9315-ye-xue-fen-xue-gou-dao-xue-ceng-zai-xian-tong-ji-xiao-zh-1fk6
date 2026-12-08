"""Contracts for offline couloir ranking quality, diversity, safety, calibration, and hold audit."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class QueryEvalMetric:
    """Evaluation breakdown for a single benchmark dispatch query."""

    query_id: str
    k: int
    ndcg_at_k: float
    ild_at_k: float
    safety_window_precision: float
    raw_ece: float
    calibrated_ece: float
    empty_relevant_flag: bool
    status_code: str
    hold_status: str = "RECOMMEND"
    hold_held: bool = False
    hold_reason_codes: tuple[str, ...] = field(default_factory=tuple)
    hold_reasons: tuple[str, ...] = field(default_factory=tuple)
    snow_calibration: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "k": self.k,
            "ndcg_at_k": self.ndcg_at_k,
            "ild_at_k": self.ild_at_k,
            "safety_window_precision": self.safety_window_precision,
            "raw_ece": self.raw_ece,
            "calibrated_ece": self.calibrated_ece,
            "empty_relevant_flag": self.empty_relevant_flag,
            "status_code": self.status_code,
            "hold_status": self.hold_status,
            "hold_held": self.hold_held,
            "hold_reason_codes": list(self.hold_reason_codes),
            "hold_reasons": list(self.hold_reasons),
            "snow_calibration": self.snow_calibration,
        }


@dataclass(frozen=True)
class BenchEvaluationReport:
    """Aggregate benchmark summary across all queries including empty-relevant buckets."""

    benchmark_id: str
    config_hash: str
    query_count: int
    empty_relevant_queries: int
    mean_ndcg_non_empty: float
    mean_ild_at_k: float
    mean_safety_window_precision: float
    mean_raw_ece: float
    mean_calibrated_ece: float
    batch_invariance_max_diff: float
    query_metrics: tuple[QueryEvalMetric, ...] = field(default_factory=tuple)
    hold_decisions: tuple[Any, ...] = field(default_factory=tuple)
    replay_summary: dict[str, Any] | None = None
    calibration_summary: dict[str, Any] | None = None
    hold_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "config_hash": self.config_hash,
            "query_count": self.query_count,
            "empty_relevant_queries": self.empty_relevant_queries,
            "mean_ndcg_non_empty": self.mean_ndcg_non_empty,
            "mean_ild_at_k": self.mean_ild_at_k,
            "mean_safety_window_precision": self.mean_safety_window_precision,
            "mean_raw_ece": self.mean_raw_ece,
            "mean_calibrated_ece": self.mean_calibrated_ece,
            "batch_invariance_max_diff": self.batch_invariance_max_diff,
            "hold_count": self.hold_count,
            "hold_decisions": [
                item.to_dict() if hasattr(item, "to_dict") else dict(item)
                for item in self.hold_decisions
            ],
            "replay_summary": self.replay_summary,
            "replay": self.replay_summary,
            "calibration_summary": self.calibration_summary,
            "query_metrics": [m.to_dict() for m in self.query_metrics],
        }
