"""Offline NDCG@k, ILD, safety-window precision, and calibration evaluation suite."""

from .contracts import (
    BenchEvaluationReport,
    QueryEvalMetric,
)
from .service import (
    ChuteRankingEvalService,
    compute_ild_at_k,
    compute_ndcg_at_k,
    compute_safety_window_precision,
)

__all__ = [
    "BenchEvaluationReport",
    "ChuteRankingEvalService",
    "QueryEvalMetric",
    "compute_ild_at_k",
    "compute_ndcg_at_k",
    "compute_safety_window_precision",
]
