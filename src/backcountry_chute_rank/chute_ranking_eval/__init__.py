"""Offline NDCG@k, ILD, safety-window precision, calibration evaluation, and replay hold audit."""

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

# Re-export the streaming replay / hold primitives so evaluator harnesses can
# import them from the evaluation package as well as from snowpack_replay.
from ..snowpack_replay import (  # noqa: F401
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

__all__ = [
    "BenchEvaluationReport",
    "ChuteRankingEvalService",
    "QueryEvalMetric",
    "compute_ild_at_k",
    "compute_ndcg_at_k",
    "compute_safety_window_precision",
    "HoldDecision",
    "PeakReplayBenchmark",
    "RecommendationHoldPolicy",
    "ReplayConfig",
    "ReplayReport",
    "SnowConditionReplayer",
    "frames_from_payload",
    "run_peak_replay",
    "run_replay_payload",
]
