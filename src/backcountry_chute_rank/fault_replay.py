"""Compatibility entry point for the fault-replay / adversarial telemetry subsystem.

The canonical implementation lives in :mod:`backcountry_chute_rank.snowpack_replay`;
this module re-exports its public API so ``from backcountry_chute_rank.fault_replay
import FaultReplayService, run_fault_replay`` style imports keep working.
"""

from __future__ import annotations

from typing import Any, Mapping

from .chute_match_ranker import ChuteMatchRankerService
from .snowpack_welford_norm import SnowpackWelfordNormService
from .snowpack_replay import (
    ChannelEvent,
    ChannelHealthTracker,
    FrameAssessment,
    FrameReplaySummary,
    HoldDecision,
    PeakReplayBenchmark,
    RecommendationHoldPolicy,
    ReplayConfig,
    ReplayLatencyStats,
    ReplayReport,
    SnowConditionReplayer,
    config_from_payload,
    frames_from_payload,
    generate_synthetic_frames,
    iter_synthetic_frames,
    peak_rss_mb,
    run_peak_replay,
    run_replay_payload,
    robust_median,
    robust_mad,
    summarize_drift_alerts,
)

# Name aliases commonly used by harnesses / CLI documentation.
FaultReplayService = SnowConditionReplayer
FaultReplayReport = ReplayReport
TelemetryReplayService = SnowConditionReplayer


def pipeline_replay_ranker(pipeline: Any) -> ChuteMatchRankerService:
    policy = pipeline.policy_vault.get_active_policy()
    return ChuteMatchRankerService(
        config_hash=policy.config_hash,
        temperature=policy.temperature,
        energy_ood_threshold=policy.energy_ood_threshold,
        zscore_norm_ood_limit=policy.zscore_norm_ood_limit,
        weights=policy.scoring_weights,
        enable_cache=False,
    )


def run_fault_replay(
    payload: Mapping[str, Any],
    candidates_payload: Mapping[str, Any],
    *,
    pipeline: Any = None,
) -> ReplayReport:
    """Run a fault-replay scenario payload through the shared pipeline when given."""
    if pipeline is not None:
        reranker = (
            pipeline.replay_reranker()
            if hasattr(pipeline, "replay_reranker")
            else pipeline.rerank_service
        )
        ranker = (
            pipeline.replay_ranker()
            if hasattr(pipeline, "replay_ranker")
            else pipeline_replay_ranker(pipeline)
        )
        return run_replay_payload(
            payload,
            candidates_payload,
            norm_service=pipeline.norm_service,
            prep_service=pipeline.prep_service,
            mix_service=pipeline.mix_service,
            rerank_service=reranker,
            ranker=ranker,
        )
    return run_replay_payload(
        payload,
        candidates_payload,
        norm_service=SnowpackWelfordNormService(),
    )


__all__ = [
    "FaultReplayService",
    "FaultReplayReport",
    "TelemetryReplayService",
    "SnowConditionReplayer",
    "PeakReplayBenchmark",
    "RecommendationHoldPolicy",
    "ChannelHealthTracker",
    "ChannelEvent",
    "FrameAssessment",
    "FrameReplaySummary",
    "HoldDecision",
    "ReplayConfig",
    "ReplayLatencyStats",
    "ReplayReport",
    "frames_from_payload",
    "config_from_payload",
    "iter_synthetic_frames",
    "generate_synthetic_frames",
    "run_peak_replay",
    "run_replay_payload",
    "run_fault_replay",
    "pipeline_replay_ranker",
    "peak_rss_mb",
    "robust_median",
    "robust_mad",
    "summarize_drift_alerts",
]
