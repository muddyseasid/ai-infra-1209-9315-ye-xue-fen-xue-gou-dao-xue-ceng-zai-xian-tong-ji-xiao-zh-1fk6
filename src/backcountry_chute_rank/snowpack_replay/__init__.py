"""Streaming snow-condition replay, frozen-probe/spike/drift detection, and hold policy.

Public entry points::

    SnowConditionReplayer      - streaming frame replay through the full rank stack
    PeakReplayBenchmark / run_peak_replay - high-throughput P95/RSS benchmark
    RecommendationHoldPolicy   - automatic suspend-recommendation decisions
    ChannelHealthTracker       - per-channel frozen/spike/drift diagnostics
    ReplayReport / HoldDecision / ReplayConfig - contracts
    frames_from_payload        - flexible scenario JSON normalization
    iter_synthetic_frames      - deterministic peak-replay workload generator
"""

from .channel_health import ChannelHealthTracker, robust_mad, robust_median
from .contracts import (
    DYNAMIC_FEATURES,
    SNOW_FEATURES,
    ChannelEvent,
    FrameReplaySummary,
    HoldDecision,
    ReplayConfig,
    ReplayLatencyStats,
    ReplayReport,
    STATUS_HOLD,
    STATUS_RECOMMEND,
    STATUS_RECOMMEND_CAUTION,
    HOLD_ALL_CANDIDATES_OOD,
    HOLD_ALL_PROBES_FROZEN,
    HOLD_NO_SCORABLE_CHUTES,
    HOLD_TELEMETRY_UNRELIABLE,
    HOLD_WEAK_LAYER_DRIFT,
)
from .hold_policy import FrameAssessment, RecommendationHoldPolicy, summarize_drift_alerts
from .scenario import config_from_payload, frames_from_payload
from .service import (
    SnowConditionReplayer,
    generate_synthetic_frames,
    iter_synthetic_frames,
    peak_rss_mb,
    run_replay_payload,
)

# Benchmark convenience wrapper.
from .benchmark import PeakReplayBenchmark, run_peak_replay

__all__ = [
    "SnowConditionReplayer",
    "PeakReplayBenchmark",
    "run_peak_replay",
    "run_replay_payload",
    "RecommendationHoldPolicy",
    "FrameAssessment",
    "ChannelHealthTracker",
    "ChannelEvent",
    "HoldDecision",
    "ReplayConfig",
    "ReplayReport",
    "ReplayLatencyStats",
    "FrameReplaySummary",
    "frames_from_payload",
    "config_from_payload",
    "iter_synthetic_frames",
    "generate_synthetic_frames",
    "peak_rss_mb",
    "robust_median",
    "robust_mad",
    "summarize_drift_alerts",
    "SNOW_FEATURES",
    "DYNAMIC_FEATURES",
    "STATUS_HOLD",
    "STATUS_RECOMMEND",
    "STATUS_RECOMMEND_CAUTION",
    "HOLD_WEAK_LAYER_DRIFT",
    "HOLD_TELEMETRY_UNRELIABLE",
    "HOLD_ALL_PROBES_FROZEN",
    "HOLD_NO_SCORABLE_CHUTES",
    "HOLD_ALL_CANDIDATES_OOD",
]
