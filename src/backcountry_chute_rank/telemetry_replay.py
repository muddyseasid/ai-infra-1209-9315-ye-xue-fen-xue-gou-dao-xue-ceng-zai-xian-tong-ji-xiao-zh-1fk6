"""Alias module for :mod:`backcountry_chute_rank.snowpack_replay`.

Some harnesses refer to the streaming telemetry replay component under this
name; all public symbols are re-exported here.
"""

from __future__ import annotations

from .snowpack_replay import *  # noqa: F401,F403
from .snowpack_replay import (  # noqa: F401
    ChannelEvent,
    ChannelHealthTracker,
    FrameAssessment,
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

TelemetryReplayService = SnowConditionReplayer
TelemetryReplayReport = ReplayReport

__all__ = [
    "TelemetryReplayService",
    "TelemetryReplayReport",
    "SnowConditionReplayer",
    "PeakReplayBenchmark",
    "RecommendationHoldPolicy",
    "ChannelHealthTracker",
    "ChannelEvent",
    "FrameAssessment",
    "HoldDecision",
    "ReplayConfig",
    "ReplayReport",
    "frames_from_payload",
    "run_peak_replay",
    "run_replay_payload",
]
