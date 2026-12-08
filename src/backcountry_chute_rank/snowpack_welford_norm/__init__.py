"""Welford one-pass snowpack telemetry normalization with cancellation and zero-variance guards."""

from .contracts import (
    NormalizedSnowpackVector,
    SNOWPACK_FEATURE_NAMES,
    SnowpackScalerState,
    WelfordFeatureStats,
)
from .service import SnowpackWelfordNormService, WelfordAccumulator

__all__ = [
    "NormalizedSnowpackVector",
    "SNOWPACK_FEATURE_NAMES",
    "SnowpackScalerState",
    "WelfordFeatureStats",
    "SnowpackWelfordNormService",
    "WelfordAccumulator",
]
