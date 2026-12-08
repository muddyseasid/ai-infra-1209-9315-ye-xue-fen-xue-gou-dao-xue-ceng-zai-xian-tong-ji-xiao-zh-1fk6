"""Batch-invariant fine couloir ranker with shifted Softmax, ECE calibration, and Helmholtz OOD."""

from .contracts import (
    DEFAULT_SCORING_WEIGHTS,
    FineRankBatchResult,
    RankerCacheStats,
    RankedChuteScore,
)
from .service import (
    ChuteMatchRankerService,
    compute_ece,
    fit_temperature_ece,
    helmholtz_free_energy,
    oracle_logsumexp_decimal,
    oracle_softmax_decimal,
    stable_logsumexp,
    stable_softmax,
)

__all__ = [
    "DEFAULT_SCORING_WEIGHTS",
    "FineRankBatchResult",
    "RankerCacheStats",
    "RankedChuteScore",
    "ChuteMatchRankerService",
    "compute_ece",
    "fit_temperature_ece",
    "helmholtz_free_energy",
    "oracle_logsumexp_decimal",
    "oracle_softmax_decimal",
    "stable_logsumexp",
    "stable_softmax",
]
