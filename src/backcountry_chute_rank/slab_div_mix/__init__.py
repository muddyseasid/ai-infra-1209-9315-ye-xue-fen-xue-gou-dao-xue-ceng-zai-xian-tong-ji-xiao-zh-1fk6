"""Snowpack aspect & terrain-trap sliding-window diversity scatter with quota conservation."""

from .contracts import (
    ASPECT_QUADRANTS,
    ScatteredChuteSlot,
    SlabMixPlan,
)
from .service import SlabDivMixService, allocate_aspect_quotas

__all__ = [
    "ASPECT_QUADRANTS",
    "ScatteredChuteSlot",
    "SlabMixPlan",
    "SlabDivMixService",
    "allocate_aspect_quotas",
]
