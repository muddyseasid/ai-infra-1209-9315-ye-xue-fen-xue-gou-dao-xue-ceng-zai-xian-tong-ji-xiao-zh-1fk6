"""Data contracts for SHA-256 hash-chained couloir ranking ledger entries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

GENESIS_HASH: str = "0" * 64


@dataclass(frozen=True)
class JournalEntryRecord:
    """Immutable hash-chained journal record for a single ranking dispatch."""

    seq: int
    run_id: str
    policy_version: int
    config_hash: str
    prev_hash: str
    entry_hash: str
    payload: dict[str, Any]
    recorded_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "run_id": self.run_id,
            "policy_version": self.policy_version,
            "config_hash": self.config_hash,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "payload": self.payload,
            "recorded_utc": self.recorded_utc,
        }


@dataclass(frozen=True)
class ChainVerificationReport:
    """Result of full SHA-256 hash-chain integrity check."""

    valid: bool
    entry_count: int
    head_hash: str
    broken_seq: int | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "entry_count": self.entry_count,
            "head_hash": self.head_hash,
            "broken_seq": self.broken_seq,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class JournalCacheStats:
    """Summary cache invalidation counters bound to active config_hash."""

    active_config_hash: str
    summary_cache_hits: int
    summary_cache_misses: int
    invalidations: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_config_hash": self.active_config_hash,
            "summary_cache_hits": self.summary_cache_hits,
            "summary_cache_misses": self.summary_cache_misses,
            "invalidations": self.invalidations,
        }
