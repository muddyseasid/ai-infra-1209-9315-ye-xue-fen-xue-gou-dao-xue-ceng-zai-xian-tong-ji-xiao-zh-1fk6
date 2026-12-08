"""Tamper-evident hash-chained ranking ledger and atomic JSON export service."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from ..avalanche_win_rerank.contracts import AvalancheRerankResult
from ..chute_db import ChuteVaultStore, atomic_write_json
from ..chute_policy_vault.contracts import ChutePolicySnapshot
from .contracts import (
    ChainVerificationReport,
    GENESIS_HASH,
    JournalCacheStats,
    JournalEntryRecord,
)


def compute_journal_entry_hash(
    *,
    run_id: str,
    policy_version: int,
    config_hash: str,
    prev_hash: str,
    payload: dict[str, Any],
    recorded_utc: str,
) -> str:
    """Compute canonical SHA-256 hash linking prev_hash, config_hash, and dispatch payload."""
    material = {
        "run_id": run_id,
        "policy_version": int(policy_version),
        "config_hash": str(config_hash),
        "prev_hash": str(prev_hash),
        "payload": payload,
        "recorded_utc": str(recorded_utc),
    }
    encoded = json.dumps(material, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class CouloirRankJournalService:
    """Records ranking slates in a hash-chained journal with config_hash cache invalidation."""

    def __init__(
        self,
        store: ChuteVaultStore,
        active_config_hash: str = "seed-v1",
    ) -> None:
        self.store = store
        self.active_config_hash = str(active_config_hash)
        self._summary_cache: dict[str, dict[str, Any]] = {}
        self._hits = 0
        self._misses = 0
        self._invalidations = 0

    def update_policy_config(self, snapshot: ChutePolicySnapshot) -> bool:
        """Invalidate cached journal summaries whenever policy config_hash changes."""
        changed = str(snapshot.config_hash) != self.active_config_hash
        if changed:
            self.active_config_hash = str(snapshot.config_hash)
            self._summary_cache.clear()
            self._invalidations += 1
        return changed

    def cache_stats(self) -> JournalCacheStats:
        return JournalCacheStats(
            active_config_hash=self.active_config_hash,
            summary_cache_hits=self._hits,
            summary_cache_misses=self._misses,
            invalidations=self._invalidations,
        )

    def append_dispatch(
        self,
        *,
        run_id: str,
        policy: ChutePolicySnapshot,
        rerank_result: AvalancheRerankResult,
        ood_rejected_ids: Sequence[str] = (),
        quarantined_ids: Sequence[str] = (),
    ) -> JournalEntryRecord:
        """Append a new hash-chained dispatch audit record bound to policy config_hash."""
        if rerank_result.config_hash != policy.config_hash:
            raise ValueError(
                f"ERR_STALE_CONFIG_HASH_BINDING: rerank={rerank_result.config_hash} "
                f"!= policy={policy.config_hash}"
            )

        existing = self.store.list_journal_records()
        prev_hash = existing[-1]["entry_hash"] if existing else GENESIS_HASH
        recorded_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        payload: dict[str, Any] = {
            "dispatch_utc": rerank_result.dispatch_utc,
            "final_chute_ids": [item.chute_id for item in rerank_result.final_slate],
            "final_aspects": [item.aspect_quadrant for item in rerank_result.final_slate],
            "excluded_window_ids": [item.chute_id for item in rerank_result.excluded_by_window],
            "ood_rejected_ids": list(ood_rejected_ids),
            "quarantined_ids": list(quarantined_ids),
        }
        entry_hash = compute_journal_entry_hash(
            run_id=run_id,
            policy_version=policy.version,
            config_hash=policy.config_hash,
            prev_hash=prev_hash,
            payload=payload,
            recorded_utc=recorded_utc,
        )
        saved = self.store.append_journal_record(
            {
                "run_id": run_id,
                "policy_version": policy.version,
                "config_hash": policy.config_hash,
                "prev_hash": prev_hash,
                "entry_hash": entry_hash,
                "payload": payload,
                "recorded_utc": recorded_utc,
            }
        )
        self._summary_cache.pop(self.active_config_hash, None)
        return JournalEntryRecord(
            seq=int(saved["seq"]),
            run_id=str(saved["run_id"]),
            policy_version=int(saved["policy_version"]),
            config_hash=str(saved["config_hash"]),
            prev_hash=str(saved["prev_hash"]),
            entry_hash=str(saved["entry_hash"]),
            payload=dict(saved["payload"]),
            recorded_utc=str(saved["recorded_utc"]),
        )

    def list_entries(self) -> list[JournalEntryRecord]:
        return [
            JournalEntryRecord(
                seq=int(r["seq"]),
                run_id=str(r["run_id"]),
                policy_version=int(r["policy_version"]),
                config_hash=str(r["config_hash"]),
                prev_hash=str(r["prev_hash"]),
                entry_hash=str(r["entry_hash"]),
                payload=dict(r["payload"]),
                recorded_utc=str(r["recorded_utc"]),
            )
            for r in self.store.list_journal_records()
        ]

    def verify_chain(
        self, entries: Sequence[JournalEntryRecord] | None = None
    ) -> ChainVerificationReport:
        """Verify prev_hash linkage and SHA-256 digest of every entry in order."""
        records = list(entries) if entries is not None else self.list_entries()
        expected_prev = GENESIS_HASH
        for idx, rec in enumerate(records, start=1):
            if rec.prev_hash != expected_prev:
                return ChainVerificationReport(
                    valid=False,
                    entry_count=len(records),
                    head_hash=expected_prev,
                    broken_seq=rec.seq or idx,
                    reason=f"ERR_PREV_HASH_MISMATCH at seq={rec.seq or idx}",
                )
            recomputed = compute_journal_entry_hash(
                run_id=rec.run_id,
                policy_version=rec.policy_version,
                config_hash=rec.config_hash,
                prev_hash=rec.prev_hash,
                payload=rec.payload,
                recorded_utc=rec.recorded_utc,
            )
            if recomputed != rec.entry_hash:
                return ChainVerificationReport(
                    valid=False,
                    entry_count=len(records),
                    head_hash=expected_prev,
                    broken_seq=rec.seq or idx,
                    reason=f"ERR_ENTRY_HASH_TAMPERED at seq={rec.seq or idx}",
                )
            expected_prev = rec.entry_hash

        return ChainVerificationReport(
            valid=True,
            entry_count=len(records),
            head_hash=expected_prev,
            broken_seq=None,
            reason=None,
        )

    def get_summary_for_active_policy(self) -> dict[str, Any]:
        """Return cached summary scoped strictly to active_config_hash."""
        cached = self._summary_cache.get(self.active_config_hash)
        if cached is not None:
            self._hits += 1
            return dict(cached)

        self._misses += 1
        entries = self.list_entries()
        matching = [e for e in entries if e.config_hash == self.active_config_hash]
        verification = self.verify_chain(entries)
        summary = {
            "active_config_hash": self.active_config_hash,
            "total_entries": len(entries),
            "matching_policy_entries": len(matching),
            "chain_valid": verification.valid,
            "head_hash": verification.head_hash,
        }
        self._summary_cache[self.active_config_hash] = summary
        return dict(summary)

    def export_journal_atomic(self, dest_path: str | Path) -> Path:
        """Atomically export verified ledger entries via temp-file + fsync + os.replace."""
        entries = self.list_entries()
        verification = self.verify_chain(entries)
        payload = {
            "active_config_hash": self.active_config_hash,
            "verification": verification.to_dict(),
            "entries": [entry.to_dict() for entry in entries],
        }
        return atomic_write_json(dest_path, payload)
