"""Unit tests for SHA-256 hash-chained ranking journal, tamper detection, and atomic export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from backcountry_chute_rank.avalanche_win_rerank.contracts import (
    AvalancheRerankResult,
    ExcludedHazardChute,
    FinalRankedChute,
)
from backcountry_chute_rank.chute_db import ChuteVaultStore
from backcountry_chute_rank.chute_policy_vault.contracts import ChutePolicySnapshot
from backcountry_chute_rank.couloir_rank_journal import (
    CouloirRankJournalService,
    GENESIS_HASH,
    JournalEntryRecord,
)


def _policy(version: int = 1, cfg_hash: str = "cfg-hash-001") -> ChutePolicySnapshot:
    return ChutePolicySnapshot(
        policy_id="alpine-winter-2026",
        version=version,
        config_hash=cfg_hash,
        effective_from_utc="2026-01-01T00:00:00Z",
        slate_size=8,
        sliding_window_size=3,
        max_aspect_per_window=1,
        max_trap_per_window=2,
        aspect_quotas={"N": "0.35", "E": "0.25", "S": "0.15", "W": "0.25"},
        temperature=1.45,
        energy_ood_threshold=-1.25,
        zscore_norm_ood_limit=6.5,
        freshness_half_life_hours=18.0,
        freshness_weight=0.22,
        min_beacon_battery_pct=60.0,
        scoring_weights={"powder_depth_z": 0.42},
        avalanche_windows=(),
    )


def _rerank_res(cfg_hash: str = "cfg-hash-001", chute_id: str = "chute-1") -> AvalancheRerankResult:
    return AvalancheRerankResult(
        config_hash=cfg_hash,
        dispatch_utc="2026-02-15T20:00:00Z",
        final_slate=(
            FinalRankedChute(
                final_rank=1,
                chute_id=chute_id,
                aspect_quadrant="N",
                terrain_trap="OPEN_BOWL",
                elevation_m=2950.0,
                diversity_position=1,
                diversity_adjusted_score=0.88,
                freshness_age_hours=2.0,
                freshness_score=0.92,
                final_score=1.08,
                calibrated_prob=0.85,
                free_energy=-2.4,
            ),
        ),
        excluded_by_window=(
            ExcludedHazardChute(
                chute_id="chute-south",
                aspect_quadrant="S",
                elevation_m=2850.0,
                window_id="wet-south",
                window_start_utc="2026-02-15T19:00:00Z",
                window_end_utc="2026-02-15T23:00:00Z",
                hazard_level="HIGH",
                reason_code="WET_SLIDE_SOLAR_WARMING",
            ),
        ),
    )


class TestCouloirRankJournal(unittest.TestCase):
    def test_append_chains_prev_hash_from_genesis_and_verifies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ChuteVaultStore(Path(tmp) / "journal.sqlite")
            journal = CouloirRankJournalService(store=store, active_config_hash="cfg-hash-001")
            pol = _policy(1, "cfg-hash-001")

            e1 = journal.append_dispatch(run_id="r1", policy=pol, rerank_result=_rerank_res("cfg-hash-001", "c1"))
            e2 = journal.append_dispatch(run_id="r2", policy=pol, rerank_result=_rerank_res("cfg-hash-001", "c2"))

            self.assertEqual(e1.prev_hash, GENESIS_HASH)
            self.assertEqual(e2.prev_hash, e1.entry_hash)
            report = journal.verify_chain()
            self.assertTrue(report.valid)
            self.assertEqual(report.entry_count, 2)
            self.assertEqual(report.head_hash, e2.entry_hash)

    def test_tamper_detection_catches_payload_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ChuteVaultStore(Path(tmp) / "journal.sqlite")
            journal = CouloirRankJournalService(store=store, active_config_hash="cfg-hash-001")
            pol = _policy(1, "cfg-hash-001")
            e1 = journal.append_dispatch(run_id="r1", policy=pol, rerank_result=_rerank_res("cfg-hash-001", "c1"))
            e2 = journal.append_dispatch(run_id="r2", policy=pol, rerank_result=_rerank_res("cfg-hash-001", "c2"))

            tampered_payload = dict(e1.payload)
            tampered_payload["final_chute_ids"] = ["hijacked-chute"]
            tampered_e1 = JournalEntryRecord(
                seq=e1.seq,
                run_id=e1.run_id,
                policy_version=e1.policy_version,
                config_hash=e1.config_hash,
                prev_hash=e1.prev_hash,
                entry_hash=e1.entry_hash,
                payload=tampered_payload,
                recorded_utc=e1.recorded_utc,
            )
            check = journal.verify_chain([tampered_e1, e2])
            self.assertFalse(check.valid)
            self.assertEqual(check.broken_seq, 1)
            self.assertIn("TAMPERED", check.reason or "")

    def test_tamper_detection_catches_broken_prev_hash_link(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ChuteVaultStore(Path(tmp) / "journal.sqlite")
            journal = CouloirRankJournalService(store=store, active_config_hash="cfg-hash-001")
            pol = _policy(1, "cfg-hash-001")
            e1 = journal.append_dispatch(run_id="r1", policy=pol, rerank_result=_rerank_res("cfg-hash-001", "c1"))
            e2 = journal.append_dispatch(run_id="r2", policy=pol, rerank_result=_rerank_res("cfg-hash-001", "c2"))
            broken_e2 = JournalEntryRecord(
                seq=e2.seq,
                run_id=e2.run_id,
                policy_version=e2.policy_version,
                config_hash=e2.config_hash,
                prev_hash="f" * 64,
                entry_hash=e2.entry_hash,
                payload=e2.payload,
                recorded_utc=e2.recorded_utc,
            )
            check = journal.verify_chain([e1, broken_e2])
            self.assertFalse(check.valid)
            self.assertEqual(check.broken_seq, 2)

    def test_stale_config_hash_binding_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ChuteVaultStore(Path(tmp) / "journal.sqlite")
            journal = CouloirRankJournalService(store=store, active_config_hash="cfg-hash-002")
            with self.assertRaises(ValueError):
                journal.append_dispatch(
                    run_id="r-stale",
                    policy=_policy(2, "cfg-hash-002"),
                    rerank_result=_rerank_res("cfg-hash-001", "c1"),
                )

    def test_config_hash_rotation_invalidates_journal_summary_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ChuteVaultStore(Path(tmp) / "journal.sqlite")
            journal = CouloirRankJournalService(store=store, active_config_hash="cfg-hash-001")
            pol1 = _policy(1, "cfg-hash-001")
            journal.append_dispatch(run_id="r1", policy=pol1, rerank_result=_rerank_res("cfg-hash-001"))

            s1 = journal.get_summary_for_active_policy()
            s2 = journal.get_summary_for_active_policy()
            self.assertEqual(s1, s2)
            self.assertEqual(journal.cache_stats().summary_cache_hits, 1)

            changed = journal.update_policy_config(_policy(2, "cfg-hash-002"))
            self.assertTrue(changed)
            self.assertEqual(journal.cache_stats().invalidations, 1)
            s3 = journal.get_summary_for_active_policy()
            self.assertEqual(s3["active_config_hash"], "cfg-hash-002")
            self.assertEqual(s3["matching_policy_entries"], 0)

    def test_atomic_json_export_writes_complete_verified_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ChuteVaultStore(Path(tmp) / "journal.sqlite")
            journal = CouloirRankJournalService(store=store, active_config_hash="cfg-hash-001")
            pol = _policy(1, "cfg-hash-001")
            journal.append_dispatch(run_id="r1", policy=pol, rerank_result=_rerank_res("cfg-hash-001"))

            out_path = Path(tmp) / "exports/journal_export.json"
            written = journal.export_journal_atomic(out_path)
            self.assertTrue(written.is_file())
            parsed = json.loads(written.read_text(encoding="utf-8"))
            self.assertTrue(parsed["verification"]["valid"])
            self.assertEqual(len(parsed["entries"]), 1)
            self.assertEqual(parsed["entries"][0]["run_id"], "r1")


if __name__ == "__main__":
    unittest.main()
