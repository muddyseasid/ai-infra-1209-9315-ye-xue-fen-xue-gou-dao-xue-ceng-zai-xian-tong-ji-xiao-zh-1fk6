"""Unit tests for optimistic-locked chute policy vault and config_hash broadcast."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from backcountry_chute_rank.chute_db import ChuteVaultStore, StalePolicyVersionError
from backcountry_chute_rank.chute_policy_vault import (
    ChutePolicyVaultService,
    compute_policy_config_hash,
)


def _load_seed_policy() -> dict:
    path = Path(__file__).resolve().parents[1] / "configs/chute_policy.json"
    return json.loads(path.read_text(encoding="utf-8"))


class TestChutePolicyVault(unittest.TestCase):
    def test_bootstrap_seeds_version_1_and_deterministic_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ChuteVaultStore(Path(tmp) / "vault.sqlite")
            policy = _load_seed_policy()
            vault = ChutePolicyVaultService(store=store, seed_policy=policy)
            active = vault.get_active_policy()
            self.assertEqual(active.version, 1)
            self.assertEqual(active.config_hash, compute_policy_config_hash(policy))

    def test_stale_expected_version_rejected_without_overwriting_active(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ChuteVaultStore(Path(tmp) / "vault.sqlite")
            policy = _load_seed_policy()
            vault = ChutePolicyVaultService(store=store, seed_policy=policy)

            v2 = copy.deepcopy(policy)
            v2["temperature"] = 1.9
            res2 = vault.publish_policy(policy_payload=v2, expected_version=1, author="a1")
            self.assertEqual(res2.snapshot.version, 2)

            stale_payload = copy.deepcopy(policy)
            stale_payload["temperature"] = 2.7
            with self.assertRaises(StalePolicyVersionError) as ctx:
                vault.publish_policy(policy_payload=stale_payload, expected_version=1, author="stale")
            self.assertEqual(ctx.exception.expected_version, 1)
            self.assertEqual(ctx.exception.actual_version, 2)
            self.assertAlmostEqual(vault.get_active_policy().temperature, 1.9, places=6)

    def test_rollback_restores_previous_config_hash_and_rejects_stale_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ChuteVaultStore(Path(tmp) / "vault.sqlite")
            policy = _load_seed_policy()
            vault = ChutePolicyVaultService(store=store, seed_policy=policy)
            v1_hash = vault.get_active_policy().config_hash

            v2 = copy.deepcopy(policy)
            v2["slate_size"] = 6
            vault.publish_policy(policy_payload=v2, expected_version=1)

            with self.assertRaises(StalePolicyVersionError):
                vault.rollback_policy(target_version=1, expected_version=1)

            rolled = vault.rollback_policy(target_version=1, expected_version=2)
            self.assertEqual(rolled.snapshot.version, 1)
            self.assertEqual(rolled.snapshot.config_hash, v1_hash)

    def test_publish_and_rollback_broadcast_to_invalidation_listeners(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ChuteVaultStore(Path(tmp) / "vault.sqlite")
            policy = _load_seed_policy()
            vault = ChutePolicyVaultService(store=store, seed_policy=policy)
            events: list[tuple[int, str]] = []
            vault.register_invalidation_listener(
                lambda snap: events.append((snap.version, snap.config_hash))
            )

            v2 = copy.deepcopy(policy)
            v2["energy_ood_threshold"] = -0.95
            pub = vault.publish_policy(policy_payload=v2, expected_version=1)
            self.assertEqual(pub.listeners_notified, 1)
            rb = vault.rollback_policy(target_version=1, expected_version=2)
            self.assertEqual(rb.listeners_notified, 1)
            self.assertEqual(len(events), 2)
            self.assertNotEqual(events[0][1], events[1][1])

    def test_invalid_avalanche_window_bounds_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ChuteVaultStore(Path(tmp) / "vault.sqlite")
            policy = _load_seed_policy()
            vault = ChutePolicyVaultService(store=store, seed_policy=policy)
            bad = copy.deepcopy(policy)
            bad["avalanche_windows"][0]["start_utc"] = "2026-02-15T23:00:00Z"
            bad["avalanche_windows"][0]["end_utc"] = "2026-02-15T19:00:00Z"
            with self.assertRaises(ValueError):
                vault.publish_policy(policy_payload=bad, expected_version=1)

    def test_unwritable_sqlite_parent_falls_back_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "regular_file_blocker"
            blocker.write_text("not-a-directory", encoding="utf-8")
            store = ChuteVaultStore(blocker / "nested_vault.sqlite")
            self.assertEqual(store.storage_mode, "memory_fallback")
            self.assertIsNotNone(store.degraded_reason)

            policy = _load_seed_policy()
            vault = ChutePolicyVaultService(store=store, seed_policy=policy)
            self.assertEqual(vault.get_active_policy().version, 1)
            v2 = copy.deepcopy(policy)
            v2["temperature"] = 1.65
            pub = vault.publish_policy(policy_payload=v2, expected_version=1)
            self.assertEqual(pub.storage_mode, "memory_fallback")
            self.assertEqual(pub.snapshot.version, 2)


if __name__ == "__main__":
    unittest.main()
