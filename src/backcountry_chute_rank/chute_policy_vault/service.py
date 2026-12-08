"""Optimistic-locked policy vault with config_hash computation and invalidation broadcast."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..chute_db import ChuteVaultStore, StalePolicyVersionError
from .contracts import (
    AvalancheHazardWindow,
    ChutePolicySnapshot,
    PolicyPublishResult,
)


def _normalize_iso_utc(raw: str) -> str:
    text = str(raw).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        raise ValueError(f"ERR_POLICY_TIMESTAMP_NAIVE: {raw}")
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def compute_policy_config_hash(policy_payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest over policy hyperparameters and hazard windows."""
    canonical = {
        "policy_id": str(policy_payload["policy_id"]),
        "effective_from_utc": _normalize_iso_utc(str(policy_payload["effective_from_utc"])),
        "slate_size": int(policy_payload["slate_size"]),
        "sliding_window_size": int(policy_payload["sliding_window_size"]),
        "max_aspect_per_window": int(policy_payload["max_aspect_per_window"]),
        "max_trap_per_window": int(policy_payload["max_trap_per_window"]),
        "aspect_quotas": {
            str(k).upper(): str(v)
            for k, v in sorted(dict(policy_payload["aspect_quotas"]).items())
        },
        "temperature": round(float(policy_payload["temperature"]), 8),
        "energy_ood_threshold": round(float(policy_payload["energy_ood_threshold"]), 8),
        "zscore_norm_ood_limit": round(float(policy_payload["zscore_norm_ood_limit"]), 8),
        "freshness_half_life_hours": round(
            float(policy_payload["freshness_half_life_hours"]), 8
        ),
        "freshness_weight": round(float(policy_payload["freshness_weight"]), 8),
        "min_beacon_battery_pct": round(float(policy_payload["min_beacon_battery_pct"]), 8),
        "scoring_weights": {
            str(k): round(float(v), 8)
            for k, v in sorted(dict(policy_payload["scoring_weights"]).items())
        },
        "avalanche_windows": [
            {
                "window_id": str(w["window_id"]),
                "aspect_quadrants": sorted(str(q).upper() for q in w["aspect_quadrants"]),
                "min_elevation_m": float(w["min_elevation_m"]),
                "max_elevation_m": float(w["max_elevation_m"]),
                "start_utc": _normalize_iso_utc(str(w["start_utc"])),
                "end_utc": _normalize_iso_utc(str(w["end_utc"])),
                "hazard_level": str(w["hazard_level"]).upper(),
                "reason_code": str(w["reason_code"]).upper(),
            }
            for w in sorted(
                policy_payload.get("avalanche_windows", []),
                key=lambda item: str(item["window_id"]),
            )
        ],
    }
    blob = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def _validate_policy_payload(raw: dict[str, Any]) -> dict[str, Any]:
    required = (
        "policy_id",
        "effective_from_utc",
        "slate_size",
        "sliding_window_size",
        "max_aspect_per_window",
        "max_trap_per_window",
        "aspect_quotas",
        "temperature",
        "energy_ood_threshold",
        "zscore_norm_ood_limit",
        "freshness_half_life_hours",
        "freshness_weight",
        "min_beacon_battery_pct",
        "scoring_weights",
    )
    missing = [k for k in required if k not in raw]
    if missing:
        raise ValueError(f"ERR_POLICY_FIELDS_MISSING: {','.join(missing)}")

    if int(raw["slate_size"]) < 1:
        raise ValueError("ERR_POLICY_SLATE_SIZE_INVALID")
    if int(raw["sliding_window_size"]) < 1:
        raise ValueError("ERR_POLICY_WINDOW_SIZE_INVALID")
    if float(raw["temperature"]) <= 0.0:
        raise ValueError("ERR_POLICY_TEMPERATURE_NON_POSITIVE")
    if float(raw["freshness_half_life_hours"]) <= 0.0:
        raise ValueError("ERR_POLICY_HALF_LIFE_NON_POSITIVE")

    windows_norm: list[dict[str, Any]] = []
    for win in raw.get("avalanche_windows", []):
        start_iso = _normalize_iso_utc(str(win["start_utc"]))
        end_iso = _normalize_iso_utc(str(win["end_utc"]))
        if datetime.fromisoformat(start_iso.replace("Z", "+00:00")) >= datetime.fromisoformat(
            end_iso.replace("Z", "+00:00")
        ):
            raise ValueError(f"ERR_INVALID_HALF_OPEN_WINDOW: {win.get('window_id')}")
        min_el = float(win["min_elevation_m"])
        max_el = float(win["max_elevation_m"])
        if min_el > max_el:
            raise ValueError(f"ERR_INVALID_ELEVATION_RANGE: {win.get('window_id')}")
        windows_norm.append(
            {
                "window_id": str(win["window_id"]),
                "aspect_quadrants": [str(q).upper() for q in win["aspect_quadrants"]],
                "min_elevation_m": min_el,
                "max_elevation_m": max_el,
                "start_utc": start_iso,
                "end_utc": end_iso,
                "hazard_level": str(win["hazard_level"]).upper(),
                "reason_code": str(win["reason_code"]).upper(),
            }
        )

    normalized = dict(raw)
    normalized["effective_from_utc"] = _normalize_iso_utc(str(raw["effective_from_utc"]))
    normalized["avalanche_windows"] = windows_norm
    return normalized


def _record_to_snapshot(rec: dict[str, Any]) -> ChutePolicySnapshot:
    payload = rec["payload"]
    windows = tuple(
        AvalancheHazardWindow(
            window_id=str(w["window_id"]),
            aspect_quadrants=tuple(str(q).upper() for q in w["aspect_quadrants"]),
            min_elevation_m=float(w["min_elevation_m"]),
            max_elevation_m=float(w["max_elevation_m"]),
            start_utc=str(w["start_utc"]),
            end_utc=str(w["end_utc"]),
            hazard_level=str(w["hazard_level"]),
            reason_code=str(w["reason_code"]),
        )
        for w in payload.get("avalanche_windows", [])
    )
    return ChutePolicySnapshot(
        policy_id=str(rec["policy_id"]),
        version=int(rec["version"]),
        config_hash=str(rec["config_hash"]),
        effective_from_utc=str(payload["effective_from_utc"]),
        slate_size=int(payload["slate_size"]),
        sliding_window_size=int(payload["sliding_window_size"]),
        max_aspect_per_window=int(payload["max_aspect_per_window"]),
        max_trap_per_window=int(payload["max_trap_per_window"]),
        aspect_quotas={str(k): str(v) for k, v in payload["aspect_quotas"].items()},
        temperature=float(payload["temperature"]),
        energy_ood_threshold=float(payload["energy_ood_threshold"]),
        zscore_norm_ood_limit=float(payload["zscore_norm_ood_limit"]),
        freshness_half_life_hours=float(payload["freshness_half_life_hours"]),
        freshness_weight=float(payload["freshness_weight"]),
        min_beacon_battery_pct=float(payload["min_beacon_battery_pct"]),
        scoring_weights={str(k): float(v) for k, v in payload["scoring_weights"].items()},
        avalanche_windows=windows,
    )


class ChutePolicyVaultService:
    """Manages versioned chute policies, optimistic locks, and cache invalidation."""

    def __init__(
        self,
        store: ChuteVaultStore,
        seed_policy: dict[str, Any] | None = None,
    ) -> None:
        self.store = store
        self._listeners: list[Callable[[ChutePolicySnapshot], None]] = []
        if self.store.get_active_policy_record() is None and seed_policy is not None:
            self.publish_policy(
                policy_payload=seed_policy,
                expected_version=0,
                author="system-bootstrap",
                note="Initial alpine policy seed",
            )

    @classmethod
    def from_config_file(
        cls, store: ChuteVaultStore, policy_path: str | Path
    ) -> ChutePolicyVaultService:
        raw = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        return cls(store=store, seed_policy=raw)

    def register_invalidation_listener(
        self, listener: Callable[[ChutePolicySnapshot], None]
    ) -> None:
        """Subscribe downstream components to config_hash rotation broadcasts."""
        if listener not in self._listeners:
            self._listeners.append(listener)

    def _broadcast(self, snapshot: ChutePolicySnapshot) -> int:
        for listener in self._listeners:
            listener(snapshot)
        return len(self._listeners)

    def get_active_policy(self) -> ChutePolicySnapshot:
        rec = self.store.get_active_policy_record()
        if rec is None:
            raise RuntimeError("ERR_NO_ACTIVE_POLICY")
        return _record_to_snapshot(rec)

    def list_versions(self) -> list[ChutePolicySnapshot]:
        return [_record_to_snapshot(rec) for rec in self.store.list_policy_records()]

    def publish_policy(
        self,
        *,
        policy_payload: dict[str, Any],
        expected_version: int,
        author: str = "lead-forecaster",
        note: str = "policy update",
    ) -> PolicyPublishResult:
        """Publish a new policy version iff expected_version matches active version."""
        normalized = _validate_policy_payload(policy_payload)
        cfg_hash = compute_policy_config_hash(normalized)
        now_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        rec = self.store.publish_policy_record(
            expected_version=int(expected_version),
            policy_id=str(normalized["policy_id"]),
            config_hash=cfg_hash,
            payload=normalized,
            created_utc=now_utc,
            author=author,
            note=note,
        )
        snapshot = _record_to_snapshot(rec)
        notified = self._broadcast(snapshot)
        return PolicyPublishResult(
            snapshot=snapshot,
            storage_mode=self.store.storage_mode,
            degraded_reason=self.store.degraded_reason,
            listeners_notified=notified,
            created_utc=now_utc,
            author=author,
            note=note,
        )

    def rollback_policy(
        self,
        *,
        target_version: int,
        expected_version: int,
        author: str = "lead-forecaster",
        note: str = "rollback policy",
    ) -> PolicyPublishResult:
        """Roll active policy pointer back to target_version under optimistic version lock."""
        rec = self.store.rollback_policy_record(
            target_version=int(target_version),
            expected_version=int(expected_version),
        )
        snapshot = _record_to_snapshot(rec)
        notified = self._broadcast(snapshot)
        now_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        return PolicyPublishResult(
            snapshot=snapshot,
            storage_mode=self.store.storage_mode,
            degraded_reason=self.store.degraded_reason,
            listeners_notified=notified,
            created_utc=now_utc,
            author=author,
            note=note,
        )


__all__ = [
    "ChutePolicyVaultService",
    "StalePolicyVersionError",
    "compute_policy_config_hash",
]
