"""SQLite WAL policy/journal persistence with BEGIN IMMEDIATE lock and atomic fallback."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
from pathlib import Path
from typing import Any


class StalePolicyVersionError(ValueError):
    """Raised when an optimistic version check fails during policy write."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"ERR_STALE_POLICY_VERSION: expected version {expected_version}, "
            f"actual active version is {actual_version}"
        )


def atomic_write_json(target_path: str | Path, payload: Any) -> Path:
    """Write JSON atomically using temporary file + flush + fsync + os.replace."""
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dest


class ChuteVaultStore:
    """Persistence adapter supporting SQLite WAL and degraded atomic/memory fallback."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self.storage_mode = "sqlite_wal"
        self.degraded_reason: str | None = None
        self._mem_policies: list[dict[str, Any]] = []
        self._mem_active_version: int = 0
        self._mem_journal: list[dict[str, Any]] = []
        self._fallback_json_path: Path | None = None
        self._init_storage()

    def _init_storage(self) -> None:
        try:
            if self.db_path.exists() and self.db_path.is_dir():
                raise OSError(f"DB path points to directory: {self.db_path}")
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = self._connect_sqlite()
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA busy_timeout=5000;")
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS policy_versions (
                        version INTEGER PRIMARY KEY,
                        policy_id TEXT NOT NULL,
                        config_hash TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        created_utc TEXT NOT NULL,
                        author TEXT NOT NULL,
                        note TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS policy_head (
                        slot INTEGER PRIMARY KEY CHECK (slot = 1),
                        active_version INTEGER NOT NULL,
                        active_hash TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS journal_entries (
                        seq INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id TEXT NOT NULL UNIQUE,
                        policy_version INTEGER NOT NULL,
                        config_hash TEXT NOT NULL,
                        prev_hash TEXT NOT NULL,
                        entry_hash TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        recorded_utc TEXT NOT NULL
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()
        except (sqlite3.Error, OSError) as exc:
            self.storage_mode = "memory_fallback"
            self.degraded_reason = f"SQLITE_UNWRITABLE_FALLBACK: {exc}"
            candidate_json = self.db_path.with_suffix(".fallback.json")
            try:
                candidate_json.parent.mkdir(parents=True, exist_ok=True)
                if candidate_json.exists():
                    raw = json.loads(candidate_json.read_text(encoding="utf-8"))
                    self._mem_policies = list(raw.get("policies", []))
                    self._mem_active_version = int(raw.get("active_version", 0))
                    self._mem_journal = list(raw.get("journal", []))
                self._fallback_json_path = candidate_json
                self.storage_mode = "json_fallback"
            except (OSError, ValueError):
                self._fallback_json_path = None
                self.storage_mode = "memory_fallback"

    def _connect_sqlite(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        return conn

    def _persist_fallback_locked(self) -> None:
        if self._fallback_json_path is None:
            return
        try:
            atomic_write_json(
                self._fallback_json_path,
                {
                    "active_version": self._mem_active_version,
                    "policies": self._mem_policies,
                    "journal": self._mem_journal,
                },
            )
        except OSError:
            self._fallback_json_path = None
            self.storage_mode = "memory_fallback"

    def get_active_policy_record(self) -> dict[str, Any] | None:
        with self._lock:
            if self.storage_mode == "sqlite_wal":
                conn = self._connect_sqlite()
                try:
                    row = conn.execute(
                        """
                        SELECT pv.*
                        FROM policy_head ph
                        JOIN policy_versions pv ON pv.version = ph.active_version
                        WHERE ph.slot = 1
                        """
                    ).fetchone()
                    if row is None:
                        return None
                    return {
                        "version": int(row["version"]),
                        "policy_id": row["policy_id"],
                        "config_hash": row["config_hash"],
                        "payload": json.loads(row["payload_json"]),
                        "created_utc": row["created_utc"],
                        "author": row["author"],
                        "note": row["note"],
                    }
                finally:
                    conn.close()
            for item in self._mem_policies:
                if int(item["version"]) == self._mem_active_version:
                    return dict(item)
            return None

    def list_policy_records(self) -> list[dict[str, Any]]:
        with self._lock:
            if self.storage_mode == "sqlite_wal":
                conn = self._connect_sqlite()
                try:
                    rows = conn.execute(
                        "SELECT * FROM policy_versions ORDER BY version ASC"
                    ).fetchall()
                    return [
                        {
                            "version": int(r["version"]),
                            "policy_id": r["policy_id"],
                            "config_hash": r["config_hash"],
                            "payload": json.loads(r["payload_json"]),
                            "created_utc": r["created_utc"],
                            "author": r["author"],
                            "note": r["note"],
                        }
                        for r in rows
                    ]
                finally:
                    conn.close()
            return [dict(item) for item in sorted(self._mem_policies, key=lambda x: x["version"])]

    def publish_policy_record(
        self,
        *,
        expected_version: int,
        policy_id: str,
        config_hash: str,
        payload: dict[str, Any],
        created_utc: str,
        author: str,
        note: str,
    ) -> dict[str, Any]:
        with self._lock:
            if self.storage_mode == "sqlite_wal":
                conn = self._connect_sqlite()
                try:
                    conn.execute("BEGIN IMMEDIATE;")
                    head = conn.execute(
                        "SELECT active_version FROM policy_head WHERE slot = 1"
                    ).fetchone()
                    max_row = conn.execute(
                        "SELECT COALESCE(MAX(version), 0) AS max_ver FROM policy_versions"
                    ).fetchone()
                    active_version = int(head["active_version"]) if head else 0
                    max_version = int(max_row["max_ver"]) if max_row else 0
                    if expected_version != active_version:
                        conn.execute("ROLLBACK;")
                        raise StalePolicyVersionError(expected_version, active_version)
                    new_version = max(active_version, max_version) + 1
                    stored_payload = dict(payload)
                    stored_payload["version"] = new_version
                    serialized = json.dumps(stored_payload, ensure_ascii=False, sort_keys=True)
                    conn.execute(
                        """
                        INSERT INTO policy_versions(
                            version, policy_id, config_hash, payload_json, created_utc, author, note
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (new_version, policy_id, config_hash, serialized, created_utc, author, note),
                    )
                    conn.execute(
                        """
                        INSERT INTO policy_head(slot, active_version, active_hash)
                        VALUES (1, ?, ?)
                        ON CONFLICT(slot) DO UPDATE SET
                            active_version = excluded.active_version,
                            active_hash = excluded.active_hash
                        """,
                        (new_version, config_hash),
                    )
                    conn.execute("COMMIT;")
                    return {
                        "version": new_version,
                        "policy_id": policy_id,
                        "config_hash": config_hash,
                        "payload": stored_payload,
                        "created_utc": created_utc,
                        "author": author,
                        "note": note,
                    }
                except Exception:
                    try:
                        conn.execute("ROLLBACK;")
                    except sqlite3.Error:
                        pass
                    raise
                finally:
                    conn.close()

            if expected_version != self._mem_active_version:
                raise StalePolicyVersionError(expected_version, self._mem_active_version)
            max_ver = max((int(p["version"]) for p in self._mem_policies), default=0)
            new_version = max(self._mem_active_version, max_ver) + 1
            stored_payload = dict(payload)
            stored_payload["version"] = new_version
            rec = {
                "version": new_version,
                "policy_id": policy_id,
                "config_hash": config_hash,
                "payload": stored_payload,
                "created_utc": created_utc,
                "author": author,
                "note": note,
            }
            self._mem_policies.append(rec)
            self._mem_active_version = new_version
            self._persist_fallback_locked()
            return dict(rec)

    def rollback_policy_record(
        self, *, target_version: int, expected_version: int
    ) -> dict[str, Any]:
        with self._lock:
            if self.storage_mode == "sqlite_wal":
                conn = self._connect_sqlite()
                try:
                    conn.execute("BEGIN IMMEDIATE;")
                    head = conn.execute(
                        "SELECT active_version FROM policy_head WHERE slot = 1"
                    ).fetchone()
                    active_version = int(head["active_version"]) if head else 0
                    if expected_version != active_version:
                        conn.execute("ROLLBACK;")
                        raise StalePolicyVersionError(expected_version, active_version)
                    target = conn.execute(
                        "SELECT * FROM policy_versions WHERE version = ?",
                        (target_version,),
                    ).fetchone()
                    if target is None:
                        conn.execute("ROLLBACK;")
                        raise KeyError(f"ERR_POLICY_VERSION_NOT_FOUND: {target_version}")
                    conn.execute(
                        """
                        UPDATE policy_head
                        SET active_version = ?, active_hash = ?
                        WHERE slot = 1
                        """,
                        (int(target["version"]), target["config_hash"]),
                    )
                    conn.execute("COMMIT;")
                    return {
                        "version": int(target["version"]),
                        "policy_id": target["policy_id"],
                        "config_hash": target["config_hash"],
                        "payload": json.loads(target["payload_json"]),
                        "created_utc": target["created_utc"],
                        "author": target["author"],
                        "note": target["note"],
                    }
                except Exception:
                    try:
                        conn.execute("ROLLBACK;")
                    except sqlite3.Error:
                        pass
                    raise
                finally:
                    conn.close()

            if expected_version != self._mem_active_version:
                raise StalePolicyVersionError(expected_version, self._mem_active_version)
            target = next(
                (p for p in self._mem_policies if int(p["version"]) == target_version), None
            )
            if target is None:
                raise KeyError(f"ERR_POLICY_VERSION_NOT_FOUND: {target_version}")
            self._mem_active_version = int(target["version"])
            self._persist_fallback_locked()
            return dict(target)

    def append_journal_record(self, entry: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self.storage_mode == "sqlite_wal":
                conn = self._connect_sqlite()
                try:
                    conn.execute("BEGIN IMMEDIATE;")
                    serialized = json.dumps(entry["payload"], ensure_ascii=False, sort_keys=True)
                    conn.execute(
                        """
                        INSERT INTO journal_entries(
                            run_id, policy_version, config_hash, prev_hash, entry_hash, payload_json, recorded_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            entry["run_id"],
                            int(entry["policy_version"]),
                            entry["config_hash"],
                            entry["prev_hash"],
                            entry["entry_hash"],
                            serialized,
                            entry["recorded_utc"],
                        ),
                    )
                    seq_row = conn.execute("SELECT last_insert_rowid() AS seq").fetchone()
                    conn.execute("COMMIT;")
                    result = dict(entry)
                    result["seq"] = int(seq_row["seq"])
                    return result
                except Exception:
                    try:
                        conn.execute("ROLLBACK;")
                    except sqlite3.Error:
                        pass
                    raise
                finally:
                    conn.close()

            seq = len(self._mem_journal) + 1
            result = dict(entry)
            result["seq"] = seq
            self._mem_journal.append(result)
            self._persist_fallback_locked()
            return dict(result)

    def list_journal_records(self) -> list[dict[str, Any]]:
        with self._lock:
            if self.storage_mode == "sqlite_wal":
                conn = self._connect_sqlite()
                try:
                    rows = conn.execute(
                        "SELECT * FROM journal_entries ORDER BY seq ASC"
                    ).fetchall()
                    return [
                        {
                            "seq": int(r["seq"]),
                            "run_id": r["run_id"],
                            "policy_version": int(r["policy_version"]),
                            "config_hash": r["config_hash"],
                            "prev_hash": r["prev_hash"],
                            "entry_hash": r["entry_hash"],
                            "payload": json.loads(r["payload_json"]),
                            "recorded_utc": r["recorded_utc"],
                        }
                        for r in rows
                    ]
                finally:
                    conn.close()
            return [dict(item) for item in self._mem_journal]
