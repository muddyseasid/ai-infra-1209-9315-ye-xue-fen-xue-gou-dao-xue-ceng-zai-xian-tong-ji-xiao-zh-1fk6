"""Standard-library ThreadingHTTPServer JSON API for couloir ranking and policy vault."""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .chute_db import StalePolicyVersionError
from .pipeline import BackcountryChutePipeline, default_project_root

ROUTE_MANIFEST: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and storage health probe"},
    {"method": "GET", "path": "/routes", "summary": "API route manifest"},
    {"method": "GET", "path": "/api/policy", "summary": "Active policy snapshot and version list"},
    {"method": "POST", "path": "/api/policy/publish", "summary": "Publish policy with optimistic lock"},
    {"method": "POST", "path": "/api/policy/rollback", "summary": "Rollback active policy version"},
    {"method": "POST", "path": "/api/rank", "summary": "Run full couloir fine rank, scatter, and avalanche window rerank"},
    {"method": "POST", "path": "/api/eval", "summary": "Run offline NDCG@k, ILD, and safety benchmark"},
    {"method": "GET", "path": "/api/journal", "summary": "Inspect SHA-256 hash-chained ranking journal"},
)


class ChuteRankHTTPHandler(BaseHTTPRequestHandler):
    """JSON HTTP request handler backed by a shared BackcountryChutePipeline."""

    server_version = "BackcountryChuteRank/0.1"

    @property
    def pipeline(self) -> BackcountryChutePipeline:
        return self.server.pipeline  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: Any) -> None:
        body = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            raise ValueError("ERR_MISSING_CONTENT_LENGTH")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("ERR_INVALID_CONTENT_LENGTH") from exc
        if length <= 0 or length > 2 * 1024 * 1024:
            raise ValueError("ERR_INVALID_BODY_SIZE")
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"ERR_MALFORMED_JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("ERR_JSON_BODY_NOT_OBJECT")
        return parsed

    def do_GET(self) -> None:
        parsed_url = urlparse(self.path)
        path = parsed_url.path

        if path == "/healthz":
            policy = self.pipeline.policy_vault.get_active_policy()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "backcountry_chute_rank",
                    "storage_mode": self.pipeline.store.storage_mode,
                    "active_policy_version": policy.version,
                    "active_config_hash": policy.config_hash,
                },
            )
            return

        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_MANIFEST)})
            return

        if path == "/api/policy":
            active = self.pipeline.policy_vault.get_active_policy()
            versions = self.pipeline.policy_vault.list_versions()
            self._send_json(
                HTTPStatus.OK,
                {
                    "active_policy": active.to_dict(),
                    "versions": [v.to_dict() for v in versions],
                },
            )
            return

        if path == "/api/journal":
            entries = self.pipeline.journal_service.list_entries()
            verification = self.pipeline.journal_service.verify_chain(entries)
            summary = self.pipeline.journal_service.get_summary_for_active_policy()
            self._send_json(
                HTTPStatus.OK,
                {
                    "summary": summary,
                    "verification": verification.to_dict(),
                    "entries": [e.to_dict() for e in entries],
                },
            )
            return

        self._send_json(
            HTTPStatus.NOT_FOUND,
            {"error": "ERR_NOT_FOUND", "path": path},
        )

    def do_POST(self) -> None:
        parsed_url = urlparse(self.path)
        path = parsed_url.path

        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "ERR_BAD_REQUEST", "detail": str(exc)},
            )
            return

        if path == "/api/rank":
            try:
                result = self.pipeline.rank_dispatch(body)
                self._send_json(HTTPStatus.OK, result)
            except ValueError as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "ERR_INVALID_RANK_PAYLOAD", "detail": str(exc)},
                )
            return

        if path == "/api/policy/publish":
            try:
                expected_version = int(body["expected_version"])
                policy_payload = body["policy"]
                if not isinstance(policy_payload, dict):
                    raise ValueError("ERR_POLICY_NOT_OBJECT")
                published = self.pipeline.policy_vault.publish_policy(
                    policy_payload=policy_payload,
                    expected_version=expected_version,
                    author=str(body.get("author", "api-forecaster")),
                    note=str(body.get("note", "api policy publish")),
                )
                self._send_json(HTTPStatus.OK, published.to_dict())
            except StalePolicyVersionError as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "error": "ERR_STALE_POLICY_VERSION",
                        "expected_version": exc.expected_version,
                        "actual_version": exc.actual_version,
                        "detail": str(exc),
                    },
                )
            except (KeyError, TypeError, ValueError) as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "ERR_INVALID_POLICY_PAYLOAD", "detail": str(exc)},
                )
            return

        if path == "/api/policy/rollback":
            try:
                target_version = int(body["target_version"])
                expected_version = int(body["expected_version"])
                rolled = self.pipeline.policy_vault.rollback_policy(
                    target_version=target_version,
                    expected_version=expected_version,
                    author=str(body.get("author", "api-forecaster")),
                    note=str(body.get("note", "api policy rollback")),
                )
                self._send_json(HTTPStatus.OK, rolled.to_dict())
            except StalePolicyVersionError as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "error": "ERR_STALE_POLICY_VERSION",
                        "expected_version": exc.expected_version,
                        "actual_version": exc.actual_version,
                        "detail": str(exc),
                    },
                )
            except KeyError as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "ERR_ROLLBACK_PARAMS", "detail": str(exc)},
                )
            except (TypeError, ValueError) as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "ERR_INVALID_ROLLBACK_PAYLOAD", "detail": str(exc)},
                )
            return

        if path == "/api/eval":
            try:
                root = default_project_root()
                bench = body.get("benchmark") or json.loads(
                    (root / "sample_data/couloir_eval_bench.json").read_text(encoding="utf-8")
                )
                candidates = body.get("candidates_payload") or json.loads(
                    (root / "sample_data/couloir_candidates_normal.json").read_text(encoding="utf-8")
                )
                if not isinstance(bench, dict) or not isinstance(candidates, dict):
                    raise ValueError("ERR_EVAL_PAYLOAD_NOT_OBJECT")
                report = self.pipeline.run_eval_benchmark(bench, candidates)
                self._send_json(HTTPStatus.OK, report)
            except (KeyError, TypeError, ValueError) as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "ERR_INVALID_EVAL_PAYLOAD", "detail": str(exc)},
                )
            return

        self._send_json(
            HTTPStatus.NOT_FOUND,
            {"error": "ERR_NOT_FOUND", "path": path},
        )


def create_http_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    pipeline: BackcountryChutePipeline | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to a BackcountryChutePipeline instance."""
    srv = ThreadingHTTPServer((host, port), ChuteRankHTTPHandler)
    srv.pipeline = pipeline or BackcountryChutePipeline()  # type: ignore[attr-defined]
    return srv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backcountry Chute Rank HTTP Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db-path", default=None)
    args = parser.parse_args(argv)

    pipeline = BackcountryChutePipeline(db_path=args.db_path)
    srv = create_http_server(host=args.host, port=args.port, pipeline=pipeline)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
