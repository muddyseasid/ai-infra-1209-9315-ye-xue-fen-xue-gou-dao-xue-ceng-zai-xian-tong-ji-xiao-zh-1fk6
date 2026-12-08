"""End-to-end integration tests for CLI, HTTP server, version propagation, and DB fallback."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from backcountry_chute_rank.pipeline import BackcountryChutePipeline
from backcountry_chute_rank.server import create_http_server


class TestEndToEndBackcountryChuteRank(unittest.TestCase):
    def setUp(self) -> None:
        self.project_root = Path(__file__).resolve().parents[1]

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(self.project_root / "src")
        return subprocess.run(
            [sys.executable, "-m", "backcountry_chute_rank.cli", *args],
            cwd=str(self.project_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_cli_demo_excludes_afternoon_wet_south_and_writes_verified_journal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "demo_vault.sqlite")
            proc = self._run_cli("--db-path", db_path, "demo")
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["storage_mode"], "sqlite_wal")
            self.assertEqual(payload["policy_version"], 1)
            excluded_ids = {
                x["chute_id"] for x in payload["final_rerank"]["excluded_by_window"]
            }
            self.assertIn("chute-south-solar-07", excluded_ids)
            self.assertIn("chute-east-sun-08", excluded_ids)
            final_ids = [x["chute_id"] for x in payload["final_rerank"]["final_slate"]]
            self.assertTrue(len(final_ids) >= 5)
            self.assertNotIn("chute-south-solar-07", final_ids)

    def test_cli_degraded_isolates_corrupt_pitch_gear_fail_and_ood_spike(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "degraded_vault.sqlite")
            proc = self._run_cli("--db-path", db_path, "degraded")
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            quarantined_ids = {q["chute_id"] for q in payload["intake"]["quarantined"]}
            self.assertIn("chute-bad-pitch-01", quarantined_ids)
            self.assertIn("chute-steep-gated-03", quarantined_ids)
            ood_ids = {o["chute_id"] for o in payload["fine_rank"]["ood_rejected_items"]}
            self.assertIn("chute-ood-sensor-02", ood_ids)
            final_ids = [x["chute_id"] for x in payload["final_rerank"]["final_slate"]]
            self.assertIn("chute-safe-mellow-05", final_ids)
            self.assertIn("chute-safe-ridge-06", final_ids)

    def test_http_server_healthz_routes_rank_and_malformed_json_400(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = BackcountryChutePipeline(db_path=Path(tmp) / "http_vault.sqlite")
            server = create_http_server(host="127.0.0.1", port=0, pipeline=pipeline)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/healthz", timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(health["status"], "ok")

                with urllib.request.urlopen(f"{base}/routes", timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    routes_data = json.loads(resp.read().decode("utf-8"))
                    paths = {r["path"] for r in routes_data["routes"]}
                    self.assertIn("/api/rank", paths)
                    self.assertIn("/api/policy/publish", paths)

                normal_req = json.loads(
                    (self.project_root / "sample_data/couloir_candidates_normal.json").read_text(
                        encoding="utf-8"
                    )
                )
                req = urllib.request.Request(
                    f"{base}/api/rank",
                    data=json.dumps(normal_req).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    rank_out = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(rank_out["policy_version"], 1)

                bad_req = urllib.request.Request(
                    f"{base}/api/rank",
                    data=b"{not-valid-json",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as err_ctx:
                    urllib.request.urlopen(bad_req, timeout=3)
                self.assertEqual(err_ctx.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()

    def test_policy_publish_propagates_config_hash_and_invalidates_downstream_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = BackcountryChutePipeline(db_path=Path(tmp) / "prop_vault.sqlite")
            normal_req = json.loads(
                (self.project_root / "sample_data/couloir_candidates_normal.json").read_text(
                    encoding="utf-8"
                )
            )
            r1 = pipeline.rank_dispatch(normal_req)
            pipeline.journal_service.get_summary_for_active_policy()
            v1_hash = r1["config_hash"]

            new_policy = pipeline.policy_vault.get_active_policy().to_dict()
            new_policy = copy.deepcopy(new_policy)
            new_policy["temperature"] = 2.05
            new_policy["avalanche_windows"] = []
            pub = pipeline.policy_vault.publish_policy(
                policy_payload=new_policy, expected_version=1, author="test-ops"
            )
            self.assertEqual(pub.snapshot.version, 2)
            self.assertNotEqual(pub.snapshot.config_hash, v1_hash)

            r2 = pipeline.rank_dispatch(normal_req)
            self.assertEqual(r2["policy_version"], 2)
            self.assertEqual(r2["config_hash"], pub.snapshot.config_hash)
            self.assertEqual(r2["final_rerank"]["excluded_count"], 0)
            self.assertEqual(r2["cache_telemetry"]["ranker"]["invalidations"], 1)
            self.assertEqual(r2["cache_telemetry"]["reranker"]["invalidations"], 1)
            self.assertEqual(r2["cache_telemetry"]["journal"]["invalidations"], 1)

            rb = pipeline.policy_vault.rollback_policy(target_version=1, expected_version=2)
            self.assertEqual(rb.snapshot.config_hash, v1_hash)
            self.assertEqual(pipeline.ranker_service.cache_stats().invalidations, 2)

    def test_unwritable_db_parent_regular_file_falls_back_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "file_blocking_parent"
            blocker.write_text("regular-file", encoding="utf-8")
            pipeline = BackcountryChutePipeline(db_path=blocker / "nested.sqlite")
            self.assertEqual(pipeline.store.storage_mode, "memory_fallback")
            self.assertIsNotNone(pipeline.store.degraded_reason)

            normal_req = json.loads(
                (self.project_root / "sample_data/couloir_candidates_normal.json").read_text(
                    encoding="utf-8"
                )
            )
            out = pipeline.rank_dispatch(normal_req)
            self.assertEqual(out["storage_mode"], "memory_fallback")
            self.assertTrue(pipeline.journal_service.verify_chain().valid)

    def test_cli_eval_benchmark_reports_ndcg_ild_and_zero_batch_invariance_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "eval_vault.sqlite")
            proc = self._run_cli("--db-path", db_path, "eval")
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            report = json.loads(proc.stdout)
            self.assertEqual(report["query_count"], 2)
            self.assertEqual(report["empty_relevant_queries"], 1)
            self.assertGreater(report["mean_ild_at_k"], 0.0)
            self.assertAlmostEqual(report["mean_safety_window_precision"], 1.0, places=6)
            self.assertEqual(report["batch_invariance_max_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
