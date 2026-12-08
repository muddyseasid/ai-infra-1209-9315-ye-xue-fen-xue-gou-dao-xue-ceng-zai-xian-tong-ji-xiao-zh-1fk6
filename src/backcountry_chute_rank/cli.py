"""Command-line interface for backcountry couloir ranking, policy vault, and eval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .chute_db import StalePolicyVersionError
from .pipeline import BackcountryChutePipeline, default_project_root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chute-rank",
        description="Backcountry powder couloir fine ranker, aspect scatter, and avalanche window CLI",
    )
    parser.add_argument("--db-path", help="SQLite WAL vault path")
    parser.add_argument("--policy-path", help="Policy seed JSON path")
    parser.add_argument("--seed-path", help="Snowpack reference seed JSON path")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run normal afternoon backcountry couloir dispatch sample")
    sub.add_parser("degraded", help="Run dirty/degraded telemetry & gear failure sample")

    rank_p = sub.add_parser("rank", help="Rank a custom dispatch JSON payload file")
    rank_p.add_argument("--input", required=True, help="Path to request JSON")

    eval_p = sub.add_parser("eval", help="Run offline NDCG@k / ILD / safety benchmark")
    eval_p.add_argument("--bench", help="Path to eval bench JSON")
    eval_p.add_argument("--candidates", help="Path to candidate dispatch JSON")

    policy_p = sub.add_parser("policy", help="Inspect or mutate policy vault")
    policy_sub = policy_p.add_subparsers(dest="policy_cmd", required=True)
    policy_sub.add_parser("show", help="Show active policy version and config_hash")
    pub_p = policy_sub.add_parser("publish", help="Publish new policy JSON with expected_version")
    pub_p.add_argument("--input", required=True, help="Path to policy payload JSON")
    pub_p.add_argument("--expected-version", type=int, required=True)
    pub_p.add_argument("--author", default="cli-forecaster")
    pub_p.add_argument("--note", default="cli policy publish")

    rb_p = policy_sub.add_parser("rollback", help="Rollback active policy version")
    rb_p.add_argument("--target-version", type=int, required=True)
    rb_p.add_argument("--expected-version", type=int, required=True)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = default_project_root()

    pipeline = BackcountryChutePipeline(
        db_path=args.db_path,
        policy_path=args.policy_path,
        seed_path=args.seed_path,
    )

    try:
        if args.command == "demo":
            payload = json.loads(
                (root / "sample_data/couloir_candidates_normal.json").read_text(encoding="utf-8")
            )
            result = pipeline.rank_dispatch(payload)
        elif args.command == "degraded":
            payload = json.loads(
                (root / "sample_data/couloir_candidates_degraded.json").read_text(encoding="utf-8")
            )
            result = pipeline.rank_dispatch(payload)
        elif args.command == "rank":
            payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
            result = pipeline.rank_dispatch(payload)
        elif args.command == "eval":
            bench_path = Path(args.bench) if args.bench else root / "sample_data/couloir_eval_bench.json"
            cand_path = (
                Path(args.candidates)
                if args.candidates
                else root / "sample_data/couloir_candidates_normal.json"
            )
            bench_payload = json.loads(bench_path.read_text(encoding="utf-8"))
            cand_payload = json.loads(cand_path.read_text(encoding="utf-8"))
            result = pipeline.run_eval_benchmark(bench_payload, cand_payload)
        elif args.command == "policy":
            if args.policy_cmd == "show":
                result = {
                    "active_policy": pipeline.policy_vault.get_active_policy().to_dict(),
                    "versions": [v.to_dict() for v in pipeline.policy_vault.list_versions()],
                }
            elif args.policy_cmd == "publish":
                policy_payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
                result = pipeline.policy_vault.publish_policy(
                    policy_payload=policy_payload,
                    expected_version=args.expected_version,
                    author=args.author,
                    note=args.note,
                ).to_dict()
            elif args.policy_cmd == "rollback":
                result = pipeline.policy_vault.rollback_policy(
                    target_version=args.target_version,
                    expected_version=args.expected_version,
                ).to_dict()
            else:
                parser.error(f"Unknown policy command: {args.policy_cmd}")
                return 2
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2

        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except StalePolicyVersionError as exc:
        print(json.dumps({"error": "ERR_STALE_POLICY_VERSION", "detail": str(exc)}), file=sys.stderr)
        return 1
    except (ValueError, KeyError, OSError) as exc:
        print(json.dumps({"error": "ERR_CLI_EXECUTION", "detail": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
