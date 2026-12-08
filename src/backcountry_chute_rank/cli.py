"""Command-line interface for backcountry couloir ranking, policy vault, and eval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .chute_db import StalePolicyVersionError
from .pipeline import BackcountryChutePipeline, default_project_root


def _run_fuzz(pipeline: BackcountryChutePipeline, args: argparse.Namespace, root: Path) -> dict:
    """Deterministic adversarial replay fuzz: mixed faults plus non-finite mutations."""
    import random

    cand_path = (
        Path(args.candidates)
        if args.candidates
        else root / "sample_data/couloir_candidates_normal.json"
    )
    candidates_payload = json.loads(cand_path.read_text(encoding="utf-8"))

    # Start from the deterministic stress workload, then mutate random channels
    # with overflow / NaN / constant-freeze patterns.
    from .snowpack_replay import iter_synthetic_frames

    frames = list(
        iter_synthetic_frames(
            frame_count=args.iterations,
            chute_count=12,
            scenario="stress",
            seed=args.seed,
            candidates_payload=candidates_payload,
        )
    )
    rng = random.Random(args.seed + 1)
    feature_names = (
        "powder_depth_cm",
        "slab_density_kg_m3",
        "wind_loading_index",
        "hoar_layer_cm",
        "solar_flux_wm2",
    )
    mutations = 0
    for frame in frames:
        for _ in range(rng.randint(0, 3)):
            cid = rng.choice(list(frame["readings"].keys()))
            feature = rng.choice(feature_names)
            kind = rng.randrange(4)
            if kind == 0:
                frame["readings"][cid][feature] = rng.choice([1e308, -1e308, 1.79e308])
            elif kind == 1:
                frame["readings"][cid][feature] = float("inf")
            elif kind == 2:
                frame["readings"][cid][feature] = float("nan")
            else:
                frame["readings"][cid][feature] = 0.0
            mutations += 1

    crashes = 0
    try:
        report = pipeline.run_peak_benchmark(
            frames=frames,
            candidates_payload=candidates_payload,
            scenario="fuzz-adversarial",
        )
        report_dict = report.to_dict()
    except Exception as exc:  # noqa: BLE001 - fuzz must report, not crash the CLI
        crashes += 1
        report_dict = {"error": f"{type(exc).__name__}: {exc}"}

    healthy_scored = 0
    final_frame = report_dict.get("final_frame") or {}
    healthy_scored = len(final_frame.get("ranked_ids", []))
    result = {
        "fuzz_id": f"fuzz-{args.seed}",
        "iterations": args.iterations,
        "mutations": mutations,
        "crashes": crashes,
        "healthy_chutes_scored_last_frame": healthy_scored,
        "gates_passed": report_dict.get("gates_passed"),
        "gate_violations": report_dict.get("gate_violations"),
        "hold_decisions": report_dict.get("hold_decisions", []),
        "channel_totals": report_dict.get("channel_totals", {}),
        "replay": report_dict,
    }
    if getattr(args, "output", None):
        Path(args.output).write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return result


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

    run_p = sub.add_parser("run", help="Alias for 'rank --input <file>'")
    run_p.add_argument("--input", required=True, help="Path to request JSON")

    eval_p = sub.add_parser("eval", help="Run offline NDCG@k / ILD / safety benchmark")
    eval_p.add_argument("--bench", help="Path to eval bench JSON")
    eval_p.add_argument("--candidates", help="Path to candidate dispatch JSON")
    eval_p.add_argument(
        "--fit-temperature",
        action="store_true",
        help="Fit temperature on each query's calibration samples over the seed grid",
    )

    bench_p = sub.add_parser(
        "bench", help="Peak replay throughput / P95 latency / memory benchmark with gates"
    )
    bench_p.add_argument("--frames", type=int, default=3000, help="Number of replay frames")
    bench_p.add_argument("--chutes", type=int, default=12, help="Snow conditions per frame")
    bench_p.add_argument(
        "--scenario",
        default="mixed",
        choices=("normal", "frozen", "spike", "drift", "extreme", "mixed", "stress"),
        help="Deterministic fault-injection scenario",
    )
    bench_p.add_argument("--seed", type=int, default=20260215)
    bench_p.add_argument("--candidates", help="Candidate catalog JSON (defaults to sample)")
    bench_p.add_argument("--p95-limit-ms", type=float, default=None)
    bench_p.add_argument("--memory-limit-mb", type=float, default=None)
    bench_p.add_argument("--min-throughput-cps", type=float, default=None)
    bench_p.add_argument("--output", help="Optional path to write the JSON report")

    fr_p = sub.add_parser(
        "fault-replay",
        help="Replay a fault scenario JSON (frozen probes / blast spikes / slow drift)",
    )
    fr_p.add_argument("--scenario", required=True, help="Path to replay scenario JSON")
    fr_p.add_argument("--candidates", help="Candidate catalog JSON (defaults to sample)")
    fr_p.add_argument("--output", help="Optional path to write the JSON report")

    replay_p = sub.add_parser("replay", help="Alias for 'fault-replay'")
    replay_p.add_argument("--scenario", required=True, help="Path to replay scenario JSON")
    replay_p.add_argument("--candidates", help="Candidate catalog JSON (defaults to sample)")
    replay_p.add_argument("--output", help="Optional path to write the JSON report")

    fuzz_p = sub.add_parser(
        "fuzz", help="Deterministic adversarial replay fuzz: overflow/frozen/spike/drift"
    )
    fuzz_p.add_argument("--iterations", type=int, default=200, help="Number of randomized frames")
    fuzz_p.add_argument("--seed", type=int, default=20261208)
    fuzz_p.add_argument("--candidates", help="Candidate catalog JSON (defaults to sample)")
    fuzz_p.add_argument("--output", help="Optional path to write the JSON report")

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
        elif args.command in ("rank", "run"):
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
            if getattr(args, "fit_temperature", False):
                bench_payload["fit_temperature"] = True
            result = pipeline.run_eval_benchmark(bench_payload, cand_payload)
        elif args.command == "bench":
            cand_payload = (
                json.loads(Path(args.candidates).read_text(encoding="utf-8"))
                if args.candidates
                else json.loads(
                    (root / "sample_data/couloir_candidates_normal.json").read_text(encoding="utf-8")
                )
            )
            config_overrides: dict[str, float] = {}
            if args.p95_limit_ms is not None:
                config_overrides["p95_latency_limit_ms"] = args.p95_limit_ms
            if args.memory_limit_mb is not None:
                config_overrides["peak_memory_limit_mb"] = args.memory_limit_mb
            if args.min_throughput_cps is not None:
                config_overrides["min_throughput_conditions_per_sec"] = args.min_throughput_cps
            report = pipeline.run_peak_benchmark(
                frame_count=args.frames,
                chute_count=args.chutes,
                scenario=args.scenario,
                seed=args.seed,
                candidates_payload=cand_payload,
                config=config_overrides or None,
            )
            result = report.to_dict()
            if args.output:
                Path(args.output).write_text(
                    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
                )
        elif args.command in ("fault-replay", "replay"):
            scenario_payload = json.loads(Path(args.scenario).read_text(encoding="utf-8"))
            cand_payload = (
                json.loads(Path(args.candidates).read_text(encoding="utf-8"))
                if args.candidates
                else json.loads(
                    (root / "sample_data/couloir_candidates_normal.json").read_text(encoding="utf-8")
                )
            )
            report = pipeline.run_fault_replay_scenario(scenario_payload, cand_payload)
            result = report.to_dict()
            if args.output:
                Path(args.output).write_text(
                    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
                )
        elif args.command == "fuzz":
            result = _run_fuzz(pipeline, args, root)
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
