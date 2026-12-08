#!/usr/bin/env python3
"""Generate the canonical peak-replay fault scenario fixture.

The scenario exercises all three telemetry failure modes in one deterministic
49-frame replay (10-minute cadence, 12:00 -> 20:00 UTC on 2026-02-15):

* ``chute-west-ridge-04`` hoar probe freezes at a constant 1.5 cm from frame 12
  while its powder/solar/wind/density channels keep varying normally;
* ``chute-east-sun-08`` receives two isolated blast spikes (wind at frame 10,
  solar at frame 30) that robust filtering should heal without blocking;
* ``chute-north-deep-02`` hoar layer shows a slow, accelerating weak-layer
  destabilization ramp over the final 21 frames that per-frame spike filters
  would miss but the drift detector + hold policy must catch.

Usage: python3 scripts/generate_replay_scenario.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sample_data" / "snow_replay_scenario.json"

FRAME_COUNT = 49
INTERVAL_MIN = 10
START_HOUR = 12


def iso_ts(seq: int) -> str:
    total_min = START_HOUR * 60 + seq * INTERVAL_MIN
    hour, minute = divmod(total_min, 60)
    return f"2026-02-15T{hour:02d}:{minute:02d}:00Z"


def wave(seq: int, period: float, phase: float = 0.0) -> float:
    return math.sin(seq / period * math.tau + phase)


def build() -> dict:
    frames = []
    for i in range(FRAME_COUNT):
        readings: dict[str, dict[str, float]] = {}

        # --- chute-north-shadow-01: healthy powder evolution ---------------
        readings["chute-north-shadow-01"] = {
            "powder_depth_cm": round(44.0 + 5.0 * wave(i, 12, 0.3), 3),
            "slab_density_kg_m3": round(172.0 + 7.0 * wave(i, 9, 1.1), 2),
            "wind_loading_index": round(0.24 + 0.04 * wave(i, 7, 0.2), 4),
            "hoar_layer_cm": round(0.9 + 0.12 * wave(i, 10, 0.7), 3),
            "solar_flux_wm2": round(145.0 + 22.0 * wave(i, 14, 2.0), 1),
        }

        # --- chute-north-deep-02: SLOW weak-layer hoar destabilization ----
        if i < 28:
            hoar = 1.1 + 0.08 * wave(i, 6, 0.4)
        else:
            r = (i - 28) / 20.0
            hoar = 1.1 + 2.3 * (r ** 1.3)  # monotonic accelerating ramp -> ~3.4
        readings["chute-north-deep-02"] = {
            "powder_depth_cm": round(41.0 + 4.0 * wave(i, 11, 1.7), 3),
            "slab_density_kg_m3": round(184.0 + 10.0 * (i / FRAME_COUNT) + 4.0 * wave(i, 8), 2),
            "wind_loading_index": round(0.29 + 0.05 * (i / FRAME_COUNT) + 0.02 * wave(i, 6), 4),
            "hoar_layer_cm": round(max(0.2, hoar), 3),
            "solar_flux_wm2": round(170.0 + 26.0 * wave(i, 13, 0.9), 1),
        }

        # --- chute-east-apron-03: quiet normal variation ------------------
        readings["chute-east-apron-03"] = {
            "powder_depth_cm": round(36.0 + 3.0 * wave(i, 10, 2.2), 3),
            "slab_density_kg_m3": round(195.0 + 6.0 * wave(i, 8, 0.1), 2),
            "wind_loading_index": round(0.34 + 0.04 * wave(i, 6, 1.3), 4),
            "hoar_layer_cm": round(1.3 + 0.1 * wave(i, 9, 2.8), 3),
            "solar_flux_wm2": round(240.0 + 30.0 * wave(i, 12, 0.5), 1),
        }

        # --- chute-west-ridge-04: FROZEN hoar probe, other channels live ---
        if 12 <= i:
            hoar_west = 1.5  # bit-identical constant every frame after freeze
        else:
            hoar_west = 1.5 + 0.05 * wave(i, 3, 0.0)
        readings["chute-west-ridge-04"] = {
            "powder_depth_cm": round(39.0 + 6.0 * wave(i, 8, 0.6), 3),
            "slab_density_kg_m3": round(190.0 + 8.0 * wave(i, 7, 1.9), 2),
            "wind_loading_index": round(0.31 + 0.05 * wave(i, 5, 2.4), 4),
            "hoar_layer_cm": round(hoar_west, 6),
            "solar_flux_wm2": round(225.0 + 35.0 * wave(i, 9, 1.2), 1),
        }

        # --- chute-west-alpine-12: healthy normal evolution ---------------
        readings["chute-west-alpine-12"] = {
            "powder_depth_cm": round(42.0 + 4.5 * wave(i, 12, 2.9), 3),
            "slab_density_kg_m3": round(182.0 + 7.0 * wave(i, 9, 0.8), 2),
            "wind_loading_index": round(0.28 + 0.04 * wave(i, 7, 1.6), 4),
            "hoar_layer_cm": round(1.1 + 0.1 * wave(i, 10, 3.1), 3),
            "solar_flux_wm2": round(195.0 + 24.0 * wave(i, 14, 0.0), 1),
        }

        # --- chute-east-sun-08: isolated BLAST SPIKES ---------------------
        wind_east = 0.44 + 0.03 * wave(i, 6, 0.3)
        solar_east = 410.0 + 28.0 * wave(i, 11, 1.4)
        if i == 10:
            wind_east = 8.6  # single-frame blast spike
        if i == 30:
            solar_east = 1520.0  # single-frame blast spike
        readings["chute-east-sun-08"] = {
            "powder_depth_cm": round(35.0 + 3.5 * wave(i, 10, 1.1), 3),
            "slab_density_kg_m3": round(228.0 + 8.0 * wave(i, 8, 2.1), 2),
            "wind_loading_index": round(wind_east, 4),
            "hoar_layer_cm": round(1.9 + 0.12 * wave(i, 9, 0.4), 3),
            "solar_flux_wm2": round(solar_east, 1),
        }

        # --- chute-north-tree-10: healthy low-elevation variation ---------
        readings["chute-north-tree-10"] = {
            "powder_depth_cm": round(34.0 + 3.0 * wave(i, 11, 0.9), 3),
            "slab_density_kg_m3": round(170.0 + 6.0 * wave(i, 9, 2.6), 2),
            "wind_loading_index": round(0.22 + 0.03 * wave(i, 7, 0.7), 4),
            "hoar_layer_cm": round(0.7 + 0.08 * wave(i, 10, 1.8), 3),
            "solar_flux_wm2": round(140.0 + 18.0 * wave(i, 13, 2.2), 1),
        }

        frames.append({"seq": i, "ts": iso_ts(i), "readings": readings})

    return {
        "scenario_id": "peak-replay-2026w07-mixed-faults",
        "description": (
            "高峰回放混合故障场景：west-ridge-04 弱层探头冻住恒值（其余通道正常变化）；"
            "east-sun-08 两次孤立爆破尖峰；north-deep-02 表层霜/弱层缓慢持续失稳。"
        ),
        "dispatch_utc": "2026-02-15T20:00:00Z",
        "config": {
            "window": 16,
            "frozen_run_length": 5,
            "spike_k": 6.0,
            "drift_min_samples": 8,
            "drift_strength_threshold": 2.0,
            "drift_high_strength": 2.4,
            "drift_high_monotonic_fraction": 0.85,
            "failure_ratio_hold": 0.5,
            "p95_latency_limit_ms": 50.0,
            "peak_memory_limit_mb": 256.0,
            "min_throughput_conditions_per_sec": 5000.0,
        },
        "expected_outcome": {
            "final_hold_status": "HOLD",
            "expected_reason_codes": [
                "HOLD_WEAK_LAYER_SLOW_DESTABILIZATION",
                "FROZEN_PROBE_CHANNEL_STUCK_CONSTANT",
                "BLAST_SPIKE_ROBUST_WINSORIZED",
            ],
            "frozen_channel": "chute-west-ridge-04:hoar_layer_cm",
            "drift_channel": "chute-north-deep-02:hoar_layer_cm",
            "spike_channels": [
                "chute-east-sun-08:wind_loading_index",
                "chute-east-sun-08:solar_flux_wm2",
            ],
            "note": "尖峰被缩尾过滤且对应沟道仍出分；缓慢漂移触发系统暂缓推荐并在报告中给出理由。",
        },
        "frames": frames,
    }


def main() -> int:
    payload = build()
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {len(payload['frames'])} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
