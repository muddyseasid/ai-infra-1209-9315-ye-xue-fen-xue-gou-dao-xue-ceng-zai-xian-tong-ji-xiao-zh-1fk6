"""Contracts for streaming snow-condition replay, channel health, and hold decisions.

The replay subsystem turns high-rate probe frames (snow conditions over time)
into calibrated per-chute scores while distinguishing three telemetry failure
modes that the offline evaluation must reason about separately:

* ``FROZEN`` probe channel  - a sensor stuck reporting one constant value;
  the channel is masked and its weight mass renormalized so the *other*
  channels' normal changes still move the recommendation score;
* ``SPIKE`` blast/transient  - an isolated robust outlier is winsorized instead
  of blocking the whole chute (fewer false seals);
* ``DRIFT`` weak-layer trend - a slow monotonic destabilization of a weak-layer
  channel (hoar/facet, slab density, wind loading) that per-frame spike
  filters would never catch; it raises a watch alert and can trigger an
  automatic recommendation hold with an auditable reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

# Fixed snow feature order shared with the Welford contract.
SNOW_FEATURES: tuple[str, ...] = (
    "powder_depth_cm",
    "slab_density_kg_m3",
    "wind_loading_index",
    "pitch_deg",
    "hoar_layer_cm",
    "solar_flux_wm2",
)

# Terrain attributes repeated on every frame are not probes and must never be
# classified as frozen sensors.
STATIC_TERRAIN_FEATURES: frozenset[str] = frozenset({"pitch_deg"})

# Dynamic probe channels that can freeze / spike / drift.
DYNAMIC_FEATURES: tuple[str, ...] = tuple(
    name for name in SNOW_FEATURES if name not in STATIC_TERRAIN_FEATURES
)

# Weak-layer sensitive channels and the sign that means destabilization.
WEAK_LAYER_FEATURES: tuple[str, ...] = (
    "hoar_layer_cm",
    "slab_density_kg_m3",
    "wind_loading_index",
)
DESTABILIZING_SIGN: Mapping[str, int] = {
    "hoar_layer_cm": +1,        # growing surface hoar / faceted weak layer
    "slab_density_kg_m3": +1,   # densifying slab loading the weak layer
    "wind_loading_index": +1,   # wind-transported loading
}

# --- Channel / event reason codes -------------------------------------------------
REASON_FROZEN_CHANNEL = "FROZEN_PROBE_CHANNEL_STUCK_CONSTANT"
REASON_SPIKE_FILTERED = "BLAST_SPIKE_ROBUST_WINSORIZED"
REASON_DRIFT_WATCH = "WEAK_LAYER_SLOW_DESTABILIZATION_WATCH"
REASON_DRIFT_HIGH = "WEAK_LAYER_SLOW_DESTABILIZATION_HIGH"
REASON_NON_FINITE = "NON_FINITE_TELEMETRY_READING_MASKED"
REASON_CHANNEL_MASKED = "SNOW_CHANNEL_MASKED_FROM_SCORE"

# --- Recommendation status / hold reason codes ------------------------------------
STATUS_RECOMMEND = "RECOMMEND"
STATUS_RECOMMEND_CAUTION = "RECOMMEND_WITH_CAUTION"
STATUS_HOLD = "HOLD"

HOLD_WEAK_LAYER_DRIFT = "HOLD_WEAK_LAYER_SLOW_DESTABILIZATION"
HOLD_TELEMETRY_UNRELIABLE = "HOLD_TELEMETRY_CHANNEL_FAILURE_RATE"
HOLD_ALL_PROBES_FROZEN = "HOLD_ALL_PROBE_CHANNELS_FROZEN"
HOLD_NO_SCORABLE_CHUTES = "HOLD_NO_SCORABLE_CHUTES"
HOLD_ALL_CANDIDATES_OOD = "HOLD_ALL_CANDIDATES_OOD"
HOLD_MISSING_SCALER = "HOLD_SCALER_NOT_CALIBRATED"

CAUTION_OOD_ISOLATED = "CAUTION_OOD_TELEMETRY_ISOLATED"

CAUTION_CODES: frozenset[str] = frozenset(
    {
        REASON_FROZEN_CHANNEL,
        REASON_SPIKE_FILTERED,
        REASON_DRIFT_WATCH,
        REASON_NON_FINITE,
        CAUTION_OOD_ISOLATED,
    }
)


@dataclass(frozen=True)
class ReplayConfig:
    """Tunable channel-health, hold-policy, and performance gate parameters."""

    window: int = 16
    frozen_run_length: int = 5
    frozen_range_rel_tol: float = 1e-9
    spike_k: float = 6.0
    spike_rel_floor: float = 0.05
    drift_min_samples: int = 8
    drift_strength_threshold: float = 2.0
    drift_high_strength: float = 2.4
    drift_high_monotonic_fraction: float = 0.85
    drift_min_monotonic_fraction: float = 0.7
    failure_ratio_hold: float = 0.5
    hold_on_high_drift: bool = True
    z_clip: float = 1000.0
    alert_timeline_limit: int = 200
    # Performance gates ("previous version" caps); the streaming replay path is
    # designed to stay far inside these limits.
    p95_latency_limit_ms: float = 50.0
    peak_memory_limit_mb: float = 256.0
    min_throughput_conditions_per_sec: float = 5000.0

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "ReplayConfig":
        if not raw:
            return cls()
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        kwargs: dict[str, Any] = {}
        for key, value in raw.items():
            norm_key = str(key).replace("-", "_")
            if norm_key in known and value is not None:
                try:
                    kwargs[norm_key] = type(getattr(cls(), norm_key))(value)
                except (TypeError, ValueError):
                    continue
        return cls(**kwargs)


@dataclass(frozen=True)
class ChannelEvent:
    """One channel observation's health verdict for a single replay frame."""

    chute_id: str
    feature: str
    seq: int
    timestamp_utc: str | None
    value: float
    state: str  # OK | FROZEN | SPIKE_FILTERED | DRIFT_WATCH | DRIFT_HIGH | CORRUPT
    frozen: bool = False
    spike: bool = False
    drift_alert: bool = False
    drift_severity: str | None = None  # WATCH | HIGH
    usable_value: float = 0.0
    mask_channel: bool = False
    slope_per_hour: float = 0.0
    trend_strength: float = 0.0
    reason_codes: tuple[str, ...] = field(default_factory=tuple)
    detail: str = ""

    @property
    def channel_key(self) -> str:
        return f"{self.chute_id}:{self.feature}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "chute_id": self.chute_id,
            "feature": self.feature,
            "seq": self.seq,
            "timestamp_utc": self.timestamp_utc,
            "value": self.value,
            "state": self.state,
            "frozen": self.frozen,
            "spike": self.spike,
            "drift_alert": self.drift_alert,
            "drift_severity": self.drift_severity,
            "usable_value": self.usable_value,
            "mask_channel": self.mask_channel,
            "slope_per_hour": round(self.slope_per_hour, 6),
            "trend_strength": round(self.trend_strength, 4),
            "reason_codes": list(self.reason_codes),
            "detail": self.detail,
            "channel_key": self.channel_key,
        }


@dataclass(frozen=True)
class HoldDecision:
    """System verdict on whether recommendation should be suspended, with auditable reasons."""

    scope: str  # query | replay_run | frame
    subject_id: str
    held: bool
    status: str  # RECOMMEND | RECOMMEND_WITH_CAUTION | HOLD
    reason_codes: tuple[str, ...] = field(default_factory=tuple)
    reasons: tuple[str, ...] = field(default_factory=tuple)
    evidence: Mapping[str, Any] = field(default_factory=dict)
    timestamp_utc: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "subject_id": self.subject_id,
            "held": self.held,
            "status": self.status,
            "reason_codes": list(self.reason_codes),
            "reasons": list(self.reasons),
            "evidence": dict(self.evidence),
            "timestamp_utc": self.timestamp_utc,
        }


@dataclass(frozen=True)
class FrameReplaySummary:
    """Compact per-frame outcome retained only for the final frame / diagnostics."""

    seq: int
    timestamp_utc: str | None
    ranked_ids: tuple[str, ...]
    final_slate_ids: tuple[str, ...]
    excluded_ids: tuple[str, ...]
    scored_count: int
    ood_ids: tuple[str, ...]
    frozen_channels: tuple[str, ...]
    spike_channels: tuple[str, ...]
    drift_alerts: tuple[ChannelEvent, ...]
    corrupt_channels: tuple[str, ...]
    hold: HoldDecision
    final_slate: tuple[Any, ...] = ()
    excluded_by_window: tuple[Any, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "timestamp_utc": self.timestamp_utc,
            "ranked_ids": list(self.ranked_ids),
            "final_slate_ids": list(self.final_slate_ids),
            "excluded_ids": list(self.excluded_ids),
            "scored_count": self.scored_count,
            "ood_ids": list(self.ood_ids),
            "frozen_channels": list(self.frozen_channels),
            "spike_channels": list(self.spike_channels),
            "drift_alerts": [e.to_dict() for e in self.drift_alerts],
            "corrupt_channels": list(self.corrupt_channels),
            "hold": self.hold.to_dict(),
            "final_slate": [
                item.to_dict() if hasattr(item, "to_dict") else dict(item)
                for item in self.final_slate
            ],
            "excluded_by_window": [
                item.to_dict() if hasattr(item, "to_dict") else dict(item)
                for item in self.excluded_by_window
            ],
        }


@dataclass(frozen=True)
class ReplayLatencyStats:
    """Frame processing latency percentiles in milliseconds."""

    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean_ms": round(self.mean_ms, 6),
            "p50_ms": round(self.p50_ms, 6),
            "p95_ms": round(self.p95_ms, 6),
            "p99_ms": round(self.p99_ms, 6),
            "max_ms": round(self.max_ms, 6),
        }


@dataclass(frozen=True)
class ReplayReport:
    """Aggregate peak-replay result with throughput, resource gates, and hold audit trail."""

    scenario_id: str
    frames_processed: int
    conditions_processed: int
    feature_observations: int
    elapsed_seconds: float
    throughput_frames_per_second: float
    throughput_conditions_per_second: float
    latency: ReplayLatencyStats
    peak_rss_mb: float
    config: ReplayConfig
    gates_passed: bool
    gate_violations: tuple[str, ...]
    frames_held: int
    frames_with_caution: int
    hold_events: tuple[HoldDecision, ...]
    channel_totals: Mapping[str, int]
    drift_alert_summary: tuple[Mapping[str, Any], ...]
    final_frame: FrameReplaySummary | None
    final_hold_decision: HoldDecision | None
    baseline_limits: Mapping[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "frames_processed": self.frames_processed,
            "conditions_processed": self.conditions_processed,
            "feature_observations": self.feature_observations,
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "throughput_frames_per_second": round(self.throughput_frames_per_second, 2),
            "throughput_conditions_per_second": round(
                self.throughput_conditions_per_second, 2
            ),
            "latency_ms": self.latency.to_dict(),
            "p95_latency_ms": self.latency.p95_ms,
            "peak_rss_mb": round(self.peak_rss_mb, 2),
            "baseline_limits": dict(self.baseline_limits),
            "gates_passed": self.gates_passed,
            "gate_violations": list(self.gate_violations),
            "frames_held": self.frames_held,
            "frames_with_caution": self.frames_with_caution,
            "hold_decisions": [d.to_dict() for d in self.hold_events],
            "hold_events": [d.to_dict() for d in self.hold_events],
            "channel_totals": dict(self.channel_totals),
            "drift_alert_summary": [dict(item) for item in self.drift_alert_summary],
            "final_frame": self.final_frame.to_dict() if self.final_frame else None,
            "final_hold_decision": (
                self.final_hold_decision.to_dict() if self.final_hold_decision else None
            ),
            "config": {
                "window": self.config.window,
                "frozen_run_length": self.config.frozen_run_length,
                "spike_k": self.config.spike_k,
                "drift_min_samples": self.config.drift_min_samples,
                "drift_strength_threshold": self.config.drift_strength_threshold,
                "drift_high_strength": self.config.drift_high_strength,
                "failure_ratio_hold": self.config.failure_ratio_hold,
            },
        }
