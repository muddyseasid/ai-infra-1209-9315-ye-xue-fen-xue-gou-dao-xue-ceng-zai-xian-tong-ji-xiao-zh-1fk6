"""Streaming per-channel health: frozen-probe detection, robust spike winsorization, slow drift.

All statistics are rolling and O(window) per observation with a bounded deque, so
peak replay memory stays flat as the number of frames grows.
"""

from __future__ import annotations

import math
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Sequence

from .contracts import (
    DESTABILIZING_SIGN,
    DYNAMIC_FEATURES,
    REASON_DRIFT_HIGH,
    REASON_DRIFT_WATCH,
    REASON_FROZEN_CHANNEL,
    REASON_NON_FINITE,
    REASON_SPIKE_FILTERED,
    ReplayConfig,
    ChannelEvent,
    WEAK_LAYER_FEATURES,
)


def robust_median(values: Sequence[float]) -> float:
    """Median of a non-empty numeric sequence."""
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return 0.5 * (float(ordered[mid - 1]) + float(ordered[mid]))


def robust_mad(values: Sequence[float], median: float | None = None) -> float:
    """Median absolute deviation around the median (unscaled)."""
    if not values:
        return 0.0
    med = robust_median(values) if median is None else float(median)
    return robust_median([abs(float(v) - med) for v in values])


def parse_timestamp_epoch(raw_ts: str | None) -> float | None:
    """Parse an ISO-8601 timestamp (Z or offset) to epoch seconds (UTC)."""
    if raw_ts is None:
        return None
    text = str(raw_ts).strip()
    if not text:
        return None
    try:
        normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).timestamp()
    except (ValueError, TypeError):
        return None


def parse_timestamp_hours(raw_ts: str | None, seq: int) -> tuple[str | None, float]:
    """Best-effort ISO timestamp -> (original text, relative frame clock).

    Returns a monotonically increasing clock in hours anchored at the first
    parseable timestamp seen by the tracker; callers that do not share tracker
    state fall back to one hour per frame index.
    """
    if raw_ts is None:
        return None, float(seq)
    epoch = parse_timestamp_epoch(raw_ts)
    if epoch is None:
        return str(raw_ts), float(seq)
    return str(raw_ts), epoch / 3600.0


def _ols_slope(points: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """Least-squares slope of y on x; returns (slope, x_span)."""
    n = len(points)
    if n < 2:
        return 0.0, 0.0
    sx = sum(p[0] for p in points)
    sy = sum(p[1] for p in points)
    sxx = sum(p[0] * p[0] for p in points)
    sxy = sum(p[0] * p[1] for p in points)
    denom = n * sxx - sx * sx
    if abs(denom) < 1e-18:
        return 0.0, points[-1][0] - points[0][0]
    slope = (n * sxy - sx * sy) / denom
    return slope, points[-1][0] - points[0][0]


def continues_monotone_run(
    buffer: Deque[tuple[float, float, float]],
    current_raw: float,
    *,
    lookback: int = 4,
    prior_run: int = 2,
) -> bool:
    """Whether the current move continues a pre-existing monotone run.

    A blast spike is a single isolated excursion whose preceding steps do not
    line up; the early phase of a slow weak-layer ramp already contains several
    same-direction steps (even when each step is large relative to a flat
    baseline's collapsed MAD).  Requiring ``prior_run`` consecutive same-sign
    *history* moves before the current jump avoids being fooled by tiny
    alternating noise beside a giant spike.
    """
    hist = [item[1] for item in list(buffer)[-(lookback + 1):]]
    if len(hist) < prior_run + 1:
        return False
    hist_diffs = [hist[i + 1] - hist[i] for i in range(len(hist) - 1)]
    last_prior = hist_diffs[-prior_run:]
    if any(d == 0.0 for d in last_prior):
        return False
    upward_run = all(d > 0.0 for d in last_prior)
    downward_run = all(d < 0.0 for d in last_prior)
    if not (upward_run or downward_run):
        return False
    current_step = current_raw - hist[-1]
    if upward_run and current_step > 0.0:
        return True
    if downward_run and current_step < 0.0:
        return True
    return False


class ChannelHealthTracker:
    """Tracks rolling health for every ``(chute_id, feature)`` probe channel."""

    def __init__(self, config: ReplayConfig | None = None) -> None:
        self.config = config or ReplayConfig()
        # key -> deque of (t_hours_relative, raw_value, clean_value)
        self._buffers: dict[tuple[str, str], Deque[tuple[float, float, float]]] = {}
        self._time_origin_epoch: float | None = None
        self._last_epoch: float | None = None
        self._hours_per_frame: float | None = None
        self.total_observations = 0
        self.frozen_events = 0
        self.spike_events = 0
        self.drift_events = 0
        self.corrupt_events = 0

    def _relative_hours(self, timestamp_utc: str | None, seq: int) -> tuple[str | None, float]:
        """Map a frame timestamp to hours since the tracker's first timestamp.

        Anchoring at the first observation avoids catastrophic cancellation in
        the OLS slope when absolute epoch hours (~4.4e4) are used as x.
        """
        iso_text = timestamp_utc
        epoch = parse_timestamp_epoch(timestamp_utc)
        if epoch is None:
            return iso_text, float(seq)
        if self._time_origin_epoch is None:
            self._time_origin_epoch = epoch
        if self._last_epoch is not None and epoch > self._last_epoch:
            dt_h = (epoch - self._last_epoch) / 3600.0
            if 0.0 < dt_h < 24.0:
                self._hours_per_frame = (
                    dt_h
                    if self._hours_per_frame is None
                    else 0.8 * self._hours_per_frame + 0.2 * dt_h
                )
        self._last_epoch = epoch
        return iso_text, (epoch - self._time_origin_epoch) / 3600.0

    def _buffer(self, chute_id: str, feature: str) -> Deque[tuple[float, float, float]]:
        key = (chute_id, feature)
        buf = self._buffers.get(key)
        if buf is None:
            buf = deque(maxlen=self.config.window)
            self._buffers[key] = buf
        return buf

    def observe(
        self,
        chute_id: str,
        feature: str,
        value: Any,  # type: ignore[name-defined]
        *,
        seq: int,
        timestamp_utc: str | None = None,
        t_hours: float | None = None,
    ) -> ChannelEvent:
        """Ingest one reading and return its health verdict."""
        cfg = self.config
        iso_ts, t = self._relative_hours(timestamp_utc, seq)
        self.total_observations += 1
        key = (chute_id, feature)
        buf = self._buffer(chute_id, feature)

        raw = float(value)
        base_detail = f"{chute_id}:{feature} seq={seq}"

        # --- Non-finite / corrupt reading: never let it touch statistics ---
        if not math.isfinite(raw):
            self.corrupt_events += 1
            clean = raw if math.isfinite(raw) else 0.0
            buf.append((t, raw if math.isfinite(raw) else 0.0, clean))
            return ChannelEvent(
                chute_id=chute_id,
                feature=feature,
                seq=seq,
                timestamp_utc=iso_ts,
                value=raw,
                state="CORRUPT",
                frozen=False,
                spike=False,
                drift_alert=False,
                usable_value=0.0,
                mask_channel=True,
                reason_codes=(REASON_NON_FINITE,),
                detail=f"{base_detail} non-finite reading {value!r}; channel masked",
            )

        # --- Frozen probe: a run of bit-identical (or near-constant) repeats ---
        frozen = False
        if len(buf) + 1 >= cfg.frozen_run_length:
            tail_raw = [item[1] for item in list(buf)[-(cfg.frozen_run_length - 1):]] + [raw]
            lo = min(tail_raw)
            hi = max(tail_raw)
            tol = cfg.frozen_range_rel_tol * max(1.0, abs(robust_median(tail_raw)))
            if hi == lo or (hi - lo) <= tol:
                frozen = True

        # --- Robust center/scale from the rolling window (including current) ---
        history_raw = [item[1] for item in buf] + [raw]
        med = robust_median(history_raw)
        mad = robust_mad(history_raw, median=med)
        robust_scale = 1.4826 * mad
        scale_floor = cfg.spike_rel_floor * max(1.0, abs(med))
        scale_eff = max(robust_scale, scale_floor, 1e-9)
        spike_threshold = cfg.spike_k * scale_eff
        deviation = abs(raw - med)

        spike = (not frozen) and len(history_raw) >= 5 and deviation > spike_threshold
        # Trend guard: a large move that continues a multi-step monotone run is
        # the onset of slow destabilization, not an isolated blast spike.
        if spike and continues_monotone_run(buf, raw):
            spike = False

        # Winsorized/clean value fed to calibration: isolated blast spikes are
        # clipped to the robust band instead of poisoning the z-score.
        if spike:
            self.spike_events += 1
            clean_value = med + math.copysign(min(deviation, spike_threshold), raw - med)
            state = "SPIKE_FILTERED"
            codes = [REASON_SPIKE_FILTERED]
            detail = (
                f"{base_detail} isolated robust spike dev={deviation:.3g} "
                f"> k*scale={spike_threshold:.3g}; winsorized to {clean_value:.3g}"
            )
        else:
            clean_value = raw
            state = "OK"
            codes: list[str] = []
            detail = ""

        if frozen:
            self.frozen_events += 1
            state = "FROZEN"
            codes = [REASON_FROZEN_CHANNEL]
            detail = (
                f"{base_detail} constant at {raw:.6g} for >= "
                f"{cfg.frozen_run_length} consecutive readings; channel masked"
            )
            # A frozen channel carries no new information; its clean series is
            # the constant so drift math cannot fire on it.
            clean_value = raw

        # --- Slow weak-layer destabilization on the cleaned series -----------
        drift_alert = False
        drift_severity: str | None = None
        slope = 0.0
        strength = 0.0
        monotonic_fraction = 0.0
        if feature in WEAK_LAYER_FEATURES and len(buf) + 1 >= cfg.drift_min_samples:
            clean_points = [(item[0], item[2]) for item in buf] + [(t, clean_value)]
            slope_per_x, span_x = _ols_slope(clean_points)
            clean_values = [p[1] for p in clean_points]
            clean_med = robust_median(clean_values)
            clean_mad = robust_mad(clean_values, median=clean_med)
            scale = max(1.4826 * clean_mad, 1e-9)
            if span_x > 0:
                total_change = slope_per_x * span_x
                strength = abs(total_change) / scale
                sign = DESTABILIZING_SIGN.get(feature, +1)
                diffs = [
                    (clean_values[i + 1] - clean_values[i]) * sign
                    for i in range(len(clean_values) - 1)
                ]
                positive = sum(1 for d in diffs if d > 0.0)
                monotonic_fraction = positive / len(diffs) if diffs else 0.0
                trending_up_bad = slope_per_x * sign > 0.0
                # x is relative hours when timestamps parse; otherwise frame
                # index and the tracker's estimated hours/frame converts it.
                slope = (
                    slope_per_x
                    if timestamp_utc is not None and parse_timestamp_epoch(timestamp_utc) is not None
                    else slope_per_x / max(1e-9, self._hours_per_frame or 1.0)
                )
                if (
                    trending_up_bad
                    and strength >= cfg.drift_strength_threshold
                    and monotonic_fraction >= cfg.drift_min_monotonic_fraction
                ):
                    drift_alert = True
                    self.drift_events += 1
                    if (
                        strength >= cfg.drift_high_strength
                        and monotonic_fraction >= cfg.drift_high_monotonic_fraction
                    ):
                        drift_severity = "HIGH"
                        state = "DRIFT_HIGH"
                        codes.append(REASON_DRIFT_HIGH)
                        detail = (
                            f"{base_detail} HIGH slow weak-layer drift on {feature}: "
                            f"slope={slope:.4g}/h over {span_x:.2f}h, "
                            f"strength={strength:.2f} robust-std, "
                            f"monotonic={monotonic_fraction:.2f}"
                        )
                    else:
                        drift_severity = "WATCH"
                        if state == "OK":
                            state = "DRIFT_WATCH"
                        codes.append(REASON_DRIFT_WATCH)
                        detail = (
                            f"{base_detail} slow weak-layer drift on {feature}: "
                            f"slope={slope:.4g}/h, strength={strength:.2f}, "
                            f"monotonic={monotonic_fraction:.2f}"
                        )

        buf.append((t, raw, clean_value))
        return ChannelEvent(
            chute_id=chute_id,
            feature=feature,
            seq=seq,
            timestamp_utc=iso_ts,
            value=raw,
            state=state,
            frozen=frozen,
            spike=spike,
            drift_alert=drift_alert,
            drift_severity=drift_severity,
            usable_value=clean_value,
            mask_channel=frozen or not math.isfinite(raw),
            slope_per_hour=slope,
            trend_strength=strength,
            reason_codes=tuple(codes),
            detail=detail,
        )

    def channel_count(self) -> int:
        return len(self._buffers)


__all__ = [
    "ChannelHealthTracker",
    "robust_median",
    "robust_mad",
    "parse_timestamp_hours",
    "DYNAMIC_FEATURES",
]
