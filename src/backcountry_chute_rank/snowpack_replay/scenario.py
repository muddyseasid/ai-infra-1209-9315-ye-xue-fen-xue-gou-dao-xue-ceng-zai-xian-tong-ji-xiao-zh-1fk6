"""Load and normalize snow-condition replay scenarios from JSON payloads.

Accepted shapes (all flexible so offline eval fixtures and CLI scenario files
written by different producers work unchanged)::

    {"frames": [{"ts": "...", "readings": {"chute-1": {"hoar_layer_cm": 1.2}}}, ...]}
    {"telemetry": [{"timestamp": "...", "values": {...}}, ...]}
    {"series": {"chute-1": {"hoar_layer_cm": [1.0, 1.1, 1.2]}}}
    {"channels": {"chute-1": [{"ts": "...", "values": {...}}]}}

A flat feature mapping at frame level (``{"powder_depth_cm": ...}``) is treated
as a basin-wide probe applied to every catalog chute.
"""

from __future__ import annotations

from typing import Any, Iterator, Mapping, Sequence

from .contracts import DYNAMIC_FEATURES, SNOW_FEATURES

FRAME_TS_KEYS = ("ts", "timestamp", "time", "utc", "recorded_at", "observed_at")
FRAME_READING_KEYS = ("readings", "values", "metrics", "snowpack", "observations", "data", "snow")
SERIES_KEYS = (
    "frames",
    "telemetry",
    "telemetry_frames",
    "replay_frames",
    "sensor_frames",
    "snow_frames",
    "snow_series",
    "snow_conditions",
    "probe_series",
    "series",
    "channels",
)


def _pick(mapping: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _normalize_readings(raw_readings: Any, chute_ids: Sequence[str]) -> dict[str, dict[str, float]]:
    """Return ``{chute_id: {feature: value}}`` from the several accepted shapes."""
    if raw_readings is None:
        return {}
    if not isinstance(raw_readings, Mapping):
        return {}

    # Flat feature map -> basin-wide station applied to every chute.
    if all(key in SNOW_FEATURES or key in DYNAMIC_FEATURES for key in raw_readings.keys()):
        features = {
            str(k): float(v)
            for k, v in raw_readings.items()
            if k in SNOW_FEATURES and _is_number(v)
        }
        if features and all(k in SNOW_FEATURES for k in raw_readings):
            return {cid: dict(features) for cid in chute_ids}

    normalized: dict[str, dict[str, float]] = {}
    for chute_id, channel_map in raw_readings.items():
        cid = str(chute_id)
        if isinstance(channel_map, Mapping):
            feats = {
                str(f): float(v)
                for f, v in channel_map.items()
                if f in SNOW_FEATURES and _is_number(v)
            }
            if feats:
                normalized[cid] = feats
        elif _is_number(channel_map):
            # {chute_id: scalar} is not a feature map; ignore.
            continue
    return normalized


def _is_number(value: Any) -> bool:
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def frames_from_payload(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract normalized frame dicts ``{seq, ts, readings}`` from a bench/scenario payload."""
    raw_frames = _pick(payload, SERIES_KEYS)
    chute_ids: list[str] = []
    candidates = payload.get("candidates")
    if isinstance(candidates, list):
        chute_ids = [str(c.get("chute_id")) for c in candidates if isinstance(c, Mapping) and c.get("chute_id")]

    frames: list[dict[str, Any]] = []

    # Per-chute column series: {chute: {feature: [v, v, ...]}} or {chute: [frame, ...]}.
    if isinstance(raw_frames, Mapping) and not _looks_like_frame_list(raw_frames):
        max_len = 0
        per_chute: dict[str, list[dict[str, float]]] = {}
        ts_series: dict[str, list[str]] = {}
        for cid, body in raw_frames.items():
            if isinstance(body, Mapping) and all(
                isinstance(v, list) for v in body.values() if v is not None
            ):
                col_map: dict[str, list[float]] = {
                    str(f): [float(x) for x in values]
                    for f, values in body.items()
                    if f in SNOW_FEATURES and isinstance(values, list)
                }
                length = max((len(v) for v in col_map.values()), default=0)
                max_len = max(max_len, length)
                per_chute[str(cid)] = [
                    {f: col_map[f][i] for f in col_map if i < len(col_map[f])}
                    for i in range(length)
                ]
                ts_list = body.get("timestamps") or body.get("ts")
                if isinstance(ts_list, list):
                    ts_series[str(cid)] = [str(x) for x in ts_list]
            elif isinstance(body, list):
                per_chute[str(cid)] = [
                    {
                        str(f): float(v)
                        for f, v in frame.items()
                        if f in SNOW_FEATURES and _is_number(v)
                    }
                    if isinstance(frame, Mapping)
                    else {}
                    for frame in body
                ]
                max_len = max(max_len, len(per_chute[str(cid)]))
        for i in range(max_len):
            readings: dict[str, dict[str, float]] = {}
            ts = None
            for cid, rows in per_chute.items():
                if i < len(rows) and rows[i]:
                    readings[cid] = rows[i]
                if cid in ts_series and i < len(ts_series[cid]):
                    ts = ts_series[cid][i]
            if readings:
                frames.append({"seq": len(frames), "ts": ts, "readings": readings})
        return frames

    if isinstance(raw_frames, list):
        for idx, frame in enumerate(raw_frames):
            if not isinstance(frame, Mapping):
                continue
            ts = _pick(frame, FRAME_TS_KEYS)
            raw_readings = _pick(frame, FRAME_READING_KEYS)
            readings = _normalize_readings(raw_readings, chute_ids)
            # Frame may itself be a flat feature row.
            if not readings and all(k in SNOW_FEATURES for k in frame.keys()):
                readings = _normalize_readings(frame, chute_ids)
            if readings:
                frames.append(
                    {
                        "seq": int(frame.get("seq", idx)),
                        "ts": str(ts) if ts is not None else None,
                        "readings": readings,
                    }
                )
    return frames


def _looks_like_frame_list(mapping: Mapping[str, Any]) -> bool:
    """A series mapping keys are chute ids; a frame-list payload is a list anyway."""
    return False


def config_from_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    raw_config = payload.get("config") or payload.get("replay_config") or payload.get("hold_policy")
    if isinstance(raw_config, Mapping):
        return dict(raw_config)
    replay = payload.get("replay")
    if isinstance(replay, Mapping):
        return dict(replay)
    return {}


def iter_frame_readings(frames: Sequence[Mapping[str, Any]]) -> Iterator[dict[str, Any]]:
    for frame in frames:
        yield frame
