"""Deterministic recommendation-hold policy with auditable reason codes.

The system itself decides when to suspend recommendations.  Every verdict
carries machine-readable ``reason_codes`` plus human-readable Chinese reasons so
the offline evaluation report can point an operator at exactly why a query or
replay run was held.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .contracts import (
    CAUTION_OOD_ISOLATED,
    HOLD_ALL_CANDIDATES_OOD,
    HOLD_ALL_PROBES_FROZEN,
    HOLD_NO_SCORABLE_CHUTES,
    HOLD_TELEMETRY_UNRELIABLE,
    HOLD_WEAK_LAYER_DRIFT,
    REASON_DRIFT_HIGH,
    REASON_DRIFT_WATCH,
    REASON_FROZEN_CHANNEL,
    REASON_NON_FINITE,
    REASON_SPIKE_FILTERED,
    STATUS_HOLD,
    STATUS_RECOMMEND,
    STATUS_RECOMMEND_CAUTION,
    ChannelEvent,
    HoldDecision,
    ReplayConfig,
)


@dataclass(frozen=True)
class FrameAssessment:
    """Aggregated channel-health + ranking outcome for one replay frame/query."""

    events: tuple[ChannelEvent, ...] = ()
    scored_count: int = 0
    eligible_count: int = 0
    ood_count: int = 0
    known_channel_count: int = 0
    final_slate_ids: tuple[str, ...] = ()

    @property
    def frozen_channels(self) -> tuple[ChannelEvent, ...]:
        return tuple(e for e in self.events if e.frozen)

    @property
    def spike_channels(self) -> tuple[ChannelEvent, ...]:
        return tuple(e for e in self.events if e.spike)

    @property
    def corrupt_channels(self) -> tuple[ChannelEvent, ...]:
        return tuple(e for e in self.events if e.state == "CORRUPT")

    @property
    def drift_alerts(self) -> tuple[ChannelEvent, ...]:
        return tuple(e for e in self.events if e.drift_alert)

    @property
    def high_drift_alerts(self) -> tuple[ChannelEvent, ...]:
        return tuple(e for e in self.events if e.drift_alert and e.drift_severity == "HIGH")

    @property
    def bad_channel_ratio(self) -> float:
        """Frozen/corrupt channels over all observed channels (spikes are healed)."""
        total = max(1, self.known_channel_count or len(self.events))
        bad = len(self.frozen_channels) + len(self.corrupt_channels)
        return bad / total


class RecommendationHoldPolicy:
    """Turns a frame assessment into a ``HoldDecision``."""

    def __init__(self, config: ReplayConfig | None = None) -> None:
        self.config = config or ReplayConfig()

    def evaluate(
        self,
        assessment: FrameAssessment,
        *,
        scope: str = "frame",
        subject_id: str = "frame",
        timestamp_utc: str | None = None,
    ) -> HoldDecision:
        cfg = self.config
        codes: list[str] = []
        reasons: list[str] = []
        evidence: dict[str, Any] = {
            "scored_count": assessment.scored_count,
            "eligible_count": assessment.eligible_count,
            "ood_count": assessment.ood_count,
            "known_channel_count": assessment.known_channel_count,
            "frozen_channels": [e.channel_key for e in assessment.frozen_channels],
            "spike_channels": [e.channel_key for e in assessment.spike_channels],
            "corrupt_channels": [e.channel_key for e in assessment.corrupt_channels],
            "drift_alerts": [
                {
                    "channel": e.channel_key,
                    "severity": e.drift_severity,
                    "strength": round(e.trend_strength, 3),
                    "slope_per_hour": round(e.slope_per_hour, 5),
                }
                for e in assessment.drift_alerts
            ],
            "bad_channel_ratio": round(assessment.bad_channel_ratio, 4),
            "final_slate_ids": list(assessment.final_slate_ids),
        }

        held = False

        # 1) No chute could be scored at all -> cannot recommend anything.
        if assessment.scored_count <= 0:
            held = True
            codes.append(HOLD_NO_SCORABLE_CHUTES)
            reasons.append(
                "没有任何沟道产出有效分数（全部通道缺失或打分被隔离），系统暂缓推荐。"
            )

        # 2) Every candidate was OOD-rejected (extreme telemetry / energy gate).
        if assessment.eligible_count <= 0 and assessment.ood_count > 0:
            held = True
            codes.append(HOLD_ALL_CANDIDATES_OOD)
            reasons.append(
                f"全部 {assessment.ood_count} 条沟道均被分布外拒识，"
                "当前雪况遥测超出可信范围，系统暂缓推荐。"
            )

        # 3) High-confidence slow weak-layer destabilization on a tracked chute.
        high_alerts = assessment.high_drift_alerts
        if cfg.hold_on_high_drift and high_alerts:
            if high_alerts:
                held = True
                codes.append(HOLD_WEAK_LAYER_DRIFT)
                top = max(high_alerts, key=lambda e: e.trend_strength)
                affected = sorted({e.chute_id for e in high_alerts})
                reasons.append(
                    "检测到弱层通道的缓慢持续失稳（非单次尖峰）："
                    + "；".join(
                        f"{e.channel_key} 趋势强度 {e.trend_strength:.2f} "
                        f"({e.drift_severity})"
                        for e in high_alerts[:5]
                    )
                    + f"。受影响沟道 {affected}，系统暂缓推荐并要求人工复核雪层。"
                )
                evidence["primary_drift_channel"] = top.channel_key

        # 4) Telemetry channel failure ratio too high -> data not trustworthy.
        if assessment.known_channel_count > 0 and (
            assessment.bad_channel_ratio >= cfg.failure_ratio_hold
        ):
            held = True
            codes.append(HOLD_TELEMETRY_UNRELIABLE)
            reasons.append(
                f"{assessment.bad_channel_ratio:.0%} 的遥测通道冻住或损坏"
                f"（阈值 {cfg.failure_ratio_hold:.0%}），校准输入不可靠，系统暂缓推荐。"
            )

        # 5) Every observed probe channel frozen -> no live signal at all.
        if (
            assessment.known_channel_count > 0
            and len(assessment.frozen_channels) >= assessment.known_channel_count
        ):
            held = True
            codes.append(HOLD_ALL_PROBES_FROZEN)
            reasons.append("全部探头通道连续上报恒值（探头冻住），无有效实时雪况，系统暂缓推荐。")

        # 6) Non-blocking cautions: degraded but still actionable slate.
        caution_codes: list[str] = []
        caution_reasons: list[str] = []
        if assessment.frozen_channels and HOLD_ALL_PROBES_FROZEN not in codes:
            keys = [e.channel_key for e in assessment.frozen_channels]
            caution_codes.append(REASON_FROZEN_CHANNEL)
            caution_reasons.append(
                f"冻住通道已按单通道隔离并以其余通道重新归一化计分：{keys[:6]}。"
            )
        if assessment.spike_channels:
            keys = [e.channel_key for e in assessment.spike_channels]
            caution_codes.append(REASON_SPIKE_FILTERED)
            caution_reasons.append(
                f"爆破尖峰已做稳健缩尾过滤，未因此误封沟道：{keys[:6]}。"
            )
        watch = [e for e in assessment.drift_alerts if e.drift_severity != "HIGH"]
        if watch and HOLD_WEAK_LAYER_DRIFT not in codes:
            caution_codes.append(REASON_DRIFT_WATCH)
            caution_reasons.append(
                "弱层缓慢失稳观察预警（未达暂缓阈值）："
                + "；".join(f"{e.channel_key} 强度 {e.trend_strength:.2f}" for e in watch[:5])
                + "。"
            )
        if assessment.corrupt_channels:
            caution_codes.append(REASON_NON_FINITE)
            caution_reasons.append(
                f"发现非有限读数并屏蔽对应通道："
                f"{[e.channel_key for e in assessment.corrupt_channels][:6]}。"
            )
        if assessment.ood_count > 0 and not (
            assessment.eligible_count <= 0 and assessment.ood_count > 0
        ):
            caution_codes.append(CAUTION_OOD_ISOLATED)
            caution_reasons.append(
                f"{assessment.ood_count} 条极端/分布外沟道已单条隔离（OOD 拒识），"
                "其余沟道正常出分并组成推荐名单。"
            )

        if held:
            status = STATUS_HOLD
            # Keep caution codes as supporting evidence but the hold codes lead.
            all_codes = tuple(dict.fromkeys(codes + caution_codes))
            all_reasons = tuple(reasons + caution_reasons)
        elif caution_codes:
            status = STATUS_RECOMMEND_CAUTION
            all_codes = tuple(dict.fromkeys(caution_codes))
            all_reasons = tuple(caution_reasons)
        else:
            status = STATUS_RECOMMEND
            all_codes = ()
            all_reasons = ()

        return HoldDecision(
            scope=scope,
            subject_id=subject_id,
            held=held,
            status=status,
            reason_codes=all_codes,
            reasons=all_reasons,
            evidence=evidence,
            timestamp_utc=timestamp_utc,
        )


def summarize_drift_alerts(events: Sequence[ChannelEvent]) -> tuple[dict[str, Any], ...]:
    """Compact per-channel drift summary for the aggregate replay report."""
    summary: dict[tuple[str, str], dict[str, Any]] = {}
    for event in events:
        if not event.drift_alert:
            continue
        key = (event.chute_id, event.feature)
        bucket = summary.setdefault(
            key,
            {
                "chute_id": event.chute_id,
                "feature": event.feature,
                "max_strength": 0.0,
                "severity": "WATCH",
                "last_slope_per_hour": 0.0,
                "frames": 0,
            },
        )
        bucket["frames"] += 1
        bucket["max_strength"] = max(bucket["max_strength"], round(event.trend_strength, 4))
        bucket["last_slope_per_hour"] = round(event.slope_per_hour, 6)
        if event.drift_severity == "HIGH":
            bucket["severity"] = "HIGH"
    return tuple(summary.values())
