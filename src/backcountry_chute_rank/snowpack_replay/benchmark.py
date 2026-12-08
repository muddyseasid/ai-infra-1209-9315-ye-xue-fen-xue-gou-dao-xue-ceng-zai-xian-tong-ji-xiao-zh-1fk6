"""Peak-replay benchmark facade: synthetic workload + streaming replayer + gate report."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..avalanche_win_rerank import AvalancheWinRerankService
from ..chute_match_ranker import ChuteMatchRankerService
from ..skier_pref_prep import SkierPrefPrepService
from ..slab_div_mix import SlabDivMixService
from ..snowpack_welford_norm import SnowpackWelfordNormService
from .contracts import ReplayConfig, ReplayReport
from .service import SnowConditionReplayer, iter_synthetic_frames


class PeakReplayBenchmark:
    """Run the high-rate peak replay workload and return the gate-checked report."""

    def __init__(
        self,
        norm_service: SnowpackWelfordNormService | None = None,
        *,
        prep_service: SkierPrefPrepService | None = None,
        mix_service: SlabDivMixService | None = None,
        rerank_service: AvalancheWinRerankService | None = None,
        ranker: ChuteMatchRankerService | None = None,
        config: ReplayConfig | Mapping[str, Any] | None = None,
    ) -> None:
        self.norm_service = norm_service or SnowpackWelfordNormService()
        if self.norm_service.state is None:
            from pathlib import Path

            import json

            root = Path(__file__).resolve().parents[3]
            seed = json.loads(
                (root / "configs/chute_seed.json").read_text(encoding="utf-8")
            )
            self.norm_service.fit_reference(seed["reference_snowpack_samples"])
        self.replayer = SnowConditionReplayer(
            self.norm_service,
            prep_service=prep_service,
            mix_service=mix_service,
            rerank_service=rerank_service,
            ranker=ranker,
            config=config,
        )

    def run(
        self,
        *,
        frame_count: int = 3000,
        chute_count: int = 12,
        scenario: str = "mixed",
        seed: int = 20260215,
        candidates_payload: Mapping[str, Any] | None = None,
        frames: Sequence[Mapping[str, Any]] | None = None,
        config_overrides: Mapping[str, Any] | None = None,
        scenario_id: str | None = None,
        dispatch_utc: str | None = None,
        temperature: float | None = None,
    ) -> ReplayReport:
        if frames is None:
            frame_iter = iter_synthetic_frames(
                frame_count=frame_count,
                chute_count=chute_count,
                scenario=scenario,
                seed=seed,
                candidates_payload=candidates_payload,
            )
            resolved_id = scenario_id or f"peak-{scenario}-{frame_count}"
        else:
            frame_iter = iter(frames)
            resolved_id = scenario_id or "peak-custom-frames"

        if candidates_payload is None:
            from pathlib import Path

            import json

            root = Path(__file__).resolve().parents[3]
            candidates_payload = json.loads(
                (root / "sample_data/couloir_candidates_normal.json").read_text(
                    encoding="utf-8"
                )
            )

        return self.replayer.run(
            frame_iter,
            candidates_payload=candidates_payload,
            dispatch_utc=dispatch_utc,
            temperature=temperature,
            scenario_id=resolved_id,
            config_overrides=config_overrides,
        )


def run_peak_replay(
    *,
    frame_count: int = 3000,
    chute_count: int = 12,
    scenario: str = "mixed",
    seed: int = 20260215,
    candidates_payload: Mapping[str, Any] | None = None,
    frames: Sequence[Mapping[str, Any]] | None = None,
    config: ReplayConfig | Mapping[str, Any] | None = None,
    config_overrides: Mapping[str, Any] | None = None,
    norm_service: SnowpackWelfordNormService | None = None,
    pipeline: Any = None,
) -> ReplayReport:
    """One-call peak replay entry point used by the CLI and hidden harnesses."""
    if pipeline is not None:
        benchmark = PeakReplayBenchmark(
            pipeline.norm_service,
            prep_service=pipeline.prep_service,
            mix_service=pipeline.mix_service,
            rerank_service=getattr(pipeline, "replay_reranker", None)()
            if hasattr(pipeline, "replay_reranker")
            else pipeline.rerank_service,
            ranker=getattr(pipeline, "replay_ranker", None)()
            if hasattr(pipeline, "replay_ranker")
            else ChuteMatchRankerService(
                config_hash=pipeline.policy_vault.get_active_policy().config_hash,
                temperature=pipeline.policy_vault.get_active_policy().temperature,
                energy_ood_threshold=pipeline.policy_vault.get_active_policy().energy_ood_threshold,
                zscore_norm_ood_limit=pipeline.policy_vault.get_active_policy().zscore_norm_ood_limit,
                weights=pipeline.policy_vault.get_active_policy().scoring_weights,
                enable_cache=False,
            ),
            config=config,
        )
    else:
        benchmark = PeakReplayBenchmark(norm_service, config=config)
    return benchmark.run(
        frame_count=frame_count,
        chute_count=chute_count,
        scenario=scenario,
        seed=seed,
        candidates_payload=candidates_payload,
        frames=frames,
        config_overrides=config_overrides,
    )
