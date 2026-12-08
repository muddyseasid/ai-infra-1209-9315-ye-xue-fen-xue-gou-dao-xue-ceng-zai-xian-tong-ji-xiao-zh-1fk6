# 野雪粉雪沟道精排与雪层打散及雪崩窗重排引擎设计文档

## 1. 项目定位与核心目标

- 应用领域：AI/ML - 搜索与推荐（精排重排与多样性-时效约束）
- 工程定位：面向高山滑雪向导团队的离线自足纯标准库精排与重排引擎，完成向导安全准入、雪层特征稳健标准化、批不变概率校准与分布外拒识、坡向配额打散、午后湿雪雪崩半开窗剔除及策略版本联动。
- 目标场景：高山向导在午后出行前提交团队装备状态与候选粉雪沟道遥测队列，系统输出兼具坡向均衡性、地形陷阱分散性且严格避开高危太阳辐射湿雪雪崩时间窗的可执行终排单与可验证审计日志。

## 2. 系统模块划分与调用入口

| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `skier_pref_prep` | 向导资质、457kHz 信标电量/气囊压力校验与沟道候选隔离 | `SkierPrefPrepService.prepare_batch` | `src/backcountry_chute_rank/skier_pref_prep/service.py` | `tests/test_skier_pref_prep.py` |
| `snowpack_welford_norm` | 雪层板密度、风载指数与坡度 Welford 单趟在线归约及冻结批不变标准化 | `SnowpackWelfordNormService.fit_reference` / `transform_batch` | `src/backcountry_chute_rank/snowpack_welford_norm/service.py` | `tests/test_snowpack_welford_norm.py` |
| `chute_match_ranker` | 批不变单样本精排、平移 LogSumExp/Softmax、温度缩放 ECE 与 Helmholtz 自由能拒识 | `ChuteMatchRankerService.score_batch` / `POST /api/rank` | `src/backcountry_chute_rank/chute_match_ranker/service.py` | `tests/test_chute_match_ranker.py` |
| `slab_div_mix` | N/E/S/W 坡向与地形陷阱滑动窗打散、Decimal 最大余额配额守恒分配 | `SlabDivMixService.scatter` | `src/backcountry_chute_rank/slab_div_mix/service.py` | `tests/test_slab_div_mix.py` |
| `avalanche_win_rerank` | UTC 半开区间 `[start, end)` 湿雪雪崩窗剔除与新雪沉积半衰期重排 | `AvalancheWinRerankService.rerank` | `src/backcountry_chute_rank/avalanche_win_rerank/service.py` | `tests/test_avalanche_win_rerank.py` |
| `chute_policy_vault` | SQLite WAL 事务乐观锁策略发布/回滚与 `config_hash` 下游失效广播 | `POST /api/policy/publish` / `POST /api/policy/rollback` | `src/backcountry_chute_rank/chute_policy_vault/service.py` | `tests/test_chute_policy_vault.py` |
| `couloir_rank_journal` | SHA-256 哈希链排单账本、篡改检出与临时文件 `fsync` 原子导出 | `GET /api/journal` / `export_journal_atomic` | `src/backcountry_chute_rank/couloir_rank_journal/service.py` | `tests/test_couloir_rank_journal.py` |
| `chute_ranking_eval` | 离线 NDCG@k（含空相关集保护）、ILD@k、安全窗精确率与校准误差对比、每查询暂缓推荐理由与回放性能汇总 | `CLI eval` / `POST /api/eval` | `src/backcountry_chute_rank/chute_ranking_eval/service.py` | `tests/test_chute_ranking_eval.py` |
| `snowpack_replay` | 高峰流式雪况回放：滚动稳健通道健康（冻住掩码/尖峰缩尾/弱层慢漂移）、系统自动暂缓推荐与理由审计、P95/RSS/吞吐门限基准 | `SnowConditionReplayer` / `PeakReplayBenchmark` / `CLI bench` / `CLI fault-replay` / `CLI fuzz` | `src/backcountry_chute_rank/snowpack_replay/`（兼容入口 `fault_replay.py`、`telemetry_replay.py`） | `tests/test_snowpack_replay.py` |

## 3. 关键边界条件与防错设计

| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 极端 Logits 指数计算 | 大正负 Logits 引发 `exp` 上溢 `Inf` 或全零下溢 `NaN` | 减去活跃位点最大缩放值后计算平移 LogSumExp/Softmax，全掩码行安全归零并对照高精度 Decimal 基准 | `src/backcountry_chute_rank/chute_match_ranker/service.py` | `tests/test_chute_match_ranker.py::TestChuteMatchRanker::test_shifted_logsumexp_and_softmax_match_decimal_oracle_at_plus_minus_500` |
| 大常数基准偏移与零方差特征 | `E[x^2]-E[x]^2` 灾难性抵消导致负方差或常数雪层特征除零 | 采用 Welford 单趟均值-二阶中心矩递推，将 `eps=1e-8` 置于 `sqrt(var + eps)` 内部并标记零方差特征 | `src/backcountry_chute_rank/snowpack_welford_norm/service.py` | `tests/test_snowpack_welford_norm.py::TestSnowpackWelfordNorm::test_large_offset_avoids_catastrophic_cancellation` |
| 传感器异常毛刺与未校准自信度 | 未校准概率将分布外异常遥测放行进终排单 | 温度缩放降低 ECE 后结合 Helmholtz 自由能阈值及特征 L2 范数上限显式拒识 | `src/backcountry_chute_rank/chute_match_ranker/service.py` | `tests/test_chute_match_ranker.py::TestChuteMatchRanker::test_helmholtz_free_energy_rejects_ood_telemetry_spike` |
| 混合填充批次推理漂移 | 短样本与填充槽拼批时受同伴统计污染导致得分变化 | 冻结基准 Welford 统计并在精排打分阶段严格单样本独立计算、忽略掩码槽位 | `src/backcountry_chute_rank/chute_match_ranker/service.py` | `tests/test_chute_match_ranker.py::TestChuteMatchRanker::test_batch_invariance_single_vs_mixed_padded_batch` |
| 坡向配额舍入尾差 | 各自四舍五入造成配额之和偏离目标席位总数 | 基于 `Decimal` 向下取整后按最大余额与权重确定性补足差额，严格守恒 | `src/backcountry_chute_rank/slab_div_mix/service.py` | `tests/test_slab_div_mix.py::TestSlabDivMix::test_largest_remainder_conserves_exact_total_across_slate_sizes` |
| 雪崩窗端点跨时区归属 | 相邻雪崩窗在整点交界重复剔除或遗漏 | 所有时间戳先归一至 UTC，严格判定 `start_utc <= dispatch_utc < end_utc` 半开区间 | `src/backcountry_chute_rank/avalanche_win_rerank/service.py` | `tests/test_avalanche_win_rerank.py::TestAvalancheWinRerank::test_adjacent_windows_and_mixed_timezone_offsets_no_overlap_no_gap` |
| 并发策略写入覆盖与缓存陈旧 | 陈旧版本发布覆盖新版或更新策略后下游继续复用旧缓存 | SQLite `BEGIN IMMEDIATE` 校验 `expected_version` 拒绝陈旧提交，同时广播新 `config_hash` 立即清空精排、重排与账本摘要缓存 | `src/backcountry_chute_rank/chute_policy_vault/service.py` | `tests/test_chute_policy_vault.py::TestChutePolicyVault::test_stale_expected_version_rejected_without_overwriting_active` |
| 单条极端读数数值溢出拖垮整批 | `1e308` 级有限读数经 Welford 缩放变为 `inf`，加权与 Helmholtz 公式产生 NaN 并抛出，同批其他沟道全部出不了分 | z-score 硬裁剪 + 非有限折叠、`score_batch` 单沟道异常隔离为 OOD 兜底、回放链路使用关闭缓存的无界增长实例 | `src/backcountry_chute_rank/chute_match_ranker/service.py` | `tests/test_snowpack_replay.py::TestFrozenChannelScoring::test_batch_with_inf_and_nan_extremes_keeps_normal_chute` |
| 探头冻住连报恒值 | 单通道卡死若连累整查询降权，其他读数的正常变化无法反映到分数 | 滚动恒值运行检测 → 仅掩码该通道并按绝对权重质量重归一化，其余通道照常计分并在报告留 `FROZEN_PROBE_CHANNEL_STUCK_CONSTANT` | `src/backcountry_chute_rank/snowpack_replay/channel_health.py` | `tests/test_snowpack_replay.py::TestFrozenChannelScoring` / `TestReplayerHoldDecisions` |
| 严滤尖峰误封与弱层慢失稳漏检 | 硬阈值滤除爆破尖峰虽少误封，却会把弱层通道每步很小的持续斜坡一起抹平 | MAD 稳健缩尾（尖峰不封沟）+ 单调运行守卫（斜坡不被当尖峰）+ OLS 趋势强度检测，HIGH 漂移由策略自动 `HOLD_WEAK_LAYER_SLOW_DESTABILIZATION` 并在评测报告给出中英文理由 | `src/backcountry_chute_rank/snowpack_replay/{channel_health,hold_policy}.py` | `tests/test_snowpack_replay.py::TestChannelHealth::test_slow_hoar_ramp_triggers_high_drift_but_no_spike` |
| 高峰回放性能与内存回归 | 逐帧重跑完整排单或缓存按帧时间戳无限增长会使 P95/内存超过上一版 | 流式单遍处理、有界 deque/延迟数组、回放专用缓存关闭的 ranker/reranker；报告 P95/RSS/吞吐并对照上一版门限判定 | `src/backcountry_chute_rank/snowpack_replay/service.py` / `benchmark.py` | `tests/test_snowpack_replay.py::TestPeakBenchmark` |

## 4. 核心一致性与工程不变式

- **依赖拓扑无环与物理隔离**：8 个业务子包通过各自的 `contracts.py` 暴露只读数据结构，顶层 `pipeline.py` 串联各阶段 `service`，子包之间不存在反向依赖或内部私有文件穿透。
- **版本单调与缓存联动一致性**：`chute_policy_vault` 每次发布或回滚均产生唯一的规范化 SHA-256 `config_hash`，并通过注册回调同步更新 `chute_match_ranker`、`avalanche_win_rerank` 与 `couloir_rank_journal` 的失效键，确保不会出现跨版本混算或日志绑定错配。
- **存储降级可用性**：当持久化数据库父路径不可写时，`ChuteVaultStore` 自动回退至原子 JSON 或内存存储并暴露 `storage_mode` 与 `degraded_reason`，保证核心排单链路与链式校验在受限环境下仍可正常运行。

## 5. 当前范围与运行边界

- 纯 Python 3.11 标准库离线运行，不依赖第三方包、外部模型权重或在线气象接口。
- 已知非目标范围：不包含实时气象雷达遥测流式接入与 GPU 神经网络在线梯度反传训练，仅聚焦离线基准校准与确定性在线精排重排服务。
