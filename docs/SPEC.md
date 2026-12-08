# Backcountry Chute Rank 工程技术规格 (`SPEC.md`)

## 1. 数据结构与契约定义

### 1.1 向导档案 (`GuideProfile`)

| 字段 | 类型 | 约束与单位 | 说明 |
|---|---|---|---|
| `guide_id` | `str` | 非空字符串 | 高山向导唯一标识 |
| `cert_tier` | `int` | `1..4` | 向导资质等级（高于或等于沟道 `required_tier`） |
| `beacon_battery_pct` | `float` | `[0, 100]` 百分比 | 457kHz 雪崩信标剩余电量，陡坡/高梯级沟道要求 `>= min_beacon_battery_pct` |
| `beacon_freq_khz` | `int` | 必须为 `457` | 国际标准搜救信标频段 |
| `airbag_ready` | `bool` | 布尔 | 雪崩气囊触发器就绪状态 |
| `airbag_psi` | `float` | `>= 2000.0` PSI | 气瓶额定压力 |
| `party_size` | `int` | `1..12` | 队伍人数 |
| `preferred_pitch_deg` | `float` | `(0, max_pitch_deg]` | 偏好坡度（度） |
| `max_pitch_deg` | `float` | `< 75.0` | 最大可接受坡度（度） |
| `max_vertical_m` | `float` | `> 0` 米 | 单趟最大爬升/滑降落差 |

### 1.2 标准化雪层特征向量 (`NormalizedSnowpackVector`)

标准化雪层特征序列固定为：
`("powder_depth_cm", "slab_density_kg_m3", "wind_loading_index", "pitch_deg", "hoar_layer_cm", "solar_flux_wm2")`。

- Welford 单趟递推公式：
  - $\delta_n = x_n - \mu_{n-1}$
  - $\mu_n = \mu_{n-1} + \frac{\delta_n}{n}$
  - $M_{2,n} = M_{2,n-1} + \delta_n (x_n - \mu_n)$
  - $\sigma_\epsilon = \sqrt{\max(0, M_{2,N} / N) + \epsilon}$，其中 $\epsilon = 10^{-8}$。
- 当 $\max(0, M_{2,N} / N) \le 10^{-12}$ 时标记 `is_zero_variance = True` 并在向量诊断中附带 `ZERO_VAR_GUARD:<feature>`。

## 2. 核心数学公式与数值容限

### 2.1 平移数值稳定 LogSumExp 与 Softmax

对于温度参数 $T > 0$ 与有效掩码集合 $\mathcal{M}$：

$$
m = \max_{i \in \mathcal{M}} \left(\frac{z_i}{T}\right), \quad
\text{LSE}(z; T) = m + \ln \sum_{i \in \mathcal{M}} \exp\left(\frac{z_i}{T} - m\right)
$$

$$
p_i = \begin{cases}
\dfrac{\exp(z_i/T - m)}{\sum_{j \in \mathcal{M}} \exp(z_j/T - m)} & i \in \mathcal{M} \\
0 & i \notin \mathcal{M}
\end{cases}
$$

当 $\mathcal{M} = \varnothing$ 时返回全 `0.0` 向量。相对 80 位 `Decimal` 参考基准的最大绝对误差要求 `atol < 1e-6`（在含 $\pm 500$ 极端 Logits 下验证）。

### 2.2 温度校准 ECE 与 Helmholtz 自由能 OOD 拒识

- 期望校准误差（ECE）：将 $[0, 1]$ 划分为 $B$ 个等宽概率分桶，
  $$\text{ECE} = \sum_{b=1}^{B} \frac{|B_b|}{N} \left|\text{acc}(B_b) - \text{conf}(B_b)\right|$$
- Helmholtz 自由能（3 类隐状态 `class_logits`）：
  $$E(x; T) = -T \cdot \text{LSE}\left(\frac{f(x)}{T}\right)$$
- 若 `vector.l2_norm > zscore_norm_ood_limit` 或 `free_energy > energy_ood_threshold`，则显式拒识（`ood_rejected = True`），错误码为 `OOD_TELEMETRY_NORM_EXCEEDED` 或 `OOD_FREE_ENERGY_EXCEEDED`。

### 2.3 批不变性约束

冻结参考雪层均值与方差后，单条推理 `score_single(v)` 与混长短填充掩码批推理 `score_batch(vectors, valid_mask)` 对每个有效候选输出的 `raw_logit`、`calibrated_prob`、`free_energy` 与 `rank_score` 差异严格满足 `max_abs_diff < 1e-9`。

### 2.4 最大余额坡向配额守恒

给定总席位 $K \ge 0$ 与四象限权重 $w_q \ge 0$ ($q \in \{N, E, S, W\}$)：
1. 计算精确配额 $e_q = K \cdot \frac{w_q}{\sum_r w_r}$；
2. 向下取整 $f_q = \lfloor e_q \rfloor$，余数 $r_q = e_q - f_q$；
3. 将差额 $d = K - \sum_q f_q$ 按 $(-r_q, -w_q, q)$ 顺序逐一分配 $+1$，保证 $\sum_q f_q = K$ 恒成立。

### 2.5 半开区间雪崩窗与新雪时效重排

- 所有时间戳（`Z` 或显式时区偏移）归一至 UTC，禁止无时区 naive 时间戳。
- 危险雪崩窗判定为左闭右开区间：`start_utc <= dispatch_utc < end_utc`，且需同时匹配 `aspect_quadrant` 与 `[min_elevation_m, max_elevation_m]`。命中者被剔除并记入 `excluded_by_window`。
- 新雪时效得分：$s_{\text{fresh}} = \exp\left(-\Delta t_{\text{hours}} \cdot \frac{\ln 2}{t_{1/2}}\right)$，终排得分 $S_{\text{final}} = S_{\text{div}} + \lambda_{\text{fresh}} \cdot s_{\text{fresh}}$。

### 2.6 流式雪况回放、通道健康与暂缓推荐判定

离线评测支持把高峰遥测回放为按帧（frame）到达的雪况条件序列。每一帧形如
`{"seq": int, "ts": ISO8601, "readings": {chute_id: {feature: float, ...}}}`，
也兼容 `telemetry/series/channels/snow_conditions` 等键与按通道列序列表
（`{chute: {feature: [v0, v1, ...]}}`）及帧级扁平特征图（盆地探头，作用于全部沟道）。

- **冻住探头（FROZEN）**：同一 `(chute, feature)` 通道连续 `frozen_run_length`（默认 5）个读数
  严格相等（或极差 ≤ `1e-9·max(1, median)`）即判定 `FROZEN_PROBE_CHANNEL_STUCK_CONSTANT`，
  该通道从打分掩码中剔除（`active_features`），剩余雪层权重按绝对值质量比例
  $s = \sum_{f\in A}|w_f| / \sum_{f\in F_{\text{snow}}}|w_f|$ 重归一化；
  其他通道的正常变化仍按原权重驱动 `raw_logit`。`pitch_deg` 为静态地形字段，不参与冻住判定。
- **爆破尖峰（SPIKE）**：以滚动窗口中位数与 MAD 构造稳健尺度
  $\sigma_R = \max(1.4826\,\mathrm{MAD},\, 0.05\max(1,|\mathrm{med}|))$，
  当 $|x-\mathrm{med}| > k\,\sigma_R$（$k=6$）且该跳变不是已有单调序列的延续
  （前 2 个历史差分同号且当前步同向）时判为 `BLAST_SPIKE_ROBUST_WINSORIZED`，
  读数被缩尾到稳健带内后再校准打分——尖峰不再导致整条沟道被 OOD 误封。
- **弱层缓慢失稳（DRIFT）**：在清洗后的滚动序列上做 OLS 趋势，
  趋势强度 $\tau = |\hat\beta\,\Delta t| / \max(1.4826\,\mathrm{MAD},10^{-9})$，
  对弱层敏感通道 `hoar_layer_cm` / `slab_density_kg_m3` / `wind_loading_index`，
  若失稳方向（霜/密度/风载增大）斜率为正、$\tau \ge 2.0$ 且同号差分占比 ≥ 0.70
  则 `WEAK_LAYER_SLOW_DESTABILIZATION_WATCH`；$\tau \ge 2.4$ 且单调占比 ≥ 0.85
  升级为 `..._HIGH`。逐帧尖峰过滤不会抹平这种每步都很小的持续斜坡。
- **系统暂缓推荐（Hold）**：`RecommendationHoldPolicy` 按优先级产出
  `RECOMMEND` / `RECOMMEND_WITH_CAUTION` / `HOLD` 三态与 `reason_codes` + 中文 `reasons`：
  1. 无任何沟道出分 → `HOLD_NO_SCORABLE_CHUTES`；
  2. 全部候选 OOD → `HOLD_ALL_CANDIDATES_OOD`；
  3. 存在 HIGH 弱层漂移 → `HOLD_WEAK_LAYER_SLOW_DESTABILIZATION`；
  4. 冻住/损坏通道占比 ≥ `failure_ratio_hold`（默认 0.5）→ `HOLD_TELEMETRY_CHANNEL_FAILURE_RATE`；
  5. 全部观测通道冻住 → `HOLD_ALL_PROBE_CHANNELS_FROZEN`；
  仅含冻住/尖峰/WATCH/非有限读数时降级为 `RECOMMEND_WITH_CAUTION` 并附对应 CAUTION 码。
- **数值隔离**：打分前对每个 z-score 做 `±1000` 有限裁剪（`sanitize_zscore`），
  非有限值按符号折叠到裁剪界；`score_batch` 对单条沟道异常做 try/except 隔离为
  `ERR_SCORING_ISOLATED:*` 的 OOD 分。单条极端读数（含 `1e308`/`inf`/`nan`）
  既不会让本沟道产生 NaN，也不会阻断同批其他沟道出分。
- **高峰回放性能门限**：回放逐帧计时（`array('d')` 存毫秒延迟），输出
  `p50/p95/p99/max_ms`、`throughput_conditions_per_second`
  （condition = 一个沟道一帧的六特征雪况）、`peak_rss_mb`（`ru_maxrss`），
  并以上一版上限为门限：`p95_latency_limit_ms=50`、`peak_memory_limit_mb=256`、
  `min_throughput_conditions_per_sec=5000`，越界写入 `gate_violations` 且
  `gates_passed=false`。回放路径使用关闭缓存的 ranker/reranker，滚动状态有界，
  内存不随帧数线性增长。

### 2.7 离线评测报告的校准与暂缓字段

`CLI eval` / `POST /api/eval` 的报告在既有指标外增加：

- `calibration_summary`：是否自动拟合温度、网格（默认取 `configs/chute_seed.json` 的
  `temperature_calibration_grid`）及每查询选用温度与拟合前后 ECE；
  查询可携带 `snow_reference_samples`（或嵌套 `calibration.snow_reference_samples`）
  用查询专属 Welford 状态重标定，或携带 `frames/telemetry/...` 走 §2.6 回放。
- `hold_decisions`：每个查询一条 `HoldDecision`（`scope="query"`），含
  `held/status/reason_codes/reasons/evidence`；`query_metrics[*]` 同步携带
  `hold_status/hold_held/hold_reason_codes/hold_reasons/snow_calibration`。
- `hold_count`：`held=true` 的查询数。
- `replay_summary`（亦可经 `bench` 段或 `bench` CLI 产出）：§2.6 的完整回放指标、
  `hold_events` 审计时间线、`channel_totals` 与 `drift_alert_summary`。

## 3. 错误码规范

| 错误码 | 触发条件 | HTTP 状态码 |
|---|---|---|
| `ERR_BEACON_LOW` / `ERR_AIRBAG_UNARMED` | 向导信标电量低于阈值或气囊未就绪且尝试高危陡坡沟道 | `200`（单条隔离进 `quarantined`） |
| `ERR_CERT_MISMATCH` / `ERR_PITCH_EXCEEDS_MAX` | 向导等级不足或坡度超出上限 | `200`（单条隔离进 `quarantined`） |
| `OOD_FREE_ENERGY_EXCEEDED` / `OOD_TELEMETRY_NORM_EXCEEDED` | 分布外异常遥测触发自由能或 L2 范数拒识 | `200`（移入 `ood_rejected_items`） |
| `ERR_BAD_REQUEST` / `ERR_MALFORMED_JSON` | 畸形 JSON 或缺失必填字段 | `400` |
| `ERR_STALE_POLICY_VERSION` | 策略发布或回滚携带陈旧 `expected_version` | `409` |
| `ERR_STALE_CONFIG_HASH_BINDING` | 账本写入携带与当前策略不一致的 `config_hash` | `400` / `500` |

## 4. HTTP API 与 CLI 接口

- `GET /healthz`: 返回服务状态、`storage_mode`、`active_policy_version` 与 `active_config_hash`。
- `GET /routes`: 返回路由清单。
- `GET /api/policy`: 返回当前生效策略及历史版本列表。
- `POST /api/policy/publish`: 请求体含 `expected_version` 与 `policy`，原子发布并广播 `config_hash` 失效。
- `POST /api/policy/rollback`: 请求体含 `target_version` 与 `expected_version`，原子回滚并广播失效。
- `POST /api/rank`: 执行完整精排、打散、雪崩窗重排并追加哈希链账本。
- `POST /api/eval`: 运行离线 `NDCG@k`、`ILD@k`、安全窗精确率与 ECE 评估。
- `GET /api/journal`: 返回链式审计记录及完整 SHA-256 校验结论。
- CLI 子命令：`demo`、`degraded`、`rank --input <file>`（`run --input <file>` 别名）、`eval [--bench ...] [--candidates ...] [--fit-temperature]`、`bench [--frames N] [--chutes M] [--scenario ...] [--p95-limit-ms ...] [--memory-limit-mb ...] [--min-throughput-cps ...]`、`fault-replay --scenario <file>`（`replay` 别名）、`fuzz [--iterations N] [--seed S]`、`policy show|publish|rollback`。
- 标准故障场景夹具：`sample_data/snow_replay_scenario.json`（冻住探头 + 爆破尖峰 + 弱层缓慢漂移，生成器 `scripts/generate_replay_scenario.py`）。
