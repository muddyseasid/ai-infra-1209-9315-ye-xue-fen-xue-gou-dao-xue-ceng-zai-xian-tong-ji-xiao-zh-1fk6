# 本地运行

当前项目为 Python 3.11 纯标准库工程（零第三方依赖），当前执行环境不提供 Docker，无需创建 `.venv`，也不要运行 `pip` / `uv install` 或 `docker compose`。

直接运行测试（0 秒启动）：

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若当前环境已预装 `pytest`，也可直接运行：

```sh
PYTHONPATH=src python3 -m pytest -q
```

请优先使用仓库自带的 CLI 子命令（如 `demo`/`run`、`bench`、`fuzz`/`fault-replay`）进行终端探测、压测与对抗验证；启动服务时直接沿用 README 里的本地命令，去掉 `docker compose exec -T app`。

新增的回放/评测入口（纯标准库，零依赖）：

```sh
# 高峰回放：默认 3000 帧 × 12 沟道的混合故障负载，输出吞吐、P95、峰值 RSS 与门限结论
PYTHONPATH=src python3 -m backcountry_chute_rank.cli bench --frames 4000 --scenario mixed
# 标准故障场景：冻住探头（其余通道照常计分）、孤立爆破尖峰（缩尾不误封）、
# north-deep-02 弱层缓慢失稳（系统自动 HOLD，报告 hold_decisions 可查理由）
PYTHONPATH=src python3 -m backcountry_chute_rank.cli fault-replay \
  --scenario sample_data/snow_replay_scenario.json
# 随机对抗注入（含 1e308/inf/NaN），要求 crashes=0 且健康沟道仍出分
PYTHONPATH=src python3 -m backcountry_chute_rank.cli fuzz --iterations 200
# 离线评测可在 bench JSON 的 query 内携带 frames/telemetry 或 snow_reference_samples，
# 报告新增 hold_decisions / query_metrics[*].hold_reason_codes / replay_summary
PYTHONPATH=src python3 -m backcountry_chute_rank.cli eval --bench <your-bench.json>
```
