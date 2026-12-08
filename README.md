> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 野雪粉雪沟道精排与雪层打散及雪崩窗重排引擎 (`backcountry_chute_rank`)

Python 3.11 纯标准库实现的高山向导野雪粉雪沟道精排、雪层坡向均衡打散与午后湿雪雪崩半开窗重排后端引擎，提供离线评测、CLI 子命令及多线程 JSON HTTP 服务。

## 快速启动

### 本地测试与 CLI 验证

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m backcountry_chute_rank.cli demo
PYTHONPATH=src python3 -m backcountry_chute_rank.cli degraded
PYTHONPATH=src python3 -m backcountry_chute_rank.cli eval
```

### 启动 HTTP 服务

```bash
PYTHONPATH=src python3 -m backcountry_chute_rank.server --host 0.0.0.0 --port 8000
```

健康检查与路由清单：

```bash
curl -s http://127.0.0.1:8000/healthz
curl -s http://127.0.0.1:8000/routes
```

### Docker Compose 运行

```bash
docker compose up --build -d
curl -s http://127.0.0.1:23315/healthz
docker compose down --remove-orphans
```

## 目录结构

- `src/backcountry_chute_rank/skier_pref_prep/`: 向导资质、雪崩信标与气囊检查及沟道准入过滤
- `src/backcountry_chute_rank/snowpack_welford_norm/`: Welford 单趟在线雪层特征标准化与零方差防护
- `src/backcountry_chute_rank/chute_match_ranker/`: 批不变精排打分、平移 Softmax、温度校准与 Helmholtz 自由能拒识
- `src/backcountry_chute_rank/slab_div_mix/`: 滑动窗口坡向/地形陷阱打散与最大余额配额守恒
- `src/backcountry_chute_rank/avalanche_win_rerank/`: UTC 半开区间 `[start, end)` 湿雪雪崩窗剔除与新雪时效重排
- `src/backcountry_chute_rank/chute_policy_vault/`: SQLite WAL `BEGIN IMMEDIATE` 乐观锁策略仓库与 `config_hash` 失效广播
- `src/backcountry_chute_rank/couloir_rank_journal/`: SHA-256 哈希链审计日志与原子 JSON 导出
- `src/backcountry_chute_rank/chute_ranking_eval/`: 离线 NDCG@k、ILD、安全窗精确率与 ECE 校准评测
- `docs/DESIGN.md`: 系统工程设计文档
- `docs/SPEC.md`: 数据契约、数学公式与接口规格说明
