# 智训引擎 V16.5 参赛源码（`zhixun-harness:1.0.4-v16.5`）

本仓库基于官方 `Contest Harness SDK 1.0.4`（协议 `contest.harness.workspace.v2`）与 `Qwen/Qwen3.8-27B` 宿主训练师网关构建，面向 2C4G–4C8G 波动算力、只读无网工业运行环境实现“物理表征 × 混合集成 × 硬实时全轮调度 × 有界多维保护门”协同进化引擎。

| 路径 | 核心职责 |
|---|---|
| `runtime/contest/contest_submission.py` | 宿主会话生命周期、全轮预算控制（`RACE_BUDGET_NORMAL_CAP=16.0s` / `RACE_POST_RACE_RESERVE=22.0s`）、无标签漂移重开、`last_race` 同步、互补融合预筛与 `v12_race` 详细回执 |
| `src/trainer_harness/executor/hybrid_features.py` | Task A `128` 维 `sensor_z` 相对指纹；Task B `110` 维无量纲频带占比；Task C `28/49` 维行内健康指标 HI（向量化与纯标量严格一致） |
| `src/trainer_harness/executor/hybrid_models.py` | 价值排序候选竞赛、Task B `sqrt` 目标变换、Task C depth-5 `log1p`/MSE HGB (`c_ens_d5_balanced` / `c_ens_d5_logd5`)、共享归一化与采样 KMeans（`<=16384`）、主动骨干融合同步 |
| `src/trainer_harness/evaluation/v12_gate.py` | A 逐类防跌落门控；B/C 实体分组与奇偶行面板联合门控；V16.5 新窗条件化有界 NASA 尾部守护（`allow_nasa_tail_slack`） |
| `src/trainer_harness/planner/` | 训练师受限动作空间、`parent_diff` 反馈与超参安全校验 |
| `src/trainer_harness/tracking/offline.py` | 断网容器内 SQLite / `export_contest_iterations` SwanLab 离线投影导出 |
| `runtime/contest/` | `build.ps1`、`Dockerfile`、`pytest` 完整单测套件（56 tests, 42 subtests）与离线宿主验收入口 |

## 构建与容器描述核验

构建需要 Docker Desktop Linux Engine (`linux/amd64`)、赛方 `contest-harness-sdk-1.0.4.tar.gz` 与官方 A/B/C 基线目录：

```powershell
.\runtime\contest\build.ps1 -SdkArchive $sdk -OfficialBaselines $baselines -Tag zhixun-harness:1.0.4-v16.5 -OutputTar .\harness.tar
docker run --rm --network none --read-only zhixun-harness:1.0.4-v16.5 python3 /app/harness.py describe
```

## 单元测试与隔离验收

在源码目录设置 `PYTHONPATH` 后运行完整单元测试：

```powershell
pytest -q runtime/contest
```

## 实证性能演进（企业赛真实平台 & 本地 2C4G 回放）

- **企业赛线上试运行（V16.5 `v12`, `944c751f`）**：A `Macro-F1 = 0.9101`（Acc `0.9114`）；B `RMSE = 184.04`（V16s1 曾达 `176.29`）；**C `MAE = 38.3733`、`RMSE = 54.2694` 创历代最优**，NASA 总惩罚 **`499.96 亿`**（V16s2 `v11` 为 `489.16 亿`，均较 V15 `875.71 亿` 下降超过 42%），且在 C 任务上首次打通 `R1 → R2(c_ens_d5_logd5) → R3(blend15) → R5(blend15)` 连续多轮采用。
- **本地 2C4G 容器 30 轮含实体回放 & 48s 紧限时**：`pytest` 56 通过；A R10 `0.8849`（乙醛 `0.8321`）、B 渐进 R10 `196.96`、C Stage 均值 `51.39`（R10 `48.39 / NASA 88,144`）、C 48s 夹具墙钟 **`15.44s`**（`rmse = 48.6520`）。
- **SwanLab 公开追踪项目**：[RSI-Test](https://swanlab.cn/@jensenshaw09-gif/RSI-Test)（V16.5 全周期 10 轮：A [`11xdvz2e`](https://swanlab.cn/@jensenshaw09-gif/RSI-Test/runs/11xdvz2e) · B [`rn4831rc`](https://swanlab.cn/@jensenshaw09-gif/RSI-Test/runs/rn4831rc) · C [`hdn171wv`](https://swanlab.cn/@jensenshaw09-gif/RSI-Test/runs/hdn171wv)）。
