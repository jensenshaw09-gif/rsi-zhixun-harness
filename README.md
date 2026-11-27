# 智训引擎 V17 参赛源码（`zhixun-harness:1.0.5-v17`）

本仓库基于官方 **`Contest Harness SDK 1.0.5`**（SHA-256 `bb5c616081de975d8f932a20cc00fd489e701e7585b69fdb52982bd669a305e6`，协议 `contest.harness.workspace.v2`）与 `Qwen/Qwen3.8-27B` 宿主训练师网关构建，在 V16.5（企业赛首次正式评测第 2 名 `22.760073 / 35`，资源效率 & 抗遗忘双满分 `5/5`）基础上围绕正式逐轮日志瓶颈实施靶向突破。

## V17 核心升级

1. **SDK `1.0.5` 与容器适配**：升级至赛方最新 `contest-harness-sdk-1.0.5.tar.gz`，启用完整状态保存请求/回执与轮次提交确认 `stderr` 诊断日志；继续严格按正式评测 `2 核 / 4 GiB` 沙箱上限收敛预算与内存峰值。
2. **3600s 正式评测预算解封（`contest_submission.py`）**：保留 `48s` / `120s` 紧限时安全阈值不变，当正式评测 `wall_limit >= 600s` 时自动放宽至 `32s`（刷新轮 `20s`），根治 C 第 7 轮因 `8s` 误限截断 `c_hgb_log1p_d5` 与残差分支的问题。
3. **B 任务 R8 突发漂移恢复与 `0.30` 融合回归**：补全 `BLEND_REFINEMENT_ALPHAS` 中的 `0.30`、细化互补混合权重 `(0.50, 0.35, 0.25, 0.15, 0.08, 0.04)`，并在 `hybrid_models.py` 为 B 新增直接基于 `parent_bundle` 的衰减无量纲残差纠偏（`b_resid_parent_ridge_*` / `b_resid_parent_hgb_*`）、近窗样本加权树（`b_dimless_sqrt_recency`）与大叶强正则树（`b_dimless_sqrt_reg`）。
4. **C 任务尾部 `sqrt` 深度树 + 父模型残差 + 双候选共融**：新增 `c_hgb_sqrt_d5`、`c_ens_d5_nasa_guard`、`c_ens_sqrt_log_d5`、`c_resid_parent_hgb_*`（针对过估计与低寿命样本柔和加权）以及“最佳 RMSE × 最佳 NASA”交叉共融预筛，同时扩充 `MAX_COMPONENTS = 8`。
5. **A 任务跨传感器稳健融合**：补充 `a_ens_log_sensorz_30`（`0.70 * best_lr + 0.30 * lr_z`），在维持高公开 F1 下注入跨通道归一化 `sensor_z` 泛化能力。

## 构建与本地验证

```powershell
.\runtime\contest\build.ps1 -SdkArchive $sdk105 -OfficialBaselines $baselines -OutputTar ..\harness.tar
docker run --rm --network none --read-only zhixun-harness:1.0.5-v17 python3 /app/harness.py describe
```

运行单元与 V17 回归测试：

```powershell
$env:PYTHONPATH = "$(Resolve-Path .\src);$(Resolve-Path .\runtime\contest)"
python -m pytest -q runtime/contest
```
