# 智训引擎 V20 参赛源码（`zhixun-harness:1.0.5-v20`）

`main` 包含 V20 参赛源码，基于官方 **Contest Harness SDK 1.0.5**（协议 `contest.harness.workspace.v2`）。V20 源码提交为 [`174e749`](https://github.com/jensenshaw09-gif/rsi-zhixun-harness/commit/174e7490ee617f901e92315de20f6935211b3d64)，已由 [`e82c4c4`](https://github.com/jensenshaw09-gif/rsi-zhixun-harness/commit/e82c4c4ebd5cdbfa8855c66f969c13ebde62daf4) 合入 `main`。

## V20 主要变更

- 更新混合模型的去重和父模型恢复逻辑。
- 加强评测回执的字段校验与解析。
- 更新 Task C 的 R5 + R9 策略。

## 构建与本地验证

```powershell
.\runtime\contest\build.ps1 -SdkArchive $sdk105 -OfficialBaselines $baselines -OutputTar ..\harness.tar
docker run --rm --network none --read-only zhixun-harness:1.0.5-v20 python3 /app/harness.py describe
```

运行本地单元与回归测试：

```powershell
$env:PYTHONPATH = "$(Resolve-Path .\src);$(Resolve-Path .\runtime\contest)"
python -m pytest -q runtime/contest
```

构建脚本会核对 SDK 归档的 SHA-256：`bb5c616081de975d8f932a20cc00fd489e701e7585b69fdb52982bd669a305e6`。

## 历史版本

以下是旧版记录，不作为 V20 的评测结果。

V18 文档记录：在 **V16.5**（正式评测 `a1fb582a`，`22.760073/35`，资源效率与抗遗忘双 `5/5`）与 **V17** 基础上完成了底层合规与泛化重构，并在平台试运行 `855b5e92`（v14）取得三线隐藏集全面跃升（**Task A F1 `0.917202`**、**Task B RMSE `74.0501`**、**Task C RMSE `54.0719` / NASA `330.69 亿`**）。

### V18 核心升级

1. **严格 SDK `1.0.5` 合规边界与无打乱时序块 OOF（`hybrid_models.py`）**：
   - 新增 `_contiguous_block_splits`（零 `meta` 依赖、保序连续分块，彻底替代 `StratifiedKFold(shuffle=True)` 防相邻快照泄漏）；
   - `_optimize_b_simplex_ensemble`、`_optimize_c_simplex_ensemble` 与 `_calibrate_c_risk_bundle` 彻底移除 `y_val` 参数，连续权重及风险边界参数严格仅基于训练集 OOF 拟合后冻结，公开验证集只做离散选型与门控。
2. **Task C 隐式状态流形、双端尾险树、OOD 上界与零误差父继承**：
   - `TaskCFeatureTransformer`（`hybrid_features.py`）在工况归一化传感器空间拟合秩 `r=5` 健康基准 SVD，单帧无状态追加 7 维流形特征（`3` 主成分、SPE $L_2$/max 残差、Hotelling $T^2$、工况距离 $d_{\text{regime}}$）；
   - 新增 `c_hgb_dual_tail_d5`、`c_hgb_q42_d5` 与 OOD 预测软上界 `y_cap`，重排训练优先序以消除 `8s/16s` 预算截断；
   - 修复 `_parent_residual_bundle` 与 `blend_bundles` 的 `risk_adjuster` 继承与树预算保护，确保残差权重 `0` / `alpha=0` 保存回读后逐样本 `atol=1e-12` 精确还原父预测；
   - `v12_gate.py` 与 `contest_submission.py` 新增有界 `adopt_pareto_nasa_rescue` 走廊与宿主回执数值一致性校验。
3. **Task B 抗同窗残差过拟合与无 `meta` 伪轴承 Group-DRO**：
   - `compute_drift_profile` 严格限制 `allow_b_parent_residual`（阻断同窗/微小增量重复叠层导致未见轴承过拟合）；
   - 新增 `b_dimless_sqrt_gdro`、52 维纯无量纲视图 `b_pure_dimless_sqrt`、软聚类工况微调 `b_shared_regime_corr`，以及 `MAX_ACTIVE_TREES = 4` / `MAX_BUNDLE_PICKLE_BYTES = 1_180_000` 包体上限控制（终局 `< 1.0 MB`）。
4. **A / B / C 无标签协变量偏移加权与无实体护栏**：
   - `unlabeled_covariate_shift`（仅用无标签 `x_tr` vs `x_va`）在 `domain_auc >= 0.65` 或 `mean_abs_z_shift >= 0.25` 时追加 `*_iw` 加权候选（助力 Task A 隐藏 F1 升至 `0.9172`）；
   - `build_pseudo_group_keys` 为无 `meta` 公开验证集构造伪分组退化护卫。
