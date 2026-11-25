# 智训引擎参赛源码

提交方案从 U5 独立验收并封存的 F=H0 派生，使用赛事 Contest Harness SDK 1.0.4。训练师由赛事宿主网关调用 `Qwen/Qwen3.8-27B`。工业模型沿用 CPU 基线结构，按平台父检查点续训。历史 U4/U5 的实验使用当时的开发模型服务，其结果作为公开开发证据。

| 路径 | 内容 |
|---|---|
| `runtime/contest/contest_submission.py` | 训练、预测、宿主模型调用、候选上传和结束回执 |
| `src/trainer_harness/executor/` | CPU 续训、检查点与进程资源约束 |
| `src/trainer_harness/evaluation/` | 漂移诊断、公开验证指标和采用保护门 |
| `src/trainer_harness/planner/` | 训练师动作定义与受限超参校验 |
| `configs/dsh-upgrade/u4/matrix.review.json` | 历史 R/H0 对照的任务矩阵 |
| `runtime/contest/` | 镜像构建、依赖锁、离线模拟宿主测试和 PyTRIO 凭证预检 |

## 构建与运行

需要 Docker Desktop Linux Engine / Buildx、赛方 `contest-harness-sdk-1.0.4.tar.gz` 原包，以及同一父目录下的官方 `cpu-a-guide-20261110-v1`、`cpu-b-rul-20261110-v1`、`cpu-c-guide-20261110-v1` 基线代码。构建只读取三个包 `baselines/` 中的模型源码、预测入口和配置。源代码 ZIP 从封存目录按发布清单打包。历史文件仓库中的开发配置和产物由队伍另存。

在源码目录用 PowerShell 运行：

```powershell
.\runtime\contest\build.ps1 -SdkArchive $sdk -OfficialBaselines $baselines -OutputTar .\harness-v6.tar
docker run --rm --network none --read-only zhixun-harness:1.0.4-h0-v6 python3 /app/harness.py describe
```

赛事宿主分别运行 `python3 /app/harness.py describe`、`train` 或 `predict`。`train` 消费 `start` 与 RPC 响应帧，`predict` 读取逐条样本并立即输出。协议输出走 stdout，运行诊断走 stderr。

训练数据用于梯度更新，验证数据用于诊断和选择。A 使用 Macro-F1 和逐类 F1，B 使用 RMSE 和 MAE，C 使用 RMSE 和正误差 P95。候选通过本地冻结门后，平台返回的主指标也须满足相同的提升门槛。

## 跨轮实验与候选采用

每个数据集的目标是至少完成三次收到有效测量回执的续训实验。每轮至多训练一次，使用宿主当前释放的训练投影和本轮声明的父检查点。默认学习率为基线的 0.3 倍，批大小为 128。A 前两次测量使用 1 个 epoch，后续默认 3 个。B/C 默认使用 1 个 epoch，逐个考察新增训练投影上的低学习率续训。

同一父检查点、同一训练投影和同一配方的组合只测量一次。训练数据或父检查点变化时，可用同一配方进行新的对照。若输入和父检查点均相同，则优先选尚未测量的备用配方。已有至少三次测量、且验证覆盖充分时，训练师仍可在第十轮内提出新的受限实验，并决定是否采用通过门槛的候选。

首个结果确认后，下一次提案会收到上一次实验的结果，并须引用对应的候选 ID。`contest-iterations.json` 保存 SDK 已确认的全部本轮次实验记录，后续轮次通过只读 `/state` 恢复。计入实验次数需要完成真实续训、候选上传和有效的宿主测量回执。

候选测量和模型采用分别判定。A 使用原分类门控。B/C 在宿主明确提供完整实体元数据时使用原分组门控，B 的实体字段为 `meta.bearing`，C 的实体字段为 `meta.source_subset` 和 `meta.unit`。元数据完整且只覆盖一个实体时，原分组门判定覆盖不足。

B/C 的宿主实体元数据缺失时，可用同一官方公开验证投影进行配对评估。按宿主提供的行顺序，将奇数行和偶数行划分为两个面板。采用要求整体至少 64 行，两个面板各至少 32 行。有 30 至 63 行时，仍可完成真实测量并计入前三次尝试。奇偶划分用于核对行面板上的稳定性，实体保护仍以宿主元数据为依据。

- 整体 RMSE 相对父模型至少下降 0.5%，任一行面板的 RMSE 均不得上升。
- B 的 MAE 相对涨幅不得超过 1%，整体及两个面板分别检查。
- C 的正误差 P95 涨幅不得超过 1 个循环与父模型正误差 P95 的 1% 两者中的较大值，整体及两个面板分别检查。

B/C 的采用决策使用可核验的本轮平台父检查点。候选通过对应本地门控后，还需平台返回有效的公开 RMSE，且相对父模型至少下降 0.5%，并由模型确认采用。回合记录中的 `gate_mode` 与 `gate_config_sha256` 用于核对实际生效的门控。三次测量的跨轮计数沿用原状态。完成配额后，B/C 的后续有效轮次仍可依据同一门控采用候选。预测支持 A、B、C。

## 验证与凭证

离线模拟宿主入口为 `python -B .\runtime\contest\smoke_minimum_attempts.py --help`。运行时提供 SDK 原包、镜像归档和含合法公开投影与初始检查点的测试目录。指定 `--docker-image zhixun-harness:1.0.4-h0-v6` 可测试容器入口。`smoke_test.py` 提供共享测试辅助。U4 历史基准比较使用十次累计公开投影与全量固定验证集。数据和历史检查点仅作为离线复验输入保存。正式赛事结果以平台运行记录为准。

候选回执的 RMSE 阈值可在装有 NumPy 和 psutil 的本地环境下验证。PowerShell 中设置 `$env:PYTHONPATH = (Resolve-Path .\src).Path`，运行 `python -B .\runtime\contest\test_candidate_selection.py`。

同一环境下运行 `python -B .\runtime\contest\test_diagnostic_probe.py` 可验证跨轮计数和诊断续训的保父逻辑。

运行 `python -B .\runtime\contest\test_public_regression.py` 可验证公开配对门控的指标阈值、行数要求和两组保护。

如需检查账号可用模型，在宿主当前会话安全设置 `PYTRIO_API_KEY` 后运行 `python runtime/contest/pytrio_preflight.py`。默认只查询模型列表。`--generate` 会增加一次短生成调用。正式评测使用赛事表单中的密钥，镜像内通过官方 SDK 的 `Round.model()` 发起宿主 RPC。

第三方组件和许可说明见 `THIRD_PARTY.md`。公开实验记录见 [SwanLab RSI-Test](https://swanlab.cn/@jensenshaw09-gif/RSI-Test)。
