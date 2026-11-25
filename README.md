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
.\runtime\contest\build.ps1 -SdkArchive $sdk -OfficialBaselines $baselines -OutputTar .\harness-v3.tar
docker run --rm --network none --read-only zhixun-harness:1.0.4-h0-v3 python3 /app/harness.py describe
```

赛事宿主分别运行 `python3 /app/harness.py describe`、`train` 或 `predict`。`train` 消费 `start` 与 RPC 响应帧，`predict` 读取逐条样本并立即输出。协议输出走 stdout，运行诊断走 stderr。

训练数据用于梯度更新，验证数据用于诊断和选择。A 使用 Macro-F1 和逐类 F1，B 使用 RMSE 和 MAE，C 使用 RMSE 和正误差 P95。候选通过本地冻结门后，平台返回的主指标也须满足相同的提升门槛。

SDK 公开投影包含 `id`、`inputs`、`answer`。B/C 的实体覆盖仅来自宿主明示的 `meta.bearing` 或 `meta.source_subset` 与 `meta.unit`。当 B 或 C 的首轮缺少采用门要求的分组覆盖、训练集有合法样本、验证集至少 30 行且时间充足时，可由模型同意后执行一次诊断续训。续训从平台父检查点开始，固定 1 个 epoch、相对学习率 0.3 倍和 batch size 128，CPU 与墙钟上限均为 60 秒，并保留现有的 30 秒收尾预算。

诊断候选和父模型在同一公开验证集上测量。候选通过检查后提交平台测量，当轮选择父检查点。A 和组覆盖充分的 B/C 继续使用原采用门，预测支持 A、B、C。

## 验证与凭证

离线模拟宿主可使用 `runtime/contest/smoke_test.py --help`。运行时提供 SDK 原包、官方基线源码目录和含合法公开投影与初始检查点的测试目录。指定 `--docker-image zhixun-harness:1.0.4-h0-v3` 可测试修订容器入口。

候选回执的 RMSE 阈值可在装有 NumPy 和 psutil 的本地环境下验证。PowerShell 中设置 `$env:PYTHONPATH = (Resolve-Path .\src).Path`，运行 `python -B .\runtime\contest\test_candidate_selection.py`。

同一环境下运行 `python -B .\runtime\contest\test_diagnostic_probe.py` 可验证诊断续训的准入和保父逻辑。

如需检查账号可用模型，在宿主当前会话安全设置 `PYTRIO_API_KEY` 后运行 `python runtime/contest/pytrio_preflight.py`。默认只查询模型列表。`--generate` 会增加一次短生成调用。正式评测使用赛事表单中的密钥，镜像内通过官方 SDK 的 `Round.model()` 发起宿主 RPC。

第三方组件和许可说明见 `THIRD_PARTY.md`。公开实验记录见 [SwanLab RSI-Test](https://swanlab.cn/@jensenshaw09-gif/RSI-Test)。
