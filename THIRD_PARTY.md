# 第三方组件、来源与许可

| 组件 | 版本或来源 | 许可与分发方式 |
|---|---|---|
| Contest Harness SDK | 赛方提供的 1.0.5 原始包 | 官方要求装入参赛镜像。原包没有随附可识别的通用开源许可文本，构建脚本从队伍持有的 SDK 原包安装。 |
| 官方 CPU 基线 | 赛方 A/B/C 训练包 | 保留官方模型与配置的原始文件，构建时从授权的本地训练包读取。 |
| Python | Python 3.12 slim，基础镜像摘要固定 | PSF License 及基础系统各组件许可，发行版保留原版权记录。 |
| NumPy | 1.26.4，Linux wheel 已锁定 SHA-256 | BSD-3-Clause，发行包包含 NumPy 及随附组件许可。 |
| psutil | 7.1.0，Linux wheel 已锁定 SHA-256 | BSD-3-Clause，许可证随发行包。 |
| SciPy | 1.15.3，Linux wheel 已锁定 SHA-256 | BSD-3-Clause，发行包包含 SciPy 及随附组件许可。 |
| scikit-learn | 1.6.1，Linux wheel 已锁定 SHA-256 | BSD-3-Clause，发行包包含 scikit-learn 及随附组件许可。 |
| joblib | 1.4.2，纯 Python wheel 已锁定 SHA-256 | BSD-3-Clause，许可证随发行包。 |
| threadpoolctl | 3.6.0，纯 Python wheel 已锁定 SHA-256 | BSD-3-Clause，许可证随发行包。 |
| DeepSeek Harness SDK 与 runtime | 0.2.2rc2，用于历史实验编排 | MIT。历史编排源码可供理解实验，赛事镜像运行依赖为上表中的官方 Contest Harness SDK。 |
| SwanLab | 历史离线项目使用 0.7.20，云端同步由新版 SDK 完成 | SwanLab 的原始许可证见 [上游仓库](https://github.com/SwanHubX/SwanLab/blob/main/LICENSE)。属于实验记录工具，赛事镜像运行时不依赖。 |
| 队伍自研源码 | 工业执行、保护门、状态管理与官方接口适配 | 保留队伍原有权利状态。 |
