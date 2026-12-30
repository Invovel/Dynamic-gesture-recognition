# 版本归档 · Version archive

[返回首页](../current/README.zh-CN.md) · [Full](../current/full/README.zh-CN.md) · [ESP32](../current/esp32/README.zh-CN.md)

[当前交接](../docs/HANDOFF.md) · [逐文件去重、迁移与原始哈希](migration.csv)

这里按版本查找原有入口。旧实验报告中的数据集、标签和计时口径各不相同，比较时请使用同一场次重跑。

| 阶段 | 用途 | 资料与入口 |
|---|---|---|
| [Full 88b2ae4](https://github.com/Invovel/Dynamic-gesture-recognition/commit/88b2ae4f509edcc7187a85f5cd372311ade2cdf7) | 第二轮分类、校准和本地点位分析 | [实验结果](../current/full/results.md) · [训练与回放](../current/full/README.zh-CN.md) |
| [75c2a9b](https://github.com/Invovel/Dynamic-gesture-recognition/commit/75c2a9bbb4323948e388ed191d53ade9fd08dbb2) | 从 main 分出 Full 与 ESP32 原型 | 早期入口已归入本目录，共用实现见 [current](../current/) |
| Main 本地实验 | XIAO 180° 非镜像、USB 分体 | [现场数字记录](v9/field-notes.md) · [分体工程](../current/esp32/camera_bench/) |
| [V9 c179fdf](https://github.com/Invovel/Dynamic-gesture-recognition/commit/c179fdf4cb1804d9dd66dbfb27e768dccb7c4b6e) | 当前摄像头对照基线 | [启动与训练](../current/full/v9/) · [迭代记录](v9/field-notes.md) |
| V8 | 单手实时预览 | [运行](legacy/Live-V8.cmd) · [流程](legacy/V8-flow.md) · [定位](legacy/V8-position.md) |
| V7 | 手掌定位及朝向 | [实时](legacy/Live-V7.cmd) · [比较](legacy/Compare-V7.cmd) · [说明](legacy/palm_v7.md) |
| V4–V6 | 感光、学生模型及白名单 | [感光实验](legacy/V4手势与感光测试.md) · [白名单](legacy/白名单说明.md) · [V6 打包](../current/pc/palm_report.py) |
| 早期原型 | 数据收集、14＋1 点、采样实验和早期硬件设计 | [中文指南](guide.zh-CN.md) · [English guide](guide.md) · [采样研究](../current/docs/sampling-study.md) |

## 原入口在哪儿

- 根目录的 V9 启动脚本移至 [full/v9](../current/full/v9/)，V7 和 V8 移至 [legacy](legacy/)。V7 保留原作者的本地 Python 路径，其他机器需要调整。
- 录制脚本集中在 [tools/record](../current/tools/record/)，相机探针在 [esp32](../current/esp32/README.zh-CN.md)。
- 公共 Python 实现仍在 [pc](../current/pc/)，保留原来的模块导入和数据路径。命令行示例从 `current` 目录运行。旧快捷方式需更新目标路径。

## V9 证据索引

[方向](v9/V9-direction.md) · [点位](v9/V9-points14.md) · [传输](v9/V9-bursts.md) · [分层](v9/V9-layers-220016.md) · [真人记录](v9/V9-validation-192505.md) · [选帧](v9/V9-stroke-review.md) · [训练与计时](v9/V9-training.md)

旧资料描述各次实验当时的条件。原 Main 与 Full 的交接现合并为一份现场档案，当前状态只看统一交接。迁移表的哈希取自整理前原始字节和整理完成时的文件，换行单独分类。Main 和 Full 列为空表示该侧无对应文件。
