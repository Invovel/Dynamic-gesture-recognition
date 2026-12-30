# 版本归档 · Version archive

[返回首页](../README.zh-CN.md) · [Full](../full/) · [ESP32](../esp32/)

这里按版本查找原有入口。旧实验报告中的数据集、标签和计时口径各不相同，比较时请使用同一场次重跑。

| 阶段 | 用途 | 资料与入口 |
|---|---|---|
| V9 | 当前摄像头对照基线 | [启动与训练](../full/v9/) · [迭代记录](../full/v9/Gestures-V9-HANDOFF.md) |
| V8 | 单手实时预览 | [运行](legacy/Live-V8.cmd) · [流程](legacy/V8-flow.md) · [定位](legacy/V8-position.md) |
| V7 | 手掌定位及朝向 | [实时](legacy/Live-V7.cmd) · [比较](legacy/Compare-V7.cmd) · [说明](legacy/palm_v7.md) |
| V4–V6 | 感光、学生模型及白名单 | [感光实验](legacy/V4手势与感光测试.md) · [白名单](legacy/白名单说明.md) · [V6 打包](../pc/palm_report.py) |
| 早期原型 | 数据收集、14＋1 点、采样实验和早期硬件设计 | [中文指南](guide.zh-CN.md) · [English guide](guide.md) · [采样研究](../docs/sampling-study.md) |

## 原入口在哪儿

- 根目录的 V9 启动脚本移至 [full/v9](../full/v9/)，V7 和 V8 移至 [legacy](legacy/)。V7 保留原作者的本地 Python 路径，其他机器需要调整。
- 录制脚本集中在 [tools/record](../tools/record/)，相机探针在 [esp32](../esp32/)。
- 公共 Python 实现仍在 [pc](../pc/)，保留原来的模块导入和数据路径。命令行示例从仓库根目录运行。旧快捷方式需更新目标路径。
