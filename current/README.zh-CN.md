# 动态手势识别

[English](README.md) · **简体中文**

这是唯一维护目录。[Live.cmd](Live.cmd) 打开现有 V9 Early 预览，[Check.cmd](Check.cmd) 离线核验模型和测试。个人 Full 模型还缺人工标注与独立场次。见[统一交接](../docs/HANDOFF.md)。

| 版本 | 从这里开始 | 当前进度 |
|---|---|---|
| [完整版 Full](full/) | [公开骨架训练与个人手势训练](full/README.md) | [查看两轮训练结果](full/results.md) 或 [分析本机录制](full/Analyze-Local.cmd)。先在 PC 验证，再评估树莓派。 |
| [ESP32 精简版](esp32/) | [XIAO 与 StackChan](esp32/README.md) | 保留现有 C++ 原型、相机探针和计时工程，等完整版验证后再裁切。 |

**使用已有的摄像头预览**　进入 [V9 Early](full/v9/) 查看 Windows 启动脚本和准备步骤。需要本地个人权重及标定库，仅预览，不发送键鼠指令。

[版本归档](../history/) · [录制手势](docs/webcam.md) · [数据格式](docs/datasets.md) · [模型来源](../Models/README.md)
