# 动态手势识别

[English](README.md) · **简体中文**

先在电脑上训练和验证完整版，再用同一批标注动作衡量裁切到 ESP32 后的准确率、响应时间和资源开销。

| 版本 | 从这里开始 | 当前进度 |
|---|---|---|
| [完整版 Full](full/) | [公开骨架训练与个人手势训练](full/README.md) | 已有前缀分类和提前复核实验。优先使用 PC，树莓派是候选部署平台。 |
| [ESP32 精简版](esp32/) | [XIAO 与 StackChan](esp32/README.md) | 保留现有 C++ 原型、相机探针和计时工程，等完整版验证后再裁切。 |

**使用已有的摄像头预览**　进入 [V9 Early](full/v9/) 查看 Windows 启动脚本和准备步骤。需要本地个人权重及标定库，仅预览，不发送键鼠指令。

[版本归档](history/) · [录制手势](docs/webcam.md) · [数据格式](docs/datasets.md) · [模型来源](Models/README.md)
