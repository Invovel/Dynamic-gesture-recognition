# V9 Early · 摄像头基线

[Full 版训练](../README.zh-CN.md) · [版本归档](../../../history/) · [训练和回放报告](../../../history/v9/V9-training.md)

V9 是对照实验和现有预览的入口。准备好 [PC 依赖](../../pc/requirements.txt)、[手部模型](../../../Models/README.md)、本地个人标定库和 [V9 权重](../../../history/v9/V9-training.md) 后，在本目录双击启动脚本。脚本会切回 `current` 目录。

| 入口 | 用途 |
|---|---|
| [Live-V9-Early.cmd](Live-V9-Early.cmd) | 单路提前预测和复核 |
| [Live-V9-Turn.cmd](Live-V9-Turn.cmd) | 同一旋转模型，原调度 |
| [Compare-V9-Turn.cmd](Compare-V9-Turn.cmd) | 对比基础采样、概率采样和旋转模型 |
| [Compare-V9-Random.cmd](Compare-V9-Random.cmd) | 概率采样实验 |
| [Live-V9.cmd](Live-V9.cmd) · [Compare-V9.cmd](Compare-V9.cmd) | 早期方向识别与对照 |

左手摊掌连续三帧，14 个实点至少 10 个在框内。按预览画面判断方向，顺时针为上 → 右 → 下 → 左。单路旋转预览用 5 或 6 标记目标，完成一次动作后按空格结算，Esc 退出。默认记录本地点位，不发送键鼠事件。

在一场点位回放中，18 个相同输出从首次明显变化到复核结束的中位数由 846 ms 降至 571 ms。该场没有逐轮真值，不能据此计算真人准确率。详细计时定义见[报告](../../../history/v9/V9-training.md)。

[方向和输入](../../../history/v9/V9-direction.md) · [点位](../../../history/v9/V9-points14.md) · [早期协议说明](../../../history/v9/V9-bursts.md) · [历史记录](../../../history/v9/field-notes.md) · [当前交接](../../../docs/HANDOFF.md)
