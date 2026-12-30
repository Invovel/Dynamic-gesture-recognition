# 动态手势识别

[English](README.md) · **简体中文**

[快速开始](#快速开始) · [摄像头预览](#摄像头预览) · [实验结果](#实验结果) · [硬件进度](#硬件进度) · [项目导航](#项目导航)

项目通过连续的手部关键点识别左手滑动、顺时针和逆时针画圈等动作。**V9 Early** 根据已观察到的运动轨迹决定何时请求第二组采样，接收端复核后再在预览窗口显示结果。

所有代码统一在 `main` 分支的 [current/](current/) 目录维护。初次体验可以直接跑离线测试，无需摄像头、开发板或个人录制。

| 想做什么 | 从哪里开始 | 需要准备什么 |
|---|---|---|
| 运行离线测试 | [快速开始](#快速开始) | Python 和依赖包 |
| 在电脑上预览手势 | [V9 Early](current/full/v9/README.md) · [Live.cmd](current/Live.cmd) | 摄像头、手部模型、V9 权重和个人标定库 |
| 盘点已有录制 | [Analyze-Local.cmd](current/full/Analyze-Local.cmd) | 已结束的 V9 场次。脚本只生成报告，训练需单独启动 |
| 训练或回放 Full 版 | [Full 指南](current/full/README.zh-CN.md) · [标注示例](current/full/manifest.example.csv) | 公开 SHREC 骨架或人工标注的个人场次 |
| 了解 ESP32 版 | [ESP32 指南](current/esp32/README.zh-CN.md) | ESP-IDF 及各工程所需的本地组件 |

## 快速开始

在仓库根目录打开 **Windows PowerShell**，使用 **Python 3.14** 创建独立环境并运行[测试套件](current/tests/)。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r current/pc/requirements.txt -r current/full/requirements.txt
Push-Location current
..\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests
Pop-Location
```

2026-12-30 的验证中，仅含源码且已安装依赖的副本通过 **123 项**，另有 **57 项**因缺少本地资源跳过。完整工作区的 **180 项**全部通过。[Check.cmd](current/Check.cmd) 还会校验三个本地模型文件，备齐后再使用。

## 摄像头预览

1. 按[本地配置指南](current/README.zh-CN.md)连接资源目录，准备预览环境。
2. 从仓库根目录运行 `.\current\Live.cmd`。**左手摊掌**连续保持三帧，每帧至少有 14 个关键点中的 10 个在框内。
3. 按预览画面中的方向画圈。顺时针依次经过上、右、下、左。按 **Esc** 退出。

预览默认在本机记录点位，不发送键鼠指令。需要比较响应速度时，可用同一旋转模型[对照原调度和提前复核](current/full/v9/README.md)。

## 实验结果

| 实验 | 观察结果 | 适用范围 |
|---|---|---|
| [V9 Early 点位回放](history/v9/V9-training.md) | 从首次明显运动到复核的中位时间由 **846 ms 降至 571 ms** | 同一场录制中 18 对输出相同的动作，采用 worker 模式。真人时延和准确率仍待独立验证 |
| [Full 在 SHREC 2017 上的表现](current/full/results.md) | 自适应判断中，22 关节方案判对 **743/840** 段，14 点加掌心方案判对 **712/840** 段 | 在电脑上评估已分段的骨架，开发期间多次使用同一测试集 |

公开数据与个人预览的标签定义不同。[Full 个人预览](current/full/Live-Full.cmd) 需要使用独立标注的个人场次训练，并加载可信模型。仓库不含这份个人权重。

## 硬件进度

[ESP32 相机原型](current/esp32/camera_bench/) 通过 USB 向电脑发送 14 个关键点和派生掌心。采集端建议使用 XIAO ESP32-S3 Sense，嵌入式[接收端](current/esp32/stackchan/)可参考 StackChan。电脑预览无需 StackChan。分体固件已在本机编译通过，跟踪稳定性、两板端到端时延和功耗仍需实机验证。

## 项目导航

- **运行与开发** · [启动脚本和本地配置](current/README.zh-CN.md) · [PC 代码](current/pc/) · [工具](current/tools/)
- **数据与模型** · [录制指南](current/docs/webcam.md) · [拍摄清单](current/docs/shot-list.csv) · [数据格式](current/docs/datasets.md) · [采样实验](current/docs/sampling-study.md) · [模型来源](Models/README.md) · [校验清单](Models/manifest.json)
- **版本追溯** · [项目交接](docs/HANDOFF.md) · [版本历史](history/README.md) · [新旧路径对照](history/migration.csv)

录制、个人标注、数据库、权重和构建产物均留在本机。详细实验报告以中文为主。
