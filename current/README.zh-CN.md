# Gestures Windows 运行指南

[English](README.md) · **简体中文** · [项目首页](../README.zh-CN.md) · [启动脚本](#选择启动脚本) · [项目交接](../docs/HANDOFF.md)

本目录是唯一维护的代码目录。刚克隆仓库时，先运行[离线测试](../README.zh-CN.md#快速开始)。以下步骤适用于已有本地资源的 Windows 工作区。

## 连接本地资源

每个资源目录在仓库根目录保留一份。GitHub 上的 `Models/` 只包含[模型说明](../Models/README.md)和[校验清单](../Models/manifest.json)。

| 目录 | 内容 |
|---|---|
| `Database/` | V9 录制、标定库、采样历史和提前预测模型 |
| `Models/` | MediaPipe 手部模型、V9 方向与旋转权重、其他本地检查点 |
| `References/` | 固定版本的数据集和外部硬件组件 |
| `build/` | 预览环境、Full 模型、实验报告和固件构建产物 |

从**仓库根目录**用 PowerShell 7 运行[联接脚本](tools/link-local.ps1)。脚本会检查已有路径，并在 `current/` 下创建 Windows 目录联接。通过联接写入会直接修改原文件。仅创建空目录还无法启动预览。

```powershell
New-Item -ItemType Directory -Force -Path Database,References,build | Out-Null
.\current\tools\link-local.ps1
```

## 准备预览环境

V9 启动脚本使用 `build\teacher\Scripts\python.exe`。已有可用环境可跳过前两条命令。最后一条命令让当前 PowerShell 会话中的 [Check.cmd](Check.cmd) 和 Full 启动脚本使用同一个 Python。

```powershell
python -m venv build\teacher
.\build\teacher\Scripts\python.exe -m pip install -r current/pc/requirements.txt -r current/full/requirements.txt
$env:Path = "$PWD\build\teacher\Scripts;$env:Path"
```

## 选择启动脚本

以下路径相对 `current/`。在 GitHub 上点击链接可查看脚本内容，运行时请打开本地文件。

| 启动脚本 | 用途 |
|---|---|
| [Live.cmd](Live.cmd) | 启动 V9 Early 并在本机记录点位，需要 [V9 权重与标定库](../history/v9/V9-training.md) |
| [Live-V9-Turn.cmd](full/v9/Live-V9-Turn.cmd) · [Compare-V9-Turn.cmd](full/v9/Compare-V9-Turn.cmd) | 运行原调度基线或四路对照，详见 [V9 操作说明](full/v9/README.md) |
| [Analyze-Local.cmd](full/Analyze-Local.cmd) | 读取已结束的 V9 场次，刷新 `build/full/local/inventory.json` 和 `candidates.csv`，不会启动训练 |
| [Live-Full.cmd](full/Live-Full.cmd) | 加载 `build/full/personal/model.joblib`，也可用 `--model` 指定可信的个人模型。参见[训练方法](full/README.zh-CN.md)和[实验结果](full/results.md) |
| [Live-XIAO-14.cmd](esp32/Live-XIAO-14.cmd) | 通过 USB 对接 180° 非镜像分体固件。先核对串口与 [ESP32 配置](esp32/README.zh-CN.md) |

[录制手势](docs/webcam.md) · [数据格式](docs/datasets.md) · [PC 代码](pc/) · [测试](tests/) · [工具](tools/) · [版本归档](../history/README.md)
