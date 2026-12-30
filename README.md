# Gestures · 动态手势识别

[English](current/README.md) · [当前版本](current/README.zh-CN.md) · [项目交接](docs/HANDOFF.md) · [版本历史](history/README.md)

通过手部关键点识别左手移动、画圈等动态手势。**`main` 是唯一维护分支，所有运行代码都在 [current/](current/)**。V9 Early 提供摄像头预览，Full 用于训练和离线评估，ESP32 目录保留端侧原型。预览默认记录本地点位，不发送键鼠指令。

| 目标 | 入口 | 需要准备 |
|---|---|---|
| 先跑离线测试 | [测试目录](current/tests/) | Python 依赖即可，见下方命令 |
| 使用 V9 Early 预览 | [Live.cmd](current/Live.cmd) · [其他 V9 入口](current/full/v9/README.md) | 摄像头、手部模型、V9 权重及个人标定库 |
| 盘点本机录制 | [Analyze-Local.cmd](current/full/Analyze-Local.cmd) | 已结束的 V9 场次。仅生成分析报告 |
| 训练或回放 Full | [训练说明](current/full/README.md) · [SHREC 结果](current/full/results.md) | 公开骨架或独立标注的个人场次。个人预览另需可信的个人模型 |
| 查看 XIAO 与 StackChan | [ESP32 工程](current/esp32/README.md) | ESP-IDF 与本地模型头文件。两板端到端验收待完成 |

## 新克隆后的第一次测试

从仓库根目录运行。以下命令适用于 Windows PowerShell 和 Python 3.14，不使用摄像头、串口或个人权重。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r current/pc/requirements.txt -r current/full/requirements.txt
Set-Location current
..\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests
```

2026-12-30 在已安装依赖的隔离源码副本上，180 项中 123 项通过，57 项因缺少本地模型或录制而跳过。配置完整资源的本机通过全部 180 项。详见[验证范围](docs/HANDOFF.md)。

## 使用本地资源

GitHub 只提供源码、文档、测试和配置示例。`Models/` 仅含[来源说明](Models/README.md)与[校验清单](Models/manifest.json)。原片、数据库、个人标注、模型权重、参考数据与构建产物均由本机管理。首次运行测试无需下载它们。

已有资源的 Windows 工作区可以从仓库根目录运行以下命令。先将真实资源放在根目录，使用 PowerShell 7 创建目录联接。脚本会检查现有路径，联接内的写入会直接修改真实目录。

```powershell
New-Item -ItemType Directory -Force -Path Database,References,build | Out-Null
.\current\tools\link-local.ps1
```

[Check.cmd](current/Check.cmd) 会先验证三个手部模型，仅适用于已备齐模型的工作区。Windows 预览脚本使用 `build/teacher/Scripts/python.exe`，配置方法见[交接文件](docs/HANDOFF.md)。[历史索引](history/README.md) 和 [迁移清单](history/migration.csv) 可用于查找旧版路径。
