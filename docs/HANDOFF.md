# Gestures 统一交接

2026-12-30 · [main](https://github.com/Invovel/Dynamic-gesture-recognition/tree/main) · [代码与入口](../current/) · [版本历史](../history/README.md) · [迁移清单](../history/migration.csv)

**只在 `main` 的 `current/` 维护实现。** 默认可用的个人预览是 [V9 Early](../current/Live.cmd)。Full 已包含分类、校准、训练和回放代码，个人模型仍缺人工划分表与独立场次。ESP32 版分体实验已通过本地编译，尚未完成两板联调。XIAO 和 StackChan 是建议设备，电脑预览无需 StackChan。

## 版本与文件去向

| 合并来源 | 保留内容 |
|---|---|
| [原 main · c179fdf](https://github.com/Invovel/Dynamic-gesture-recognition/commit/c179fdf4cb1804d9dd66dbfb27e768dccb7c4b6e) | 操作者视角的 V9 旋转、提前复核、个人白名单和回放 |
| [Full 首轮 · 75c2a9b](https://github.com/Invovel/Dynamic-gesture-recognition/commit/75c2a9bbb4323948e388ed191d53ade9fd08dbb2) → [第二轮 · 88b2ae4](https://github.com/Invovel/Dynamic-gesture-recognition/commit/88b2ae4f509edcc7187a85f5cd372311ade2cdf7) | 原 `codex/full-esp32` 的 Full 双分类器、等待代价校准、本地分析和 ESP32 工程。旧提交沿 main 历史可查 |
| 本地分体实验 | 180° 非镜像 ROI、`camera_bench`、USB 工具、分体测试及现场结论 |

整理前的 444 个来源文件对应 243 个规范位置。158 对重复内容保留一份，其中 32 对字节相同、126 对仅换行不同。另有 43 对实际差异，分别处理路径、调度、ROI 和文档。Main 独有 19 项、Full 独有 23 项。统计包含本地执行规范，仓库不分发该文件。公开迁移表保留源码去向及整理时的哈希，另记录一份已去重的 MediaPipe 模型。后续文档和代码更新以 Git 为准。

旧 `docs/Gestures-V9-HANDOFF.md` 和 `full/v9/Gestures-V9-HANDOFF.md` 已由本文件取代。[历史现场记录](../history/v9/field-notes.md) 只说明当时条件。[history/legacy](../history/legacy/) 收录早期脚本和报告，[history/v9](../history/v9/) 收录 V9 证据。历史脚本调用 current 的公共实现。

## 本地环境

1. 新克隆先按[首页](../README.md)运行离线测试。源码可以直接读取根目录的 `Models/manifest.json`，无需权重或目录联接。
2. 已有资产时，将 `Database`、`Models`、`References`、`build` 放在仓库根目录。Windows 用 PowerShell 7 运行 [link-local.ps1](../current/tools/link-local.ps1)。`current` 中的四个同名联接共享原目录。不要递归清空联接。换机器时检查联接目标并重新创建本地 Python 环境。
3. 预览和录制脚本使用 `build/teacher`，Full 与 Check.cmd 使用 PATH 中的 Python，并加载 teacher 包。使用同一 Python 小版本。若已有可用环境，直接复用。新环境可从仓库根目录按下列步骤准备。

```powershell
python -m venv build\teacher
.\build\teacher\Scripts\python.exe -m pip install -r current/pc/requirements.txt -r current/full/requirements.txt
$env:Path = "$PWD\build\teacher\Scripts;$env:Path"
Set-Location current
```

模型来源见 [Models](../Models/README.md)。`Models/v9` 存 axis、direction、turn-screen 与旧方向权重。`Database/v9/calibration/active.json` 选择本机标定库，`Database/v9/early-screen` 存 prefix.xml 和 references.json。`Database/recordings/raw` 存原片，`Database/v9/comparison` 存 SQLite、NPZ 和事件。`Database/xiao_bench` 存现场数字。以上资产及 `build` 下的日志、模型和恢复材料均留在本地。

## 使用入口

以下路径相对 `current/`。预览、训练和接入设备均为独立操作，离线检查不会自动启动这些任务。

| 任务 | 入口与条件 |
|---|---|
| 本机完整检查 | [Check.cmd](../current/Check.cmd) 校验三个手部模型并运行单元测试。仅有源码时使用首页的 unittest 命令 |
| V9 | [Live.cmd](../current/Live.cmd) 调用 `full/v9/Live-V9-Early.cmd`，同方向基线为 `Live-V9-Turn.cmd`。左手摊掌连续三帧，每帧至少 10/14 点在框内。上→右→下为顺时针。默认只保存本地点位，Esc 退出 |
| Full 分析 | [Analyze-Local.cmd](../current/full/Analyze-Local.cmd) 读取已结束场次，刷新 `build/full/local/inventory.json` 和 `candidates.csv`，有标注表也不自动训练。候选表包含本地路径 |
| 个人 Full | [训练与回放](../current/full/README.zh-CN.md) 要求人工确认 `Database/full/labels.csv`，按整场隔离 train、calibration、test。`Live-Full.cmd` 默认读取 `build/full/personal/model.joblib`，只加载自己生成的可信文件 |
| XIAO | [分体预览](../current/esp32/Live-XIAO-14.cmd) 要求匹配的 180° 非镜像固件，默认 COM4，曝光 −1，背景补选关闭。只记录数字。`Read-XIAO-Probe.cmd` 用于另一种探针固件。串口工具另需 pyserial 与对应的本机 ESP-IDF 环境 |

共享代码在 [pc](../current/pc/)、[tests](../current/tests/) 和 [tools](../current/tools/)。[ESP32 帧](../current/esp32/frame.hpp) 为 84 字节二维 14＋1 点，分体 USB 另有诊断头和方向标志。[PC V9 队列](../current/pc/v9_burst.py) 使用 [24 字节控制头和 114 字节姿势包](../current/pc/v8_flow.py)。PC 队列耗时不能替代真实板间时延。

## 验证记录

Windows，Python 3.14.0、NumPy 2.5.5、OpenCV contrib 5.1.0.95、MediaPipe 0.10.35、scikit-learn 1.8.0、joblib 1.5.3。使用已安装依赖，未做全新环境联网安装。完整日志保存在本地 `build/reorg-20261230` 与 `build/publish-main-20261230`。

| 范围 | 结果 |
|---|---|
| 单元测试 | 整理前 Main 161 通过，Full 174 项中跳过 57。整合后本机 180 通过，零跳过。隔离源码副本无个人资源，123 通过、57 跳过。joblib 读取测试模型时有 NumPy 弃用警告 |
| 入口联通 | 三个手部模型通过哈希核对。模拟摄像头和窗口，4 帧合成空图经过真实 MediaPipe 与 V9 路径，临时 SQLite 由 Full 成功读回 |
| 固定回放 | 种子 22964957，fixed 模式。整理前后 base.json、fast.json、paired.csv、metrics.json 逐字节相同。18 对同结果动作从首次进度到复核的中位时间 842 → 560 ms。旧 worker 记录 846.33 → 571.27 ms。没有逐轮真值 |
| Full | 本机分析仅有两场带可用候选，尚不足以独立三分。公开 SHREC 的输入哈希和 1960/840 数量已核对，本轮未重训 |
| C++ 与固件 | MSVC 编译 5 个测试源，协议检查 11 帧通过。ESP-IDF 6.1、Clang 21 构建 SplitOnly 成功，输出 `build/camera_bench_current/xiao_bench.bin`。保留旧构建，未刷写，未操作真实设备 |

[Full 第二轮报告](../current/full/results.md) 的 SHREC 拟合/校准/测试为 1568/392/840，种子 42。22 关节自适应 743/840，中位 1033 ms，14＋1 点为 712/840、中位 1067 ms。两项都是已分段 PC 骨架实验，官方测试集曾复用。摄像头识别率、空场误触和板端速度需独立评估。

## 复现、下一步与回退

以下命令从 `current` 运行，按需要单独选择。`SESSION_NAME` 代表已导出并与拟合数据隔离的场次。先核对输入及输出目录，训练默认会更新同名产物。公开训练需要 [DD-Net 固定版本与数据](../current/full/README.zh-CN.md)，V9 训练前需核对[标签方向和权重](../history/v9/V9-training.md)。

```powershell
python -m pc.v9_latency SESSION_NAME --seed 22964957 --dest "build/recheck-$(Get-Date -Format yyyyMMdd-HHmmss)"
python -m full.train --shrec
python -m full.train --shrec-compact
python -m full.train --manifest Database/full/labels.csv
python -m full.replay SESSION_NAME --seed 42 --worker
python -m pc.v9_turn_train
python -m pc.v9_early_train
.\esp32\camera_bench\build.ps1 -SplitOnly
```

1. 先人工核对候选和场次隔离，不能将提示或模型预测当真值。独立测两指和三指画圈、向下、左摆、握拳和空场，记录漏报、错向、重复、每分钟误触及 P50/P90。
2. 分体实验曾连续两轮跟踪不稳定，空场仍有完整点位输出。关闭背景补选后尚未真人验收。保留暂停状态，新增采集需另行授权。个人模型验证后，再评估压缩、内存、功耗及真实采集端到接收端的链路。
3. 需要查看合并前的源码时，使用上方提交链接或 `git show 88b2ae4:full/README.md`。原工作区的 `python build/reorg-20261230/recover.py` 可在内存中核验原始 444 项，追加一个仓库外不存在的目录可重建旧布局。它依赖本地增量备份，不随 Git 分发。完整本地现场档案保存在 `build/publish-main-20261230/field-notes.md`。
