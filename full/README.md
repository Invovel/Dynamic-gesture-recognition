# Full · 完整版

[首页](../README.zh-CN.md) · [V9 摄像头基线](v9/) · [实验报告](results.md) · [ESP32 裁切计划](../esp32/)

完整版先在 PC 训练。树莓派等平台等模型定型后再实测。这里有两条独立的数据路径，分别回答不同问题。

| 数据 | 输入与目标 | 用途 |
|---|---|---|
| SHREC 2017 | 22 个三维关节、14 类原始标签 | 测量完整骨架和缩减特征之间的差异 |
| 个人录制 | 操作者视角的左手、七个目标动作和干扰类 | 给 V9 提前复核调度提供证据 |

两个模型分开保存。SHREC 的旋转不能直接用作预览窗口里的顺逆时针画圈标签。V9 的启动与模型路径保持独立。

## 在没有私人数据时训练

从仓库根目录运行。推荐 Python 3.12 和独立虚拟环境。已有项目指定的 DD-Net 副本时跳过两条 Git 命令。[数据读取器](../tools/sampling_study.py) 会验证两个输入文件的 SHA-256。

```sh
python -m pip install -r full/requirements.txt
git clone https://github.com/fandulu/DD-Net.git References/DD-Net
git -C References/DD-Net checkout --detach f26a9994b0bafc41096fa269eab89c2757d71499
python -m full.train --shrec
python -m full.train --shrec-compact
```

结果保存在 `build/full/shrec/` 和 `build/full/shrec-compact/`。每个目录包含本地模型 `model.joblib` 和含分类别结果的 `report.json`。重复运行会覆盖同名产物，使用 `--out build/run2` 保留另一轮。缩减特征实验仍在 PC 使用相同规模的分类器。

## 训练个人模型

1. 用 [V9 单路预览](v9/) 录制多场动作，运行 `python -m pc.v9_session_export <场次.sqlite>` 导出原始相机坐标点位。保留掉帧和时间戳。不要提前镜像。
2. 按 [CSV 格式](manifest.example.csv) 在本地创建 `Database/full/labels.csv`。每行是一个人工确认的动作或干扰区间。文件相对 CSV 定位，帧号从 0 开始，头尾均包含。训练器会拒绝重叠区间和跨划分复用的场次或文件。原片和派生文件必须共用场次 ID。
3. 训练集包含 `left right raised lowered thumb cw ccw other`。使用操作者视角。建议分别采集两指、三指、不同速度、半圆折返、上下直线和画圈中止。把静止、无意移动、取消等干扰纳入 `other`。握拳取消等在线防护仍独立运行。
4. 按场次划分 `train`、`calibration` 和 `test`。事件不得来自模型自动打标。每段至少有六张合格左手观测。未达到六张的漏检应另外在整场回放中计入。CSV 示例仅说明格式，需补齐真实类别和区间。

```sh
python -m full.train --manifest Database/full/labels.csv
python -m full.replay SESSION_NAME --seed 42 --worker
python -m full.preview --seed 42
```

后两项还需要 [V9 本地模型和标定库](v9/V9-training.md) 以及 [PC 摄像头依赖](../pc/requirements.txt)。仅加载自己生成的可信 joblib 文件。Windows 可用 [Live-Full.cmd](Live-Full.cmd)，默认使用 `build/teacher` 环境。预览保留本地事件日志，不发送键鼠指令。

回放时将 SESSION_NAME 换成 `Database/v9/comparison` 中导出场次的目录名。两条路径共用 V9 的采样历史、旋转模型、参考库与随机种子，需事先将测试场次从这些资源的拟合数据中剔除。输出 JSON 的 base 是 V9 Early，fast 是 Full。只在相同结果窗口比较延迟，同时保留漏识别、重复和标签变化。测试场次的人工标签另用于核对输出。

## 本轮算法

- [特征](features.py)沿用 V9 的 41 维输入，增加 8 项时间和运动特征，以及按实际观测时间插值得到的 8 个位置上的掌心和三个指尖轨迹。公开完整版另保留 22 关节的三维运动、相对位置和关节间距。每个前缀只使用已经看到的观测。
- [训练](train.py)从第六个合格点位帧开始，每约 100 ms 取一次前缀，另保留已分段动作的末帧。128 棵极端随机树的输入按独立动作等权，避免慢动作因前缀较多而主导训练。
- [决策](model.py)按前两名得分差分组，在校准集上比较再等 100、200、300 ms 的正确率增量与时间代价。默认每等待一秒相当于 0.10 次误判，可用 `--delay-cost` 调整。某个等待时长至少有五个动作提供后续观测时才估计收益。存在正收益或缺少估计时继续等待。
- 个人模型将前缀与训练前缀匹配。每类至少要有三个校准动作才能估计模板距离上限，过远的参考不投票。触发提前复核仍需原接收器试算通过。普通复核、备用帧、取消和最终防护保留。
- 当前实验控制提前复核时机。自适应选帧、减少视觉检测次数和端侧量化分别留作后续对照。上线前需要独立的连续录像、按分钟计的误触和真人相机延迟测试。

## 研究依据与后续对照

| 研究 | 在本项目中的用途 |
|---|---|
| [AdaFrame，CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Wu_AdaFrame_Adaptive_Frame_Selection_for_Fast_Video_Recognition_CVPR_2019_paper.pdf) | 借鉴未来观测收益。实时端只允许访问历史，下一步比较相同帧预算下的选帧策略。 |
| [Early Classification of Time Series](https://arxiv.org/abs/2005.09945) · [Economy](https://github.com/YoussefAch/Economy) | 借鉴错误与等待的联合成本。这里用多分类分差和配对误差实现简化估计。 |
| [Make Skeleton-based Action Recognition Model Smaller, Faster and Better](https://github.com/fandulu/DD-Net) | 参考 DD-Net 的关节距离和运动特征。当前分类器为树集成。 |
| [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) | 下一步在相同前缀上保存教师分数，对照仅用硬标签与加入软标签的学生模型。 |

## 回归测试

在安装 PC 依赖和 Full 训练依赖后，从项目根目录运行 `python -m unittest discover -s tests`。仅验证 Full 特征、校准和数据隔离时，使用 `python -m unittest discover -s tests -p "test_full.py"`。相机、私人模型和 ESP-IDF 仍需各自的运行环境。
