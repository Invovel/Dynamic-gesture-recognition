# 动态手势识别

[English](README.md) · **简体中文** · [拍摄清单](docs/shot-list.csv) · [采样实验](docs/sampling-study.md)

![14 个手部点与派生掌心](docs/gesture.svg)

## V9 · 单路提前复核

按预览窗口中的方向画圈，顺时针为上 → 右 → 下 → 左。左手摊掌连续三帧且 14 个实点至少 10 个在框内即可准备。早期预测模型和复核结果一致时提前提交第二组，证据不足时继续采，保留两组三帧、备用帧和最终防护。

| 入口 | 用途 |
|---|---|
| [Live-V9-Early.cmd](Live-V9-Early.cmd) | 单路提前预测、个人参考匹配与复核 |
| [Live-V9-Turn.cmd](Live-V9-Turn.cmd) | 同一旋转模型的原调度基线 |
| [Compare-V9-Turn.cmd](Compare-V9-Turn.cmd) | 对比原采样、概率采样以及旋转模型 |

按 5 或 6 标记目标，做一次后按空格结算，Esc 退出。仅本机预览，默认保存点位，不发送键鼠。私人权重和数据未入库，首次运行需准备本地模型和标定库。

[训练方法与回放结果](docs/V9-training.md) · [交接与历史版本](docs/Gestures-V9-HANDOFF.md) · [传输协议](docs/V9-bursts.md)

00:25 单路点位回放的 18 个同结果动作，从首次明显变化到复核的中位耗时从 846 降至 571 毫秒，按更早的起势信号则从 897 降至 661 毫秒。真人时延仍待复测。

## 数据集与早期版本

**v1 · 14＋1 · 单次动作 1～1.5 秒**

[电脑摄像头录制、逐帧快照和 SQLite 特征库](docs/webcam.md) · [三套手部模型与调用路径](Models/README.md)

已按来源标称帧率筛出 **592 段 SHREC 动作**，涵盖 14 类，训练 441 段、测试 151 段。自录按动作起止时间计算，帧率不限于某个固定值。[来源及筛选规则](docs/datasets.md) · [分类统计](docs/v1-counts.csv)

目前可以在电脑上回放公开骨架、比较采样策略、生成单手关键点候选标注，并检查录制视频。还没有可烧录的完整固件。ToF 与相机同步、端侧推理速度和机器人响应时间均待实测。

## 左手自编手势

双击 Record-All.cmd，左手自行编排，右手照常用鼠标。按 2 切换双手摊开，按 3 切换双手同时握拳。每段单独确认，退出后离线分段，之后再定义用途。详见[个人录制与分段](docs/webcam.md)。

## 旧版相机对照实验（可选）

先用手机或固定相机拍摄。**一类动作一个文件，每个正例文件做三遍。** 可先交左滑、右滑、顺时针画圈、捏合、取消、空场这 6 段，确认取景后再补齐 [18 段拍摄清单](docs/shot-list.csv)。完整一轮约 3～4.5 分钟素材，含 12 类手势和 6 类干扰或取消场景。

|项目|建议规格|
|---|---|
|画面|横屏 1920×1080，优先原生 60 fps，可用 30 fps。最低建议 1280×720。保留原速 MP4 或 MOV，优先 H.264。|
|机位|固定后摄 1×，视角接近未来传感器，手掌朝镜头，镜头至掌心先取 35 cm。距离范围 30～40 cm，横向总行程约 25 cm。|
|每段|10～15 秒。头尾各留 1 秒静止，三遍动作分别约 1.5、1.25、1 秒，按起势到完成计时。每遍之间停约 1 秒，复位动作单独标注。空场和静止负例持续录制即可。|
|质量|光照均匀，指尖和腕部清楚。除出框负例外，全手留在画内。不开镜像、慢动作、插帧、美颜或动态裁切，不叠加骨架。无需录音。|
|方向|以保存后未镜像的画面为准。左右、顺逆时针都按看录像的人判断。手别字段填写表演者实际使用的左手或右手。|

1. 用清单中的文件名，例如 P01_S01_R_02_right.mp4。P01 是匿名参与者，S01 是场次，R/L 是右手或左手，N 表示手不入镜。保留原扩展名。
2. 将原片放入 Database/recordings/raw/。换人、换手或换机位时新建场次。不要提前跳帧，也不要剪掉停顿、失败或折返。原片保留后，才能在同一动作上比较不同采样方法。
3. 筛选时用 [分段模板](docs/segments-template.csv) 记录每遍起止毫秒、动作、复位和取消，时间从文件开头计算。将同一原片及其所有派生样本放在同一数据划分中。首轮用于调试，正式评估按参与者或场次留出独立测试集。
4. 安装 FFmpeg 并将 ffprobe 加入 PATH 后运行下方命令，查看 build/video-check.csv。工具读取画幅、实际平均帧率、时间戳间隙、时长和重复文件。还需目视检查清晰度、方向和遮挡。

~~~powershell
python tools/check_videos.py
~~~

手机视频可评估点位与提前判别。后续要验证融合，需同时采集 ToF 原始分区、状态、时间戳、相机帧号和标定版本。不要把两次独立拍摄按帧号强行拼接。

## 系统分工

|模块|计划职责|
|---|---|
|VL53L7CX|以 [4×4、60 Hz](https://www.st.com/resource/en/user_manual/um3038-a-guide-to-using-the-vl53l7cx-timeofflight-multizone-ranging-sensor-with-90-fov-stmicroelectronics.pdf) 为主观测目标。8×8、15 Hz 用于空间分辨率对照。|
|XIAO ESP32-S3 Sense|给深度与图像打统一时间戳，提取手部姿态并发出关键观测。相机采集与独立骨架输出分别统计，完整骨架目标约 30 fps。|
|电脑 → StackChan Core|先由电脑校准、融合和分析，最终迁移到机器人。按可信设备身份和动作白名单控制执行。SD 模板与屏幕共用总线的验证留到联调阶段。|

目标是单帧从采集到可用结果小于 100 ms，已唤醒时从最后必要动作证据到发令约 120 ms 以内。另报起势到发令时间。首次候选可以用于预览，执行仍需新证据和授权。

现有 [v1 协议](frame.hpp) 使用 14 个实测或估计点与 1 个派生掌心，共 84 字节。掌心为 00、04、07、10、12 的均值，缺任一点即不可用。[11＋1 等候选布局](docs/sampling-study.md) 只用于对照。当前 [分析器](stackchan/analyzer.hpp) 仅演示左右移动与权限筛选，未接入执行器。

## 数据与实验

下列数据源分别建索引，互相没有时间配对。原始素材、下载文件和生成数据仅保存在本地。源文件和权重的使用及再分发条件以各自来源为准。

|来源|已核对规模|用途|
|---|---:|---|
|[SHREC 2017 / DD-Net](https://github.com/fandulu/DD-Net/tree/f26a9994b0bafc41096fa269eab89c2757d71499/data/SHREC)|1,960 段训练、840 段测试|14 类动态手势，逐帧 22 个三维点|
|[CERTH 动态 ToF](https://doi.org/10.5281/zenodo.17386447)|40 段，3,109 帧|招手、旋转、停止，一位参与者|
|[ST VL53L8CX](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/hand_posture/datasets)|11,448 帧|8 类静态手势与背景|
|[hands-up](https://github.com/rm-ccu/hands-up)|365 帧|8×8 深度参照|
|[Kinivi](https://github.com/kinivi/hand-gesture-recognition-mediapipe)|5,296 个轨迹窗口、4,787 个姿态样本|指尖运动、静态分类|
|本地 Mainview|11 张照片|人工初标复核，不作为独立测试集|

以下为另一种点位布局的历史实验。在 151 段长度为 30～45 帧的 SHREC 测试动作上，new14 布局保留全段稀疏帧时，输入观察数由 5,568 降至 1,327，判对 117 段。全帧判对 118 段，仅看前 20 帧中的 5 帧判对 85 段。**首轮保留完整动作时段。** 实验使用已分段的骨架，不能据此推断板端提速或真实误触率。[实验方法与限制](docs/sampling-study.md)

## 在电脑上复现

以下 PowerShell 命令从项目根目录执行。已在 Windows、Python 3.14 下验证。整理公共数据只需 Git 和 NumPy，首次下载需要联网。

~~~powershell
python -m venv build/teacher
build/teacher/Scripts/python.exe -m pip install numpy==2.5.5
build/teacher/Scripts/python.exe tools/collect_data.py --fetch
build/teacher/Scripts/python.exe tools/select_v1.py
build/teacher/Scripts/python.exe tools/sampling_study.py
~~~

[数据格式](docs/datasets.md)说明如何读取 Database/processed/index.csv 与 7 个 NPZ 文件。已有原始数据时，去掉 --fetch 即可离线重建。实验输出在 build/sampling/。

可选步骤会下载更多参考库与 MediaPipe 模型。最后一条命令需要本地 Database/Mainview/images 和 labels，候选标注写入 build/candidates/。

~~~powershell
python tools/references.py
build/teacher/Scripts/python.exe -m pip install -r pc/requirements.txt
build/teacher/Scripts/python.exe -m unittest discover -s tests
build/teacher/Scripts/python.exe tools/hardware_budget.py
build/teacher/Scripts/python.exe pc/teacher.py
~~~

在 Visual Studio 开发者命令行测试 C++17 接口。缺少本地标签时只运行合成用例。

~~~powershell
python tests/replay.py
cl /nologo /EHsc /std:c++17 /Febuild\test.exe /Fobuild\test.obj tests\test.cpp
build/test.exe
~~~

## 设计文档

[实施计划与早期视觉方案](docs/plan.md) · [双传感器标定](docs/tof-fusion.md) · [提前预测](docs/early-gesture.md) · [硬件预算](docs/hardware-audit.md) · [源码版本](docs/upstream.lock.json)
