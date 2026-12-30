# 数据索引 / Dataset index

Run from `current/` with NumPy installed. 在 `current` 目录运行，先安装 NumPy。

~~~powershell
python tools/collect_data.py --fetch
~~~

The command downloads missing sources, verifies pinned revisions and archive hashes, then rebuilds seven arrays and one index. Omit --fetch for an offline rebuild. Existing source trees must match the pinned revisions. Generated output lives in Database/processed/ and stays out of Git.

首次运行会补齐缺失的公开资料，核对仓库版本与压缩包校验值，再重建 7 个数组和 1 份索引。离线重建时省略 --fetch。原始文件保留在 References/，生成结果位于 Database/processed/。本地照片和拍摄原片单独保存。

## Reading a record / 读取一条记录

~~~python
import csv
from pathlib import Path
import numpy as np

base = Path("Database/processed")
with (base / "index.csv").open(encoding="utf-8", newline="") as stream:
    row = next(r for r in csv.DictReader(stream) if r["dataset"] == "certh")
with np.load(base / (row["dataset"] + ".npz"), allow_pickle=False) as archive:
    sample = archive["values"][int(row["start"]):int(row["stop"])]
print(row["label"], sample.shape)
~~~

Offsets are zero-based and stop is exclusive. Each file has its own offsets. The pair (dataset, item_id) identifies a record. The source field stores a source path or a zero-based local row number.

每个数组独立编号，start 从 0 开始，stop 不含在内。联合使用 dataset 与 item_id 定位记录。source 为压缩包内文件路径或原始行号。下表中 T 表示本条记录的时间步数，单帧和单窗口记录都保留首维 1。

|dataset|Records / 记录数|Sample shape / 单条形状|Meaning / 含义|
|---|---:|---|---|
|shrec_train|1,960|T × 22 × 3|World XYZ skeletons, 115,256 frames / 世界坐标骨架|
|shrec_test|840|T × 22 × 3|Held-out sequences, 49,713 frames / 保留测试划分|
|certh|40|T × 3 × 64|Preprocessed multi-sensor observations / 已处理的多传感器数值|
|st_l8|162|T × 4 × 64|ST log chunks, 11,448 frames / 日志分块，按原文件夹姿态分类|
|hands_up|365|1 × 8 × 8|VL53L8CX distance in mm / 距离毫米值|
|kinivi_history|5,296|1 × 16 × 2|Relative fingertip XY windows / 相对指尖轨迹窗口|
|kinivi_pose|4,787|1 × 21 × 2|Normalized hand XY / 归一化手部坐标|

- [SHREC / DD-Net](https://github.com/fandulu/DD-Net/tree/f26a9994b0bafc41096fa269eab89c2757d71499/data/SHREC) preserves coarse labels 1–14. The source preprocessing used median filtering. 保留原始粗分类编号，不把预处理骨架当作在线测量。
- [CERTH / Zenodo](https://zenodo.org/records/17386447) has 15 comehere, 13 spin and 12 stop sequences from one participant. The archive contains numeric NPZ files. Preserve the original axes and values. 不将数值当成毫米或 RGB，不假定帧率或跨人泛化能力。
- [ST posture data](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/hand_posture/datasets) uses channels target_status, valid, signal_per_spad and distance_mm. Preserve the original validity mask. 文件夹标签描述整段，逐帧 GestureGT 与起止时间请查原压缩包。不要把 162 个分块当作 162 个独立动作。
- [hands-up](https://github.com/rm-ccu/hands-up) and [Kinivi](https://github.com/kinivi/hand-gesture-recognition-mediapipe) retain source class names. Frames and adjacent windows may overlap or repeat. 样本可能重复或高度相关，不能随机拆开相邻窗口评估泛化。

## Own recordings / 自录素材

Use [the shot list](shot-list.csv) and keep the originals in Database/recordings/raw/. Copy [the segment header](segments-template.csv) to Database/recordings/segments.csv once. Add one row per interval. Store times in milliseconds from the start of the original clip. Use outcome values completed, reset, cancelled, negative or review. Leave unknown values empty. A negative clip can have one row covering its full duration.

按[中文录制指引](../../history/guide.zh-CN.md)保留原片。每个时间段单独一行。completed 是有效动作，reset 是回位，cancelled 是中途取消，negative 是干扰或无动作，review 是待确认。时间按保存后的视频起点计算。没有测量的字段留空。训练用原片先征得参与者同意，尽量只拍手和前臂。未经确认不公开素材。

No label or timestamp links any two public sources. Synchronized camera and ToF recordings from the target rig are still needed. 当前公开数据不能合成真实同步样本。
## v1 · 14+1 · 1.0–1.5 s

Run python tools/select_v1.py after collection. It writes only the selected SHREC sequences to Database/selected/v1/shrec_train.npz and shrec_test.npz. Read the matching index.csv with the same start-inclusive, stop-exclusive slicing as above. Keep the original train/test split. The [per-class counts](v1-counts.csv) are a reproducible summary, not a balanced benchmark. The X and plus classes have just one training sequence each.

采集后运行 python tools/select_v1.py。入选目录 Database/selected/v1/ 仅收录符合条件的 SHREC 骨架，索引偏移针对筛选后的新数组。源文件、训练和测试划分保留。按[原始论文第 2 页](https://diglib.eg.org/server/api/core/bitstreams/bc8f55ce-6802-425d-b6a1-463e5a913532/content#page=2)标称 30 fps，用样本数除以 30 估算片段时长。DD-Net 预处理数据没有逐帧时间戳，片段可能包含停顿。类别名沿用 [DD-Net 标签顺序](https://github.com/fandulu/DD-Net/blob/f26a9994b0bafc41096fa269eab89c2757d71499/SHREC/SHREC_coarse_1D_heavy.ipynb)，原库旋转类别不直接等同于掌心画圈。

|Status / 收录标识|Meaning / 规则|
|---|---|
|selected|1000 ≤ duration_ms ≤ 1500. 按单次动作判断，包含两个边界。|
|short / long|Outside the window. 从主集剔除，不截断、不补帧。|
|review|Missing or invalid timing. 未知时长不推测。|
|negative / cancelled / reset|Keep separate. 干扰、取消、复位不算正动作。|
|reference|CERTH 缺少经核实的时基，Kinivi 是窗口或姿态，ST 和 hands-up 是静态深度参照。均不进入 v1 动作集。|

For private video, copy docs/segments-template.csv to Database/recordings/segments.csv before labeling. Use end_ms minus start_ms for each completed motion. The script classifies intervals in local.csv without extracting video or mixing them into SHREC. 自录用实际起止毫秒，排除等待和复位。30 fps 的 36 帧与 60 fps 的 72 帧都可以表示 1.2 秒。当前筛选器不把自录视频自动转换为带真值的骨架。

The output shape is T × 15 × 3. Point order is compatible with the existing v1 anatomy, in the source world coordinate system. 输出第 00 点为腕，01–03 拇指 MCP、IP、尖，04–06 食指 MCP、PIP、尖，07–09 中指 MCP、PIP、尖，10–11 无名指 MCP、尖，12–13 小指 MCP、尖，14 为 00、04、07、10、12 的坐标均值。骨架源不含逐点可见性真值。该数组保留世界坐标，不能直接作为相机二维通信包发送。
