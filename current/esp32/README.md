# ESP32 · 精简版

[返回首页](../README.zh-CN.md) · [完整版](../full/) · [端侧试训记录](ESP32手势试训.md)

这里保留已开发的端侧原型。现有程序能分别验证传输、相机和部分推理环节。整套识别固件及 Full 的压缩权重尚待开发。

| 路径 | 内容 |
|---|---|
| [camera_bench](camera_bench/) · [Live-XIAO-14.cmd](Live-XIAO-14.cmd) | 本地 XIAO 分体实验，180° 非镜像，USB 传 14＋1 点至 PC。构建用 `./esp32/camera_bench/build.ps1 -SplitOnly`，输出到 `build/camera_bench_current`。见[现场记录](../../history/v9/field-notes.md)。 |
| [xiao](xiao/) | XIAO ESP32-S3 Sense 采集、学生模型和 ROI 头文件 |
| [stackchan](stackchan/) | 复核、权限和移动分析示例 |
| [frame.hpp](frame.hpp) | 早期 14＋1 点、84 字节帧协议。V9 的 PC 模拟包格式另见[协议说明](../../history/v9/V9-bursts.md)。 |
| [edge_bench](edge_bench/) | ESP-IDF 合成输入计时，需本地生成的权重头文件 |
| [camera_probe](camera_probe/) | 相机探针，需本地 ESP JPEG 组件和 esp32-camera |
| [Read-XIAO-Probe.cmd](Read-XIAO-Probe.cmd) | Windows 只读探针。先检查脚本内 ESP-IDF Python 路径和串口号。 |

## 在电脑上检查协议

在 `current` 目录运行以下命令。没有私人标注时只运行合成测试。

```sh
python tests/replay.py
g++ -std=c++17 tests/test.cpp -o build/esp32-test
./build/esp32-test
```

## 从 Full 裁切

1. 冻结已在独立场次验证的个人模型、点位映射、标签视角、训练划分和测试录像。公开 SHREC 结果单独归档。
2. 使用相同输入比较完整轨迹、14＋1 点、两组三帧及一张备用帧。使用每一时刻已经观测到的证据，避免用完成后的动作替代在线前缀。
3. 依次测试小型学生模型、量化和简化的等待成本表。复用 [edge_train](../pc/edge_train.py) 和 [edge_pack](../pc/edge_pack.py) 的端侧工具，先核对输入及权重格式。
4. 同时核对混淆矩阵、取消与误触、P50/P90、峰值 RAM、Flash 和板端每帧耗时。与 Full 在相同测试集上对照后再决定替换范围。

[硬件预算](hardware-audit.md) · [ToF 融合](tof-fusion.md) · [既有摄像头实验](../../history/legacy/V4手势与感光测试.md)
