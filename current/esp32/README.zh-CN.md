# ESP32 版 · 端侧手势识别

[English](README.md) · **简体中文** · [项目首页](../../README.zh-CN.md) · [运行指南](../README.zh-CN.md) · [Full](../full/README.zh-CN.md)

[相机原型](camera_bench/) 通过 USB 向电脑发送 14 个关键点和派生掌心。**使用当前分体预览无需 StackChan。** 分体固件已在本机编译通过，完整双板识别固件和 Full 压缩权重仍在开发中。

## 建议设备

| 分工 | 建议设备 | 更换设备时需要核对 |
|---|---|---|
| 图像采集与手部定位 | 搭配 OV3660 的 XIAO ESP32-S3 Sense | 相机驱动、GPIO 映射、PSRAM、Flash 和 USB 接口 |
| 复核与显示 | 现有 USB 预览使用电脑，嵌入式接收端可参考 StackChan | 数据包解码、内存预算、时序和输出权限 |

[采集端](xiao/)和[接收端](stackchan/)沿用早期目录名。其他开发板需要适配和实测。移植前请核对[目标配置](camera_bench/sdkconfig.defaults)、[相机引脚](camera_bench/main/split.cpp)和[构建脚本](camera_bench/build.ps1)。当前构建目标为 ESP32-S3，配置为 8 MB Flash 和八线 PSRAM。

## 在电脑上检查协议

在 `current/` 下使用 Python 和 C++17 编译器。缺少本地标签时只运行合成用例。回放会刷新 `build/points.txt`。

```sh
python tests/replay.py
g++ -std=c++17 tests/test.cpp -o build/esp32-test
./build/esp32-test
```

[v1 帧](frame.hpp)为 84 字节，分体 USB 数据流另有诊断头。[V9 电脑端队列](../../history/v9/V9-bursts.md)使用另一种格式。

## 构建与检查

在 Windows 的 `current/` 下运行 `./esp32/camera_bench/build.ps1 -SplitOnly`。需准备 ESP-IDF 6.1、Clang 21、本地相机组件和生成的权重头文件。产物位于 `build/camera_bench_current/`，脚本不会烧录设备。

- [分体预览](Live-XIAO-14.cmd)需要匹配的 180° 非镜像固件。先检查 USB 串口和 Python 路径，详见[现场记录](../../history/v9/field-notes.md)。
- [相机探针](camera_probe/)使用另一套固件，依赖 esp32-camera 和 ESP JPEG。用 [Read-XIAO-Probe.cmd](Read-XIAO-Probe.cmd) 读取诊断信息。
- [计时工程](edge_bench/)使用合成输入和本地权重。

## 与 Full 对照

固定标签视角、点位映射和独立测试场次。比较完整轨迹、14＋1 点、两组三帧及备用帧，每次判断仅使用当时已观测到的输入。分别验证[学生模型训练](../pc/edge_train.py)、[权重打包](../pc/edge_pack.py)、量化和等待策略。在目标设备上核对混淆矩阵、取消、误触、P50/P90 时延、峰值 RAM、Flash 和每帧耗时。

[端侧试训](ESP32手势试训.md) · [硬件预算](hardware-audit.md) · [ToF 融合](tof-fusion.md) · [早期相机实验](../../history/legacy/V4手势与感光测试.md)
