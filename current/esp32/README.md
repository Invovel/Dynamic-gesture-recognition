# ESP32 · Embedded gesture recognition

**English** · [简体中文](README.zh-CN.md) · [Project home](../../README.md) · [Windows guide](../README.md) · [Full](../full/README.md)

The [camera prototype](camera_bench/) sends 14 landmarks and a derived palm center over USB to a PC. **StackChan is optional.** The split build has compiled locally. A complete two-board recognizer and compressed Full weights remain under development.

## Suggested hardware

| Role | Example | What to check when changing devices |
|---|---|---|
| Camera and landmark extraction | XIAO ESP32-S3 Sense with OV3660 | Camera driver, GPIO mapping, PSRAM, Flash and USB interface |
| Review and display | PC for the current USB preview, StackChan as an optional embedded reference | Packet decoding, memory budget, timing and output permissions |

The [capture](xiao/) and [receiver](stackchan/) directories retain their original names. Other boards require adaptation and validation. Review the [target settings](camera_bench/sdkconfig.defaults), [camera pins](camera_bench/main/split.cpp) and [build script](camera_bench/build.ps1) first. The current build targets ESP32-S3 with 8 MB Flash and octal PSRAM.

## Test the protocol on a PC

Run from `current/` with Python and a C++17 compiler. Without local labels, only synthetic cases run. The replay refreshes `build/points.txt`.

```sh
python tests/replay.py
g++ -std=c++17 tests/test.cpp -o build/esp32-test
./build/esp32-test
```

The [v1 packet](frame.hpp) contains 84 bytes. The split USB stream adds diagnostic framing. The [V9 PC queue](../../history/v9/V9-bursts.md) uses a separate format.

## Build and inspect

From `current/` on Windows, run `./esp32/camera_bench/build.ps1 -SplitOnly` with ESP-IDF 6.1, Clang 21, local camera components and generated weight headers. Output goes to `build/camera_bench_current/`. The script does not flash hardware.

- [Split preview](Live-XIAO-14.cmd) requires matching 180° non-mirrored firmware. Check the USB port and Python paths first. See [field notes](../../history/v9/field-notes.md).
- [Camera probe](camera_probe/) uses separate firmware, esp32-camera and ESP JPEG. [Read-XIAO-Probe.cmd](Read-XIAO-Probe.cmd) reads its diagnostics.
- [Timing benchmark](edge_bench/) uses synthetic inputs and local weights.

## Compare with Full

Freeze the label convention, landmark mapping and held-out sessions. Compare complete trajectories, 14+1 points, two triplets and a reserve frame using only observations available at each decision. Test [student training](../pc/edge_train.py), [packing](../pc/edge_pack.py), quantization and waiting policies separately. Measure confusion, cancellation, false triggers, P50/P90 latency, peak RAM, Flash and time per frame on the target hardware.

[Training notes](ESP32手势试训.md) · [Hardware budget](hardware-audit.md) · [ToF fusion](tof-fusion.md) · [Earlier camera tests](../../history/legacy/V4手势与感光测试.md)
