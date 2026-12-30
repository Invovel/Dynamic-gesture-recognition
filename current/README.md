# Dynamic gesture recognition

**English** · [简体中文](README.zh-CN.md)

Maintain all code in this directory. [Live.cmd](Live.cmd) runs the V9 Early preview. [Check.cmd](Check.cmd) checks local models and runs offline tests. The personal Full model still needs independent labelled sessions. See the [handoff](../docs/HANDOFF.md).

| Edition | Start here | Status |
|---|---|---|
| [Full](full/) | [Train on SHREC or your own recordings](full/README.md) | [Compare results](full/results.md) or [analyze local recordings](full/Analyze-Local.cmd). PC first, Raspberry Pi under consideration. |
| [ESP32](esp32/) | [XIAO and StackChan](esp32/README.md) | Existing C++ reference, camera probe and timing benchmark. Full model compression is pending. |

**Looking for the existing camera demo?** Open [V9 Early](full/v9/) for setup and Windows launchers. Private weights and calibration data are required. The demo sends no keyboard or mouse events.

[Version archive](../history/) · [Record gestures](docs/webcam.md) · [Dataset formats](docs/datasets.md) · [Model sources](../Models/README.md)
