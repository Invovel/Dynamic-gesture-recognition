# Dynamic Gesture Recognition

**English** · [简体中文](README.zh-CN.md)

[Quick start](#quick-start) · [Camera preview](#camera-preview) · [Results](#results) · [Hardware](#hardware) · [Project guide](#project-guide)

Recognize left-hand swipes and clockwise or counterclockwise circles from a sequence of hand landmarks. **V9 Early** uses the motion observed so far to decide when to request a second sample. A receiver checks the candidate before it appears in the preview.

All active code lives in [current/](current/) on `main`. You can run the offline tests without a camera, a board or personal recordings.

| What you want to do | Where to start | What you need |
|---|---|---|
| Run offline tests | [Quick start](#quick-start) | Python and the listed dependencies |
| Preview gestures on a PC | [V9 Early](current/full/v9/README.md) · [Live.cmd](current/Live.cmd) | Webcam, hand model, V9 weights and personal calibration |
| Inspect existing sessions | [Analyze-Local.cmd](current/full/Analyze-Local.cmd) | Completed V9 recordings. The script writes reports and leaves training to a separate command |
| Train or replay Full | [Full guide](current/full/README.md) · [Example labels](current/full/manifest.example.csv) | Public SHREC skeletons or manually labelled personal sessions |
| Explore the ESP32 edition | [ESP32 guide](current/esp32/README.md) | ESP-IDF and the local components required by each project |

## Quick start

From the repository root, run these commands in **Windows PowerShell with Python 3.14**. They create an isolated environment and run the [test suite](current/tests/).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r current/pc/requirements.txt -r current/full/requirements.txt
Push-Location current
..\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests
Pop-Location
```

In the 2026-12-30 check, a source-only copy with dependencies installed passed **123 tests** and skipped **57** that require local assets. All **180** passed in the configured workspace. [Check.cmd](current/Check.cmd) also verifies three local model files, so use it only after setting up those assets.

## Camera preview

1. Follow the [Windows setup guide](current/README.md) to connect local resources and prepare the preview environment.
2. Run `.\current\Live.cmd` from the repository root. Hold your **left palm open** for three consecutive frames, with at least 10 of 14 landmarks in view.
3. Draw a circle as you see it in the preview. Clockwise goes from the top to the right, then down and left. Press **Esc** to exit.

The preview saves landmark data locally by default and sends no keyboard or mouse commands. [Compare the baseline and early schedules](current/full/v9/README.md) using the same rotation model.

## Results

| Experiment | Observation | Scope |
|---|---|---|
| [V9 Early replay](history/v9/V9-training.md) | Median time from first measurable motion to review fell from **846 to 571 ms** | 18 matched outputs from one recorded session in worker mode. Live latency and accuracy still need independent trials |
| [Full on SHREC 2017](current/full/results.md) | Adaptive decisions were correct on **743/840** clips with 22 joints and **712/840** with 14 landmarks plus a palm center | Pre-segmented skeletons evaluated on a PC. The same test split was reused during development |

The public classifier and the personal preview use different labels. [Full preview](current/full/Live-Full.cmd) requires a trusted personal model trained on independently labelled sessions. The repository does not include that model.

## Hardware

The [ESP32 camera prototype](current/esp32/camera_bench/) sends 14 landmarks and a derived palm center over USB to a PC. XIAO ESP32-S3 Sense is a suggested camera board. StackChan is an optional [receiver example](current/esp32/stackchan/). The PC preview works without it. The split firmware compiled locally. Tracking reliability, two-board latency and power consumption still need hardware validation.

## Project guide

- **Run and develop** · [Launchers and local setup](current/README.md) · [PC code](current/pc/) · [Tools](current/tools/)
- **Data and models** · [Recording guide](current/docs/webcam.md) · [Recording checklist](current/docs/shot-list.csv) · [Dataset formats](current/docs/datasets.md) · [Sampling study](current/docs/sampling-study.md) · [Model sources](Models/README.md) · [Checksums](Models/manifest.json)
- **Track changes** · [Handoff](docs/HANDOFF.md) · [Version history](history/README.md) · [Old and new paths](history/migration.csv)

Recordings, personal labels, databases, weights and builds stay local. Most detailed experiment reports are in Chinese.
