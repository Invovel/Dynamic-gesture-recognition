# Running Gestures on Windows

**English** · [简体中文](README.zh-CN.md) · [Project home](../README.md) · [Launchers](#choose-a-launcher) · [Handoff](../docs/HANDOFF.md)

This directory contains the maintained code. For a fresh checkout, start with the [offline tests](../README.md#quick-start). The steps below are for a Windows workspace with local resources.

## Connect local resources

Keep one copy of each resource directory at the repository root. Only the [model documentation](../Models/README.md) and [checksum manifest](../Models/manifest.json) ship in `Models/`.

| Directory | Contents |
|---|---|
| `Database/` | V9 recordings, calibration, sampling history and the early classifier |
| `Models/` | MediaPipe hand model, V9 direction and rotation weights, other local checkpoints |
| `References/` | Pinned datasets and external hardware components |
| `build/` | Preview environment, Full models, reports and firmware builds |

From the **repository root** in PowerShell 7, run the [link script](tools/link-local.ps1). It creates Windows junctions under `current/` and checks existing paths. Writes through a junction change the original files. Empty directories alone cannot enable the preview.

```powershell
New-Item -ItemType Directory -Force -Path Database,References,build | Out-Null
.\current\tools\link-local.ps1
```

## Prepare the preview environment

The V9 launchers expect `build\teacher\Scripts\python.exe`. If the environment is already configured, skip the first two commands. The final command selects its Python for this PowerShell session, including [Check.cmd](Check.cmd) and the Full launcher.

```powershell
python -m venv build\teacher
.\build\teacher\Scripts\python.exe -m pip install -r current/pc/requirements.txt -r current/full/requirements.txt
$env:Path = "$PWD\build\teacher\Scripts;$env:Path"
```

## Choose a launcher

Run these scripts from `current/`. Open the linked files on GitHub to review their commands, then launch them from your local checkout.

| Launcher | Purpose |
|---|---|
| [Live.cmd](Live.cmd) | Start V9 Early with local point recording. Requires [V9 weights and calibration](../history/v9/V9-training.md) |
| [Live-V9-Turn.cmd](full/v9/Live-V9-Turn.cmd) · [Compare-V9-Turn.cmd](full/v9/Compare-V9-Turn.cmd) | Run the baseline or compare four combinations of sampling and rotation detection. See the [V9 controls](full/v9/README.md) |
| [Analyze-Local.cmd](full/Analyze-Local.cmd) | Read completed V9 sessions and refresh `build/full/local/inventory.json` and `candidates.csv`. No training |
| [Live-Full.cmd](full/Live-Full.cmd) | Load `build/full/personal/model.joblib` or pass `--model` with a trusted personal model. See [training](full/README.md) and [results](full/results.md) |
| [Live-XIAO-14.cmd](esp32/Live-XIAO-14.cmd) | Use the matching 180° non-mirrored split firmware over USB. Check the port and [ESP32 setup](esp32/README.md) first |

[Record gestures](docs/webcam.md) · [Dataset formats](docs/datasets.md) · [PC code](pc/) · [Tests](tests/) · [Tools](tools/) · [Version archive](../history/README.md)
