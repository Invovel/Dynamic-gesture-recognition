# Full · Training and replay

**English** · [简体中文](README.zh-CN.md) · [Project home](../../README.md) · [Windows guide](../README.md) · [ESP32](../esp32/README.md) · [V9 preview](v9/) · [Results](results.md)

A PC is recommended for training and replay. Offline experiments need no camera, ESP32 or robot. Other deployment targets such as Raspberry Pi still need benchmarking.

| Dataset | Input | Purpose |
|---|---|---|
| SHREC 2017 | 22 3D joints, 14 classes | Compare full and reduced features |
| Personal sessions | Left hand, seven gestures and an interference class | Schedule early V9 review |

Keep the models separate. SHREC rotation labels do not map directly to circles in the operator’s preview.

## Train on public skeletons

Run from `current/` in a separate Python environment with the [Full dependencies](requirements.txt). Skip the Git commands if the pinned DD-Net checkout is already present. The [loader](../tools/sampling_study.py) verifies both SHREC input files by SHA-256.

```sh
python -m pip install -r full/requirements.txt
git clone https://github.com/fandulu/DD-Net.git References/DD-Net
git -C References/DD-Net checkout --detach f26a9994b0bafc41096fa269eab89c2757d71499
python -m full.train --shrec
python -m full.train --shrec-compact
```

The two runs write `model.joblib` and `report.json` to `build/full/shrec/` and `build/full/shrec-compact/`. Use `--out build/run2` to keep earlier outputs or `--baseline` to reproduce the first round. Both feature sets use the full PC classifier. The compact experiment measures how reducing the input affects the PC classifier. ESP32 performance requires hardware tests.

## Inspect local recordings

On Windows, [Analyze-Local.cmd](Analyze-Local.cmd) reads the shared workspace by default. Pass another project root as its first argument if needed. It prefers the local teacher environment and falls back to Python on PATH. Inspection needs NumPy.

```powershell
python -m full.local --root .
```

- The reader prefers completed SQLite sessions in `Database/v9/comparison` over exported NPZ files. It opens the database read-only and skips JPEG decoding.
- `build/full/local/inventory.json` summarizes usable observations, short intervals, missing classes and errors. Prompt scores describe the recorded trials and need independent review.
- `build/full/local/candidates.csv` contains local paths. Keep it private. The tool leaves prompt labels and all splits blank. Copy confirmed rows to `Database/full/labels.csv` before rerunning analysis, which refreshes both reports. Training always requires a separate command.

## Train and replay a personal model

1. Record multiple sessions with [V9](v9/). Training accepts completed SQLite files. For continuous replay, run `python -m pc.v9_session_export SESSION.sqlite`. Keep the original camera coordinates, timestamps and dropped frames.
2. Follow the [CSV example](manifest.example.csv). File paths are relative to the CSV. Frame ranges are zero-based and inclusive. Remove overlaps and keep all derivatives of a recording under one session ID.
3. Label `left right raised lowered thumb cw ccw other` from the operator’s perspective. Include pauses, reversals and aborted circles in `other`. Each interval needs at least six usable left-hand observations. Count shorter missed gestures separately during continuous evaluation.
4. Assign whole sessions to `train`, `calibration` and `test`. Use human labels and exclude test sessions from the V9 reference bank, rotation fitting and sampling history.

```sh
python -m full.train --manifest Database/full/labels.csv
python -m full.replay SESSION_NAME --seed 42 --worker
python -m full.preview --seed 42
```

Replace `SESSION_NAME` with an exported session directory name. The default personal model is `build/full/personal/model.joblib`. Use `--model` to select a trusted local model. Replay and [Live-Full.cmd](Live-Full.cmd) also require [V9 assets](../../history/v9/V9-training.md) and [PC dependencies](../pc/requirements.txt).

Compare `base` (V9 Early) and `fast` (Full) with the same seed. Measure latency on matched outputs and report misses, duplicates and changed labels separately.

## How early review works

- [Features](features.py) extend the 41 V9 inputs with eight timing and motion statistics and eight interpolated samples of palm and fingertip trajectories. The public full model also uses 3D joint geometry.
- [Training](train.py) starts at six valid observations, then samples prefixes about every 100 ms and includes the final frame. The 128-tree classifier weights each gesture equally.
- A [second classifier](motion.py) learns from complete gestures using 192 trees. At inference both models see only the observed prefix. Early review requires a prefix margin of at least 0.45, agreement with the averaged vote and a stable winner. The interference class cannot trigger early review.
- The [policy](model.py) compares expected gains after 100, 200 and 300 ms against `--delay-cost`, default 0.10 per second. It needs five examples for a wait estimate. Missing evidence or positive expected gain keeps sampling active. Calibration tests minimum observation times from 0 to 800 ms in 100 ms steps.
- Personal matching requires three calibration gestures per class to estimate a distance limit. Receiver checks, reserve frames, cancellation and final safeguards remain active.

## Research and next comparisons

| Reference | Application |
|---|---|
| [AdaFrame](https://openaccess.thecvf.com/content_CVPR_2019/papers/Wu_AdaFrame_Adaptive_Frame_Selection_for_Fast_Video_Recognition_CVPR_2019_paper.pdf) | Compare frame selection at equal budgets using observed history only. |
| [Early Classification of Time Series](https://arxiv.org/abs/2005.09945) · [Economy](https://github.com/YoussefAch/Economy) | Balance errors and waiting time. |
| [DD-Net](https://github.com/fandulu/DD-Net) | Compare joint distances and motion features. |
| [Knowledge distillation](https://arxiv.org/abs/1503.02531) | Future comparison of hard labels and teacher scores on identical prefixes. |

## Tests

With both dependency sets installed, run `python -m unittest discover -s tests` from `current/`. To isolate Full, run `python -m unittest discover -s tests -p "test_full*.py"`. Independent continuous sessions, false triggers per minute and live latency remain to be measured.
