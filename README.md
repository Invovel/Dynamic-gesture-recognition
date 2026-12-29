# Dynamic gesture recognition

**English** · [简体中文](README.zh-CN.md) · [Recording checklist](docs/shot-list.csv) · [Sampling study](docs/sampling-study.md)

![14 landmarks and palm center](docs/gesture.svg)

## V9 early review

Use [Live-V9-Early.cmd](Live-V9-Early.cmd) for the single-stream preview, [Live-V9-Turn.cmd](Live-V9-Turn.cmd) for the same rotation model with baseline scheduling, or [Compare-V9-Turn.cmd](Compare-V9-Turn.cmd) for four-way comparisons. Clockwise follows the operator's preview from top to right, bottom and left. Press 5 or 6 to label a trial, Space to score it and Esc to exit. The launchers record local points and send no keyboard or mouse input.

The prefix classifier estimates intent from the observed trajectory. A tentative match can bring forward the second triplet. The receiver still verifies it, and unresolved cases retain the normal sampling path. The original four-way network, the two triplets, the conditional reserve and the final guard remain in place.

In one local replay, 18 matched outputs took a median 846 ms to 571 ms from first measurable motion, or 897 ms to 661 ms from the earlier onset signal. This is a point replay with recorded detector costs. Live timing and accuracy still need independent trials.

See the [training and evaluation report in Chinese](docs/V9-training.md) for the procedure, timing definitions, regressions and required local assets. Private calibration data, recordings and weights are excluded from this repository.

## Dataset and earlier prototypes

**v1 · 14+1 · 1.0–1.5 seconds per gesture**
The local selection contains **592 SHREC sequences** across 14 classes, with 441 training and 151 test clips. Durations are estimated from the source rate. For recordings, use motion onset and end timestamps regardless of frame rate. [Selection rules and sources](docs/datasets.md) · [Counts by class](docs/v1-counts.csv)

The PC prototype replays public skeleton sequences, compares sampling strategies, generates candidate hand landmarks and checks video files. There is no complete flashable firmware yet. Camera and depth synchronization, on-device inference speed and robot latency still need hardware tests.

## Personal recording

Run Record-All.cmd for free left-hand gestures with the right hand on the mouse. Press 2 for a two-hand spread or 3 for simultaneous fists. Each take waits for confirmation. Offline segmentation leaves commands unassigned. See [recording instructions](docs/webcam.md).

## Legacy camera comparison (optional)

Use a phone or a fixed camera. **Record one file per gesture and perform three repetitions per positive clip.** Start with six clips covering left, right, clockwise circle, pinch, cancelled swipe and empty background. Check framing before finishing the [18-clip checklist](docs/shot-list.csv). A full session takes 3–4.5 minutes of footage across 12 gestures and six negative scenarios.

|Setting|Suggested first pass|
|---|---|
|Video|Landscape 1920×1080 at native 60 fps. 30 fps is acceptable. Aim for at least 1280×720. Keep normal-speed MP4 or MOV originals, preferably H.264.|
|Camera|Mount the rear camera at 1× near the intended sensor viewpoint. Start with the palm facing the lens at 35 cm. Stay within 30–40 cm depth and about 25 cm total horizontal travel.|
|Timing|10–15 seconds per file. Hold still for a second at each end. Aim for 1.5, 1.25 and 1.0 seconds of motion respectively with about a second between them. Label return motions separately. Record the empty and stationary controls continuously.|
|Quality|Use even lighting and keep fingertips and wrist sharp. Keep the whole hand in view except for exit tests. Disable mirroring, slow motion, interpolation, beauty filters, dynamic cropping and skeleton overlays. Audio is unnecessary.|
|Direction|Use the saved, unmirrored image for left, right and rotation. Record handedness from the performer's perspective.|

1. Use the checklist names, such as P01_S01_R_02_right.mp4. P01 is a pseudonymous participant, S01 a session, R/L the right or left hand, and N no visible hand. Keep the original file extension.
2. Put originals in Database/recordings/raw/. Start a new session when changing participant, hand or camera setup. Preserve all frames, pauses, failed starts and reversals so each sampling method sees the same motion.
3. For duration filtering use the [segment template](docs/segments-template.csv) to mark each repetition, reset and cancellation in milliseconds from the start of the file. Keep every derivative of a recording in the same split. Use this first session for debugging and hold out separate people or sessions for evaluation.
4. Install FFmpeg with ffprobe on PATH and run the command below. Review build/video-check.csv for dimensions, average frame rate, timestamp gaps, duration and duplicates. Check sharpness, direction and occlusion visually.

~~~powershell
python tools/check_videos.py
~~~

Phone footage can test landmark selection and early classification. Fusion tests require simultaneous raw ToF zones, validity flags, timestamps, camera frame IDs and a calibration version. Independent recordings cannot be synchronized by matching frame numbers.

## Architecture

|Component|Planned role|
|---|---|
|VL53L7CX|Track movement at [4×4 and 60 Hz](https://www.st.com/resource/en/user_manual/um3038-a-guide-to-using-the-vl53l7cx-timeofflight-multizone-ranging-sensor-with-90-fov-stmicroelectronics.pdf). Compare spatial detail at 8×8 and 15 Hz.|
|XIAO ESP32-S3 Sense|Timestamp depth and camera observations on one clock, estimate hand pose and transmit selected observations. Track camera FPS separately from the target of about 30 fresh skeletons per second.|
|PC → StackChan Core|Calibrate, fuse and classify on the PC first. Move analysis to the robot after validation. Gate actions by authenticated device identity and an action allowlist. Test SD storage and display bus sharing during robot integration.|

Targets are under 100 ms from frame capture to a usable result and approximately 120 ms or less from the last necessary motion evidence to a command in an active session. Measure motion onset to command separately. A prediction can trigger a preview. Execution requires fresh evidence and authorization.

The [v1 packet](frame.hpp) holds 14 observed or estimated points and a derived palm center in 84 bytes. The center averages points 00, 04, 07, 10 and 12. It is unavailable if any are missing. [Alternative layouts including 11+1](docs/sampling-study.md) remain experimental. The [analyzer](stackchan/analyzer.hpp) demonstrates horizontal movement and policy checks only. It does not drive actuators.

## Data and results

Each source has an independent index range. None of these sources are synchronized with one another. Raw files, downloaded repositories and generated datasets stay local. Check the original terms before reusing or redistributing any dataset or model.

|Source|Verified volume|Use|
|---|---:|---|
|[SHREC 2017 / DD-Net](https://github.com/fandulu/DD-Net/tree/f26a9994b0bafc41096fa269eab89c2757d71499/data/SHREC)|1,960 train and 840 test sequences|14 dynamic classes and 22 3D joints per frame|
|[CERTH dynamic ToF](https://doi.org/10.5281/zenodo.17386447)|40 sequences, 3,109 frames|Come here, spin and stop from one participant|
|[ST VL53L8CX](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/hand_posture/datasets)|11,448 frames|Eight classes including background|
|[hands-up](https://github.com/rm-ccu/hands-up)|365 frames|8×8 depth reference|
|[Kinivi](https://github.com/kinivi/hand-gesture-recognition-mediapipe)|5,296 trajectory windows and 4,787 poses|Fingertip motion and static classification|
|Local Mainview|11 photos|Review preliminary labels only|

Historical comparison using a different point layout. On 151 SHREC test clips lasting 30–45 frames, sparse sampling across the full motion with the new14 layout reduced observations from 5,568 to 1,327 and classified 117 clips correctly. All frames yielded 118 correct. Five observations from only the first 20 frames yielded 85. **Keep the full motion interval when recording.** This segmented skeleton experiment does not measure hardware speed or real-world false triggers. See the [method and limitations](docs/sampling-study.md).

## Reproduce on a PC

Run these PowerShell commands from the repository root. Tested on Windows with Python 3.14. The public data workflow needs Git and NumPy. Initial downloads need internet access.

~~~powershell
python -m venv build/teacher
build/teacher/Scripts/python.exe -m pip install numpy==2.5.5
build/teacher/Scripts/python.exe tools/collect_data.py --fetch
build/teacher/Scripts/python.exe tools/select_v1.py
build/teacher/Scripts/python.exe tools/sampling_study.py
~~~

The [dataset guide](docs/datasets.md) describes Database/processed/index.csv and the seven NPZ files. Omit --fetch to rebuild from local sources. Sampling results go to build/sampling/.

The optional steps below fetch additional reference repositories and a MediaPipe model. The last command needs local images and labels under Database/Mainview/ and writes candidates to build/candidates/.

~~~powershell
python tools/references.py
build/teacher/Scripts/python.exe -m pip install -r pc/requirements.txt
build/teacher/Scripts/python.exe -m unittest discover -s tests
build/teacher/Scripts/python.exe tools/hardware_budget.py
build/teacher/Scripts/python.exe pc/teacher.py
~~~

Test the C++17 interfaces from a Visual Studio Developer Command Prompt. Without local labels only synthetic cases run.

~~~powershell
python tests/replay.py
cl /nologo /EHsc /std:c++17 /Febuild\test.exe /Fobuild\test.obj tests\test.cpp
build/test.exe
~~~

## Design notes in Chinese

[Roadmap and original vision baseline](docs/plan.md) · [Sensor calibration](docs/tof-fusion.md) · [Early decisions](docs/early-gesture.md) · [Hardware budget](docs/hardware-audit.md) · [Pinned references](docs/upstream.lock.json)
