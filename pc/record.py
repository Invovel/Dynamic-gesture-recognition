"""Local silent recording. The operator chooses each take and starts it explicitly."""
import argparse
import json
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
from pc.guide import DURATION, KEYS, MODES, PREP, STREAM, preview

ROOT = Path(__file__).resolve().parents[1]
# Reinitializing the OpenCV worker pool across takes can invalidate Windows handles.
cv.setNumThreads(1)


def next_path(raw, session, mode):
    side = STREAM[0] if mode == "stream" else MODES[mode][0]
    for n in range(1, 10000):
        path = raw / f"P01_S{session:02d}_{side}_{mode}_{n:04d}.mp4"
        if not path.exists() and not path.with_suffix(".timing.json").exists():
            return path
    raise ValueError("Start another session")


def save(video, dest, stamps, duration):
    fps = len(stamps) / duration
    output = video.with_name("final.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-r", str(fps), "-i", str(video),
                    "-fps_mode", "passthrough", "-c:v", "libx264",
                    "-crf", "15", "-preset", "veryfast", str(output)], check=True)
    with dest.with_suffix(".timing.json").open("x") as f:
        json.dump([round((t-stamps[0])*1000, 3) for t in stamps], f)
    output.rename(dest)
    print(f"{dest.name}: {fps:.2f} fps, {len(stamps)} frames", flush=True)


def record(raw, session=2, device=0, repeat=False, *, plan=None):
    raw.mkdir(parents=True, exist_ok=True)
    if plan is not None and plan.finished:
        return []
    limit = getattr(plan, "duration", DURATION)
    cap = cv.VideoCapture(device)
    saved = []
    driver_mirrored = False
    try:
        if not cap.isOpened():
            raise RuntimeError("Cannot open webcam. Check camera access, other apps and --device.")
        for prop, value in [(cv.CAP_PROP_FRAME_WIDTH, 1280), (cv.CAP_PROP_FRAME_HEIGHT, 720),
                            (cv.CAP_PROP_FPS, 30)]:
            cap.set(prop, value)
        while True:
            mode = plan.mode if plan is not None else ("stream" if session == 4 else "free")
            start = None
            stamps = []
            writer = None
            with TemporaryDirectory(dir=raw) as tmp:
                video = Path(tmp) / "take.mp4"
                try:
                    while True:
                        ok, frame = cap.read()
                        now = time.monotonic()
                        if not ok:
                            raise RuntimeError("Camera read failed")
                        if driver_mirrored:
                            frame = cv.flip(frame, 1)
                        elapsed = None if start is None else now - start
                        if elapsed is not None and elapsed >= 0:
                            if writer is None:
                                h, w = frame.shape[:2]
                                writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*"mp4v"),
                                                        30, (w, h))
                                if not writer.isOpened():
                                    raise RuntimeError("MP4 writer unavailable")
                            if stamps and now - stamps[0] >= limit:
                                duration = limit
                                break
                            writer.write(frame)
                            stamps.append(now)
                            elapsed = now - stamps[0]
                        if plan is None:
                            view = preview(frame, mode, elapsed, saved[-1].stem if saved else None)
                        else:
                            view = plan.preview(frame, elapsed)
                        cv.imshow("Gestures", view)
                        if plan is not None:
                            plan.ready()
                        key = cv.waitKey(1) & 255
                        if key == 27 or cv.getWindowProperty("Gestures", cv.WND_PROP_VISIBLE) < 1:
                            return saved
                        if start is None:
                            if plan is not None and plan.select(key):
                                mode = plan.mode
                            elif plan is None and mode != "stream" and key in KEYS:
                                mode = KEYS[key]
                            elif key in (ord("m"), ord("M")):
                                driver_mirrored = not driver_mirrored
                            elif key == 32:
                                start = now + PREP
                        elif key in (10, 13) and len(stamps) >= 2:
                            duration = (stamps[-1] - stamps[0]) * len(stamps) / (len(stamps)-1)
                            break
                finally:
                    if writer is not None:
                        writer.release()
                dest = next_path(raw, session, mode) if plan is None else plan.destination(raw)
                save(video, dest, stamps, duration)
                saved.append(dest)
                if plan is not None:
                    plan.advance(dest)
                    if plan.finished:
                        return saved
            if not repeat:
                return saved
    finally:
        cap.release()
        cv.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", nargs="?", default="all", choices=["01", "all"],
                        help="01 saves one take, all waits for a new choice after each take")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--session", type=int, choices=range(1, 100), metavar="1..99", default=2)
    args = parser.parse_args()
    record(ROOT/"Database/recordings/raw", args.session, args.device, args.clip == "all")


if __name__ == "__main__":
    main()
