"""Candidate movement intervals. No action classification or keyboard control."""
import csv
import json
import re
from pathlib import Path

import cv2 as cv
import numpy as np

from pc.teacher import project

PATTERN = re.compile(r"P\d+_S\d+_(L_free|B_spread|B_fists)_\d+\.mp4")
VERSION = "movement-v2-mirrored"


def mode_for(name):
    if re.fullmatch(r"P\d+_S04_L_stream_\d+\.mp4",name):
        return "stream"
    match = PATTERN.fullmatch(name)
    return match[1].split("_")[1] if match else None


def decode(result):
    """Handedness uses the mirrored view. Store points back in source coordinates."""
    detections = []
    for pts, labels in zip(result.hand_landmarks, result.handedness):
        category = labels[0]
        # This pinned task reports image handedness reversed on mirrored S01/S02
        # input. Keep the same subject-side convention as the three-model study.
        side = {"Left": "R", "Right": "L"}.get(category.category_name, "?")
        xyz = [(1-p.x, p.y, p.z) for p in pts]
        xy = [(1-p[0], p[1]) if p is not None else None for p in project(pts)]
        detections.append((side, category.score, xyz, xy))
    return detections


def selected(detections, width, height):
    # Never resolve conflicting labels by order or by the hand's screen position.
    out = {}
    for side in ("L", "R"):
        hits = [d for d in detections if d[0] == side]
        if len(hits) == 1 and hits[0][1] >= .75:
            out[side] = np.asarray(hits[0][2])[:, :2] * (width, height)
    return out


def moved(a, b):
    # Compare the most mobile points so a pinch can register with a stationary wrist.
    palm = max(16, np.linalg.norm(a[0]-a[9]), np.linalg.norm(a[5]-a[17]))
    distances = np.linalg.norm(b-a, axis=1)
    return np.mean(np.sort(distances)[-3:]) > max(3, .085*palm)


def intervals(samples, mode):
    """Yield half-open frame ranges using actual read times when available."""
    required = ("L",) if mode == "free" else ("L", "R")
    active = []
    anchor = 0
    for i, (t, hands) in enumerate(samples):
        while anchor < i and t-samples[anchor][0] > 155:
            anchor += 1
        old_t, old = samples[anchor]
        if t-old_t < 65:
            continue
        if all(k in hands and k in old and moved(old[k], hands[k]) for k in required):
            active.append((anchor, i))
    runs = []
    for a, b in active:
        if not runs or samples[b][0]-samples[runs[-1][1]][0] > 400:
            runs.append([a, b, 1])
        else:
            runs[-1][1] = b
            runs[-1][2] += 1
    for a, b, count in runs:
        if count < 2:
            continue
        if a > 0 and samples[a][0]-samples[a-1][0] <= 100:
            a -= 1
        yield a, min(len(samples), b+2)


def detect(model, mp, path, width, height):
    frame = cv.imread(str(path))
    if frame is None or frame.shape[:2] != (height, width):
        raise ValueError(path)
    scale = min(1, 800/max(width, height))
    small = cv.resize(frame, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    rgb = cv.cvtColor(cv.flip(small, 1), cv.COLOR_BGR2RGB)
    return decode(model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)))


def analyze(db, base, row, model, mp, sha):
    clip, name, width, height = row
    mode = mode_for(name)
    if mode is None:
        raise ValueError(name)
    frames = db.execute("SELECT idx,video_ms,capture_ms,png FROM frames WHERE clip=? ORDER BY idx",
                        (clip,)).fetchall()
    samples = []
    with db:
        for idx, video_ms, capture_ms, png in frames:
            hits = detect(model, mp, base/png, width, height)
            for slot, (side, score, xyz, xy) in enumerate(hits):
                db.execute("INSERT INTO hand_predictions VALUES(?,?,?,?,?,?,?)",
                           (clip, idx, slot, side, score, json.dumps(xyz), json.dumps(xy)))
            t = video_ms if capture_ms is None else capture_ms
            samples.append((t, selected(hits, width, height)))
        if mode == "stream":
            from pc.stream import events
            db.execute("""CREATE TABLE IF NOT EXISTS stream_events(
                clip INTEGER REFERENCES clips, ordinal INTEGER, motion TEXT, thumb TEXT,
                PRIMARY KEY(clip,ordinal))""")
            candidates=list(events(samples))
            db.executemany("INSERT INTO stream_events VALUES(?,?,?,?)",
                           [(clip,n,e.motion,e.thumb) for n,e in enumerate(candidates,1)])
            ranges=((e.first,e.stop) for e in candidates)
        else:
            ranges=intervals(samples,mode)
        for n, (a, b) in enumerate(ranges, 1):
            stop = frames[b][1] if b < len(frames) else frames[-1][1]*b/(b-1)
            db.execute("INSERT INTO motion_ranges VALUES(?,?,?,?,?,?)",
                       (clip, n, a, b, round(frames[a][1]), round(stop)))
        version="stream-v1" if mode=="stream" else VERSION
        db.execute("INSERT INTO motion_runs VALUES(?,?,?,?)", (clip, mode, version, sha))


def export(db, base):
    # Regenerate the index, never overwrite the user's edits in the mapping file.
    folder = base / "personal"
    folder.mkdir(exist_ok=True)
    fields = ["segment_id", "filename", "mode", "start_ms", "end_ms", "first_frame", "stop_frame"]
    rows = []
    for name, mode, n, start, end, a, b in db.execute("""
            SELECT filename, mode, ordinal, start_ms, end_ms, first_frame, stop_frame
            FROM motion_ranges JOIN clips ON clips.id=motion_ranges.clip
            JOIN motion_runs ON clips.id=motion_runs.clip ORDER BY filename,ordinal"""):
        rows.append([f"{Path(name).stem}-{n:03d}", name, mode, start, end, a, b])
    with (folder/"candidates.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)
    labels = folder/"definitions.csv"
    existing = set()
    if labels.exists():
        with labels.open(encoding="utf-8-sig", newline="") as f:
            existing = {r["segment_id"] for r in csv.DictReader(f)}
    with labels.open("a", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(["segment_id","gesture","command","notes"])
        w.writerows([r[0],"","",""] for r in rows if r[0] not in existing)
    print(len(rows), "candidate intervals:", folder, flush=True)
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='stream_events'").fetchone():
        from pc.stream import export_timeline
        export_timeline(db,folder)


def process(db, base, model_path, sha):
    pending = [row for row in db.execute("""
        SELECT id, filename, width, height FROM clips
        WHERE id NOT IN (SELECT clip FROM motion_runs) ORDER BY filename""") if mode_for(row[1])]
    if pending:
        import mediapipe as mp
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            num_hands=2, running_mode=vision.RunningMode.IMAGE)
        with vision.HandLandmarker.create_from_options(options) as model:
            for row in pending:
                print("Segmenting", row[1], flush=True)
                analyze(db, base, row, model, mp, sha)
                count = db.execute("SELECT count(*) FROM motion_ranges WHERE clip=?", (row[0],)).fetchone()[0]
                print(count, "candidate intervals" if count else "intervals - review original", flush=True)
    export(db, base)
