"""Archive every decoded frame first, then derive replaceable candidate features."""
import argparse
import hashlib
import json
import sqlite3
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
from pc import segment
from pc.teacher import ROOT, project
from pc.model_paths import model_path


def connect(base):
    base.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(base/"gestures.sqlite")
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS clips(
            id INTEGER PRIMARY KEY, filename TEXT UNIQUE, sha256 TEXT, n INTEGER,
            width INTEGER, height INTEGER);
        CREATE TABLE IF NOT EXISTS frames(
            clip INTEGER REFERENCES clips, idx INTEGER, video_ms REAL, capture_ms REAL,
            png TEXT UNIQUE, PRIMARY KEY(clip,idx));
        CREATE TABLE IF NOT EXISTS candidates(
            clip INTEGER, idx INTEGER, detected INTEGER, xyz21 TEXT, xy15 TEXT,
            palm_x REAL, palm_y REAL, pinch_px REAL, span_px REAL, model_sha256 TEXT,
            PRIMARY KEY(clip,idx), FOREIGN KEY(clip,idx) REFERENCES frames);
        CREATE TABLE IF NOT EXISTS hand_predictions(
            clip INTEGER, idx INTEGER, slot INTEGER, side TEXT, side_score REAL,
            xyz21 TEXT, xy15 TEXT, PRIMARY KEY(clip,idx,slot),
            FOREIGN KEY(clip,idx) REFERENCES frames);
        CREATE TABLE IF NOT EXISTS motion_runs(
            clip INTEGER PRIMARY KEY REFERENCES clips, mode TEXT, version TEXT, model_sha256 TEXT);
        CREATE TABLE IF NOT EXISTS motion_ranges(
            clip INTEGER REFERENCES clips, ordinal INTEGER, first_frame INTEGER,
            stop_frame INTEGER, start_ms INTEGER, end_ms INTEGER, PRIMARY KEY(clip,ordinal));
    """)
    return db


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def archive(db, base, path):
    sha = digest(path)
    row = db.execute("SELECT sha256 FROM clips WHERE filename=?", (path.name,)).fetchone()
    if row:
        if row[0] != sha:
            raise ValueError(f"Source changed: {path}")
        return
    data = subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
        "-show_entries","frame=best_effort_timestamp_time","-of","json",str(path)])
    pts = [float(r["best_effort_timestamp_time"]) for r in json.loads(data)["frames"]]
    timing = path.with_suffix(".timing.json")
    times = json.loads(timing.read_text()) if timing.exists() else [None]*len(pts)
    if not pts or len(times)!=len(pts) or any(a>=b for a,b in zip(pts,pts[1:])):
        raise ValueError(f"Invalid timestamps or frame count: {path}")
    dest = base/"frames"/path.name
    dest.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=base) as tmp, db:
        cap = cv.VideoCapture(str(path), cv.CAP_FFMPEG)
        try:
            for i, t in enumerate(pts):
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f"Decode failed: {path} frame {i}")
                if i == 0:
                    h,w = image.shape[:2]
                    clip = db.execute("INSERT INTO clips VALUES(NULL,?,?,?,?,?)",
                                      (path.name,sha,len(pts),w,h)).lastrowid
                name = f"{i:06d}.png"
                if not cv.imwrite(str(Path(tmp)/name),image,[cv.IMWRITE_PNG_COMPRESSION,1]):
                    raise OSError(name)
                db.execute("INSERT INTO frames VALUES(?,?,?,?,?)",
                           (clip,i,(t-pts[0])*1000,times[i],(dest/name).relative_to(base).as_posix()))
            if cap.read()[0]:
                raise ValueError("Extra decoded frames")
        finally:
            cap.release()
        Path(tmp).rename(dest)
    print(path.name,len(pts),"snapshots",flush=True)


def features(db, base, model_path):
    import mediapipe as mp
    vision = mp.tasks.vision
    sha = digest(model_path)
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)), num_hands=1,
        running_mode=vision.RunningMode.IMAGE)
    with vision.HandLandmarker.create_from_options(options) as model:
        for clip, name, w, h in db.execute("SELECT id,filename,width,height FROM clips").fetchall():
            if segment.mode_for(name):
                continue
            count = 0
            with db:
                for i, png in db.execute("SELECT idx,png FROM frames WHERE clip=? ORDER BY idx",(clip,)):
                    image = cv.imread(str(base/png))
                    if image is None or image.shape[:2] != (h,w):
                        raise ValueError(png)
                    scale = min(1,800/max(w,h))
                    small = cv.resize(image,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
                    hands = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                         data=cv.cvtColor(small,cv.COLOR_BGR2RGB))).hand_landmarks
                    hand = hands[0] if hands else None
                    pts = project(hand)
                    xyz = json.dumps([(p.x,p.y,p.z) for p in hand]) if hand else None
                    count += int(bool(hand))
                    db.execute("INSERT OR REPLACE INTO candidates VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (clip,i,int(bool(hand)),xyz,json.dumps(pts),*(pts[14] or (None,None)),
                         distance(pts,3,6,w,h),distance(pts,4,12,w,h),sha))
            print(name,count,"frames with hand",flush=True)


def distance(pts,a,b,w,h):
    if pts[a] and pts[b]:
        return (((pts[a][0]-pts[b][0])*w)**2 + ((pts[a][1]-pts[b][1])*h)**2)**0.5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["archive","features","all","personal"])
    parser.add_argument("--base",type=Path,default=ROOT/"Database/recordings")
    args = parser.parse_args()
    if args.stage != "archive":
        # Initialize the inference runtime before the video decoder on Windows.
        import mediapipe
    cv.setNumThreads(1)
    db = connect(args.base)
    try:
        if args.stage != "features":
            paths = sorted(p for p in (args.base/"raw").iterdir()
                           if p.suffix.lower() in {".mp4",".mov",".avi",".mkv",".m4v"})
            if args.stage == "personal":
                paths = [p for p in paths if segment.mode_for(p.name)]
                if not paths:
                    print("No personal recordings yet.")
                    return
            if not paths:
                parser.error("No videos in raw/")
            for p in paths:
                archive(db,args.base,p)
        if args.stage != "archive":
            task = model_path("mediapipe")
            if args.stage != "personal":
                features(db,args.base,task)
            segment.process(db,args.base,task,digest(task))
    finally:
        db.close()


if __name__ == "__main__":
    main()
