"""Read video metadata and PTS with ffprobe. Never modify source recordings."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "Database/recordings/raw"


def inspect(path):
    tags = []
    info = subprocess.run([
        "ffprobe","-v","error","-select_streams","v:0","-show_entries",
        "stream=width,height,codec_name:stream_side_data=rotation:frame=best_effort_timestamp_time",
        "-of","json",str(path.resolve())],capture_output=True,check=True,timeout=120)
    meta=json.loads(info.stdout)
    stream=meta["streams"][0]
    w,h=stream["width"],stream["height"]
    if any(abs(x.get("rotation",0))%180==90 for x in stream.get("side_data_list",[])):
        w,h=h,w
    times=[float(row["best_effort_timestamp_time"]) for row in meta["frames"]]
    if len(times)<2 or not all(map(math.isfinite,times)):
        raise ValueError("insufficient timestamps")
    gaps=[b-a for a,b in zip(times,times[1:])]
    period=statistics.median(gaps)
    if period<=0 or times[-1]<=times[0]:
        raise ValueError("invalid timestamps")
    duration=times[-1]-times[0]+period
    fps=(len(times)-1)/(times[-1]-times[0])
    if w<1280 or h<720 or w<=h:
        tags.append("resolution_or_orientation")
    if min(abs(fps-30),abs(fps-60))>1:
        tags.append("fps")
    if min(gaps)<=0 or max(gaps)>1.5*period or min(gaps)<0.5*period:
        tags.append("check_pts")
    if not 9.9<=duration<=20.1:
        tags.append("duration")
    if info.stderr:
        tags.append("decode_warning")
    return [w,h,stream["codec_name"],len(times),round(duration,3),round(fps,2),
            round(max(gaps)*1000,2),"|".join(tags) or "ok"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",type=Path,default=DEFAULT)
    args=parser.parse_args()
    if not args.folder.is_dir():
        parser.error(f"Missing directory: {args.folder}")
    out=ROOT/"build/video-check.csv"
    out.parent.mkdir(exist_ok=True)
    seen=set()
    files=sorted(p for p in args.folder.rglob("*") if p.is_file() and p.suffix.lower() in
                 {".mov",".mp4",".m4v",".mkv",".avi"})
    with out.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow("file,width,height,codec,frames,seconds,fps,max_gap_ms,status,sha256".split(","))
        for p in files:
            with p.open("rb") as video:
                digest=hashlib.file_digest(video,"sha256").hexdigest()
            try:
                values=inspect(p)
            except (subprocess.SubprocessError,ValueError,KeyError,IndexError) as exc:
                values=[""]*7+[f"unreadable_{type(exc).__name__}"]
            if digest in seen:
                values[-1]="duplicate|"+values[-1]
            seen.add(digest)
            writer.writerow([p.relative_to(args.folder),*values,digest])
            print(p.name,values[-1])
    print(f"{len(files)} videos. Report at {out}")


if __name__=="__main__":
    main()
