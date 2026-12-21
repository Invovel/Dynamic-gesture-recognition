"""Select 1–1.5 s motion clips for the project's v1 14+1 skeleton."""
import csv
from collections import Counter
from pathlib import Path

import numpy as np

if __package__:
    from .sampling_study import ROOT, SETS
else:
    from sampling_study import ROOT, SETS

OUT = ROOT / "Database/selected/v1"
LABELS = ("grab", "tap", "expand", "pinch", "rotation_cw", "rotation_ccw",
          "swipe_right", "swipe_left", "swipe_up", "swipe_down",
          "swipe_x", "swipe_plus", "swipe_v", "shake")
PALM = [0, 4, 7, 10, 12]


def duration_group(ms):
    if not np.isfinite(ms) or ms <= 0:
        raise ValueError("Expected a positive duration")
    return "short" if ms < 1000 else "long" if ms > 1500 else "selected"


def project(x):
    pts = x[:, SETS["old14"]]
    return np.concatenate([pts, pts[:, PALM].mean(1, keepdims=True)], axis=1)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.split(","))
        w.writerows(rows)


def local_segments(path):
    if not path.exists():
        return
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            duration = status = "review"
            if r["start_ms"] and r["end_ms"] and r["outcome"] == "completed":
                try:
                    start, end = int(r["start_ms"]), int(r["end_ms"])
                    if start < 0 or end <= start:
                        raise ValueError
                    duration = end-start
                    status = duration_group(duration)
                except ValueError:
                    pass
            elif r["outcome"] in ("negative", "cancelled", "reset"):
                status = r["outcome"]
            yield [*r.values(), duration, status]


def main():
    base = ROOT / "Database/processed"
    OUT.mkdir(parents=True, exist_ok=True)
    with (base/"index.csv").open(encoding="utf-8") as f:
        index = list(csv.DictReader(f))
    counts, selected = Counter(), []
    for split in ("train", "test"):
        dataset = "shrec_"+split
        with np.load(base/(dataset+".npz"), allow_pickle=False) as data:
            frames = data["values"]
        chunks, offset = [], 0
        for r in index:
            if r["dataset"] != dataset:
                continue
            x = frames[int(r["start"]):int(r["stop"])]
            ms = len(x)*1000/30
            status = duration_group(ms)
            label = LABELS[int(r["label"])-1]
            counts[label,split,status] += 1
            if status != "selected":
                continue
            chunks.append(project(x))
            selected.append([dataset,r["item_id"],r["label"],label,round(ms,3),
                             "nominal_30fps",offset,offset+len(x)])
            offset += len(x)
        np.savez_compressed(OUT/(dataset+".npz"), values=np.concatenate(chunks))
    write_csv(OUT/"index.csv","dataset,item_id,label,action,duration_ms,basis,start,stop",selected)
    write_csv(OUT/"counts.csv","action,split,short,selected,long",
              ([name,s,*(counts[name,s,g] for g in ("short","selected","long"))]
               for name in LABELS for s in ("train","test")))
    local = ROOT/"Database/recordings/segments.csv"
    if local.exists():
        with local.open(encoding="utf-8-sig") as f:
            fields=next(f).strip()
        write_csv(OUT/"local.csv",fields+",duration_ms,status",local_segments(local))
    print(len(selected),"selected",sum(counts.values())-len(selected),"excluded")
    print(Counter(r[0] for r in selected))


if __name__ == "__main__":
    main()
