"""PC-only candidate annotations. No serial, camera or robot access."""
import csv
import json
from math import hypot
from pathlib import Path
from statistics import median

if __package__:
    from .model_paths import model_path
else:
    from model_paths import model_path

ROOT = Path(__file__).resolve().parents[1]
IDS = (0, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 16, 17, 20)
BASE = (0, 4, 7, 10, 12)
CHAINS = ((0,1,2,3), (0,4,5,6), (0,7,8,9), (0,10,11), (0,12,13), (4,7,10,12))


def project(hand):
    if not hand:
        return [None] * 15
    if len(hand) != 21:
        raise ValueError("Expected one 21-point hand")
    pts = []
    for index in IDS:
        x, y = hand[index].x, hand[index].y
        pts.append((x, y) if 0 <= x <= 1 and 0 <= y <= 1 else None)
    center = None
    if all(pts[i] is not None for i in BASE):
        center = tuple(sum(pts[i][axis] for i in BASE) / 5 for axis in (0, 1))
    return pts + [center]


def compare(points, label):
    w, h = label["width"], label["height"]
    distances = []
    visible = 0
    for ref in label["points"]:
        i = ref["id"]
        if i < 14 and ref["state"] == "visible":
            visible += 1
            if points[i] is not None:
                x, y = points[i]
                distances.append(100 * hypot(x*w-ref["x"], y*h-ref["y"]) / hypot(w, h))
    return visible, distances


def preview(cv, image, points):
    h, w = image.shape[:2]
    xy = [None if p is None else (round(p[0]*(w-1)), round(p[1]*(h-1))) for p in points]
    for chain in CHAINS:
        for a, b in zip(chain, chain[1:]):
            if xy[a] and xy[b]:
                cv.line(image, xy[a], xy[b], (30, 205, 245), 2, cv.LINE_AA)
    for i, p in enumerate(xy):
        if p:
            cv.circle(image, p, 5, (80, 230, 60) if i < 14 else (220, 70, 230), -1)
            cv.putText(image, str(i), (p[0]+6,p[1]), cv.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 2)
    return image


def main():
    import cv2 as cv
    import mediapipe as mp
    import numpy as np
    source = ROOT / "Database/Mainview"
    out = ROOT / "build/candidates"
    out.mkdir(parents=True, exist_ok=True)
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path("mediapipe"))),
        num_hands=1, running_mode=vision.RunningMode.IMAGE)
    rows, all_errors = [], []
    with vision.HandLandmarker.create_from_options(options) as model:
        for path in sorted((source/"labels").glob("*.json")):
            label = json.loads(path.read_text(encoding="utf-8-sig"))
            image = cv.imdecode(np.fromfile(source/"images"/label["file"], dtype=np.uint8), cv.IMREAD_COLOR)
            if image is None or image.shape[:2] != (label["height"], label["width"]):
                raise ValueError(f"Check orientation and size for {path.name}")
            scale = min(1, 800/max(image.shape[:2]))
            small = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
            hands = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                         data=cv.cvtColor(small, cv.COLOR_BGR2RGB))).hand_landmarks
            points = project(hands[0] if hands else None)
            visible, distances = compare(points, label)
            all_errors.extend(distances)
            rows.append([label["file"], int(bool(hands)), visible, len(distances),
                         round(median(distances), 3) if distances else "", int(points[14] is not None)])
            result = dict(file=label["file"], status="candidate", xy_normalized=points)
            (out/path.name).write_text(json.dumps(result, indent=2), encoding="utf-8")
            cv.imencode(".jpg", preview(cv, small, points))[1].tofile(out/(path.stem+".jpg"))
    if not rows:
        raise SystemExit("No Mainview labels found")
    with (out/"report.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file","hand","visible","paired","median_pct_diagonal","candidate_center"])
        writer.writerows(rows)
    print(f"images={len(rows)} detected={sum(r[1] for r in rows)} visible={sum(r[2] for r in rows)} paired={len(all_errors)}")
    if all_errors:
        print(f"median distance / diagonal = {median(all_errors):.3f}%")


if __name__ == "__main__":
    main()
