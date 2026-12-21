"""Offline budget and timestamp pairing examples. No measured device data."""
import csv
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = ROOT / "References/upstream/V53L7CX-Library/include/vl53l7cx_api.h"
TOF_PERIOD = 1000 / 60
CAM_PERIOD = 1000 / 30


def result_size(reduced):
    # Pinned vl53l7cx_start_ranging, 16 zones and one target per zone.
    headers = re.findall(r"#define\s+VL53L7CX_(\w+)_BH\s+\(\(uint32_t\)(0x[0-9A-F]+)U", API.read_text())
    headers = headers[:12]
    assert len(headers) == 12 and headers[-1][0] == "MOTION_DETECT"
    keep = {"START", "METADATA", "COMMONDATA", "NB_TARGET_DETECTED", "DISTANCE", "TARGET_STATUS"}
    total = 24
    for name, value in headers:
        if reduced and name not in keep:
            continue
        header = int(value, 16)
        kind = header & 15
        total += 4 + (16 * kind if 1 <= kind <= 12 else (header >> 4) & 4095)
    return total


def pair(phase, lost=()):
    # One second in steady state. The previous and next camera frames are buffered.
    camera = [(i, i*CAM_PERIOD+phase) for i in range(-1, 32) if i not in lost]
    for seq in range(60):
        t = seq * TOF_PERIOD
        # Use the earliest frame at or after the sample, allowing float roundoff.
        cid, c = next((i, ts) for i, ts in camera if ts >= t-1e-8)
        closest = round(c / TOF_PERIOD)
        # Mark only the closest ToF sample for each new camera frame as paired.
        paired = min(camera, key=lambda item: abs(item[1]-t))
        visual = paired[0] if round(paired[1]/TOF_PERIOD) == seq else None
        yield dict(tof_id=seq, tof_ms=round(t, 3), paired_camera_id=visual,
                   next_camera_id=cid, next_camera_ms=round(c, 3),
                   next_camera_nearest_tof=closest, wait_ms=round(c-t, 3))


def main():
    for reduced in (False, True):
        size = result_size(reduced)
        # Two addresses and two register bytes, including ACK clocks.
        ms = (size+4)*9/400
        print(f"400kHz I2C: {size} B, >= {ms:.2f} ms, >= {100*ms/TOF_PERIOD:.1f}% bus")
    out = ROOT / "build"
    out.mkdir(exist_ok=True)
    rows = list(pair(7))
    with (out/"timing-example.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("synthetic 1s, phase=7ms:", len(rows), "ToF,", sum(x["paired_camera_id"] is not None for x in rows), "paired")
    for lost in ((), (10,)):
        # 1000 phases; add processing allowances, not observed timings.
        worst = max(r["wait_ms"] for i in range(1000) for r in pair(i*CAM_PERIOD/1000, lost))
        print(f"lost={len(lost)} max next-camera wait {worst:.2f} ms, with 33+8+10+10 ms allowances {worst+61:.2f} ms")
    rate = 60*(16*4+12)+30*(84+12)
    print(f"payload with assumed framing {rate} B/s, 3s {3*rate} B, 8N1 {rate*10} bit/s")
    print("template bank bytes", 64*4*32*8*2)
    for depth in (300, 350, 400):
        width = 2*depth*math.tan(math.pi/6)
        print(f"Z={depth} mm: width {width:.1f} mm, nominal pitch {width/4:.1f} mm, span {250*4/width:.2f} pitches")
    # Frame 1 is the first post-onset measurement. No inference or transport.
    for hz in (60, 30):
        print(f"{hz} Hz: 20th sample after onset {(20-1)*1000/hz:.1f} to {20*1000/hz:.1f} ms")
        for total in (30, 45):
            print(f"  potential lead vs {total}th frame: {(total-20)*1000/hz:.1f} ms")
    # Worst sampling phase, then a NEW camera frame strictly after the Nth ToF.
    # Not applicable to parallel processing or cached earlier visual evidence.
    for n in (1, 2, 3, 4, 20):
        print(f"strict sequential, {n} ToF + next image + 61 ms: {n*TOF_PERIOD+CAM_PERIOD+61:.1f} ms")


if __name__ == "__main__":
    main()
