"""Apply frozen V3/V4 to new takes. Only read archived videos and timing metadata."""
from pc.edge_dense import run_video,ROOT
import json,numpy as np
OUT=ROOT/'Database/hold_study'
RAW=ROOT/'Database/recordings/raw'
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for k in range(6,14):
        video=RAW/f'P01_S04_L_stream_{k:04d}.mp4'
        ts=np.array(json.loads(video.with_suffix('.timing.json').read_text()))
        v=run_video(video,ts)
        np.savez(OUT/f'D{k:02d}.npz',capture_ms=ts,tracks=v)
        print(k,v.shape, (v[:,:,28]>=0).sum(1),flush=True)
