"""Fixed S01-S04 split for single-left visual landmark distillation."""
from pathlib import Path
import csv,sqlite3,json
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1]
DB=ROOT/'Database'
OUT=DB/'edge_v1'
OUT.mkdir(exist_ok=True)
def prepare():
    cv2.setNumThreads(1)
    con=sqlite3.connect((DB/'whitelist/gestures.sqlite').as_uri()+'?mode=ro',uri=True)
    rows=con.execute("select clip,filename,session from clips order by clip").fetchall()
    con.close()
    images=[]; targets=[]; ids=[]; frames=[]; flags=[]; times=[]; scales=[]; splits=[]; votes=[]
    # A13 contains both hands despite its original filename. Do not use it as empty background.
    for clip,name,s in rows:
        group='hand_study' if s in ('S01','S02') else 'stream_study'
        with np.load(DB/group/'fused'/Path(name).with_suffix('.npz')) as z:
            video=cv2.VideoCapture(str(DB/'recordings/raw'/name))
            assert video.isOpened()
            idx=-1
            for j,i in enumerate(z['frame']):
                while idx<i:
                    assert video.grab()
                    idx+=1
                negative=clip in ('C_N_empty','A10','A11','B0010','B0011','B0026','B0027','B0028','A13')
                good=z['usable'][j,0] and z['detected'][j,0]==1
                split='test' if clip in ('A11','B0028') or s=='S04' or (s=='S03' and clip!='C_N_empty') else 'train'
                if split=='train' and not (negative or good):continue
                ok,im=video.retrieve()
                assert ok
                img=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(96,64),interpolation=cv2.INTER_AREA)
                images.append(img[:,::-1].copy())
                targets.append(z['xy'][j,0,:14]);ids.append(clip);frames.append(i);times.append(z['video_ms'][j])
                flags.append(0 if negative else 1 if good else -1)
                splits.append(split);scales.append(z['scale_px'][j,0]);votes.append(z['source_mask'][j,0])
            video.release()
        print(clip,len(ids),flush=True)
    np.savez(OUT/'images.npz',images=np.array(images),target=np.array(targets,dtype=np.float32),
             clip=ids,frame=frames,ms=times,flag=flags,split=splits,scale=scales,votes=votes)
if __name__=='__main__':prepare()
