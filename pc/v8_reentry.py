"""Check reacquisition after a gap using stitched source frames. Not natural re-entry timing."""
import mediapipe
import cv2 as cv
import csv
from pc.v8_position import CameraSide,interpret
from pc.v6_reference import DB,CLIPS

def run():
    blocks=[]
    for k in CLIPS:
        cap=cv.VideoCapture(str(DB/'recordings/raw'/f'P01_S04_L_stream_{k:04d}.mp4'))
        def clip(begin,end):
            cap.set(cv.CAP_PROP_POS_FRAMES,begin)
            seq=[]
            for i in range(begin,end+1):
                ok,img=cap.read()
                assert ok
                seq.append(cv.cvtColor(cv.resize(img,(640,360),interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB))
            return seq
        if k==20:
            absent=clip(578,595)
        blocks.append(clip(20,27))
        cap.release()
    rows=[]
    for mode,limit in [('IMAGE',2),('VIDEO',1),('VIDEO',2)]:
        a=CameraSide(mode,limit)
        ms=0
        def measure(seq):
            nonlocal ms
            out=[]
            for im in seq:
                ms+=33
                out.append(interpret(a.read(im,ms),640,360)['state'])
            return out
        try:
            measure(blocks[-1])
            for k,block in zip(CLIPS,blocks):
                gone=measure(absent)
                after=measure(block)
                rows.append(dict(mode=mode+str(limit),clip=k,empty=gone.count('missing'),
                    first_left=after.index('Left')+1 if 'Left' in after else None,left=after.count('Left')))
        finally:
            a.close()
    folder=DB/'edge_v8_position'
    folder.mkdir(exist_ok=True)
    with (folder/'reentry.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(rows)


if __name__=='__main__':
    run()
