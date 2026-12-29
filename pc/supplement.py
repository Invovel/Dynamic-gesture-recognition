"""Guided, operator-started S03 capture. No gesture bindings or live inference."""
import os
import subprocess
import sys
from math import ceil
from pathlib import Path
import numpy as np
import cv2 as cv
from pc.guide import PREP, banner
from pc.record import record, ROOT

TAKES = (
    ("L_palmleft", "左手整掌向左  ←", "拇指收拢，四指自然伸直。向左平移，稍停，放松后回位。"),
    ("L_palmright", "左手整掌向右  →", "保持拇指收拢。改为向右平移，稍停，放松后回位。"),
    ("L_palmup", "左手整掌向上  ↑", "保持拇指收拢。从稍低处向上平移，指尖留在画面中。"),
    ("L_palmdown", "左手整掌向下  ↓", "保持拇指收拢。从稍高处向下平移，手腕留在画面中。"),
    ("L_pairin", "双指下压回位 · 拇指收拢", "固定左掌，拇指收拢，食指和中指一起下压，再抬起。"),
    ("L_pairout", "双指下压回位 · 拇指外展", "只把拇指向外展开。保持左掌不动，重复上一段的双指动作。"),
    ("N_empty", "无手背景", "双手都移出画面，保持自然坐姿，等录制结束。"),
)

class Plan:
    duration = 15  # Keep the completed S03 calibration protocol reproducible.
    def __init__(self,raw):
        self.done={i for i,(mode,*_) in enumerate(TAKES)
                   if any(p.stat().st_size and p.with_suffix('.timing.json').exists()
                          for p in raw.glob(f'P01_S03_{mode}_*.mp4'))}
        self.index=self.next_pending()
        self.last=''
        self.shown=False

    def next_pending(self):
        return next((i for i in range(len(TAKES)) if i not in self.done),0)

    @property
    def finished(self):
        return len(self.done)==len(TAKES)

    @property
    def mode(self):
        return TAKES[self.index][0]

    def destination(self,raw):
        for i in range(1,10000):
            path=raw/f'P01_S03_{self.mode}_{i:04d}.mp4'
            if not path.exists() and not path.with_suffix('.timing.json').exists():
                return path
        raise RuntimeError('S03 take limit exceeded')

    def select(self,key):
        if ord('1') <= key <= ord('7'):
            self.index=key-ord('1')
            self.shown=False
            return True
        return False

    def ready(self):
        if not self.shown:
            print('Preview ready', self.mode, flush=True)
            self.shown=True

    def advance(self,dest):
        self.done.add(self.index)
        self.last=f'已保存第 {self.index+1} 段'
        self.index=self.next_pending()
        self.shown=False

    def preview(self,frame,elapsed):
        mode,name,detail=TAKES[self.index]
        active=elapsed is not None and elapsed>=0
        title=f'S03   镜像预览     第 {self.index+1} / 7 段      已完成 {len(self.done)} / 7      {self.last}'
        if elapsed is None:
            phase='等待确认'
            hint=f'空格  准备 {PREP} 秒后开始     1–7  选段或重录     M  切换镜像     Esc  结束并归档'
            if self.index in self.done:
                title+='     重录会另存'
        elif active:
            phase=f'录制 {max(0,ceil(self.duration-elapsed))} 秒'
            hint=('双手保持在画面外' if mode=='N_empty' else '建议做 3 次，间隔约 1 秒')+'     Enter  提前保存     Esc  放弃本段并退出'
        else:
            phase=f'准备 {ceil(-elapsed)} 秒'
            hint='准备时间不写入视频。录完自动暂停，按空格再开始。Esc  取消并退出'
        h,w=frame.shape[:2]
        mirror=cv.flip(cv.resize(frame,(900,round(900*h/w))),1)
        return np.vstack((banner(title,phase,name,detail,hint,active),mirror))

def main():
    base=ROOT/'Database/recordings'
    raw=base/'raw'
    plan=Plan(raw)
    if not plan.finished:
        record(raw,session=3,repeat=True,plan=plan)
    print('Camera released. Completed',len(plan.done),'of 7',flush=True)
    if plan.done:
        # Keep OpenCV capture and decoding in separate processes on Windows.
        env=dict(os.environ,OPENCV_FFMPEG_THREADS='1')
        subprocess.run([sys.executable,'-X','utf8','-m','pc.video_db','archive'],
                       cwd=ROOT,env=env,check=True)
        print('Snapshot archive complete.',flush=True)

if __name__=='__main__':
    main()
