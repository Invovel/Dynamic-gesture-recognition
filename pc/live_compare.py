"""Local side-by-side camera test. Only the preview window reads scoring keys."""
import argparse
import json
from datetime import datetime
from functools import lru_cache
from time import perf_counter

import mediapipe
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pc.teacher import CHAINS
from pc.preview_events import draw_v9_points
from pc.v8_position import CameraSide
from pc.v9_compare import OUT, Lane, MODES, profile, push_live
from pc.v9_whitelist import active_bank
from pc.v9_trajectory import surface, finger_pose, FINGER_NAMES
from pc.v8_flow import features

TITLE='V9 | Gesture comparison | Esc to exit'
NAMES={'left':'向左','right':'向右','raised':'向上','lowered':'向下',
       'cw':'顺时针','ccw':'逆时针','palm_to_back':'掌心转手背','back_to_palm':'手背转掌心',
       'thumb':'拇指','middle':'中指','none':'静止','other':'未定'}
KEYS='left right raised lowered cw ccw none palm_to_back back_to_palm'.split()
TITLES=('轨迹与手形','加入白名单','下摆辅助','下摆辅助 + 白名单')
COLORS=('#bac8d8','#8dbaff','#f5c575','#68e5be')
STATES={'idle':'等待摊掌','open':'已启动','locked':'等待重新摊掌','fallback':'补采中',
        'left_unconfirmed':'等待左手','coverage_cancel':'框内不足 10 点',
        'back_cannot_start':'手背不启动，可斜掌或侧掌',
        'missing_landmarks':'未检测到手','base_clipped':'手掌出框','open_palm_to_start':'请摊开左手',
        'confirming':'确认摊掌中',
        'verify_timeout':'复验超时','cancel':'握拳取消','unseen':'缺少模板','expired':'处理超时',
        'candidate':'模板通过','near_template':'近邻建议','geometry':'几何判定',
        'trajectory_only':'轨迹建议','surface_transition':'翻掌建议','four_fingers_down':'四指下翻',
        'armed':'已启动','distance':'模板距离过大','first':'等待复验',
        'conflict':'候选冲突','no_budget':'补帧时间不足','pending':'等待复核',
        'pass':'通过','unverified':'仅建议，未上行','duplicate':'重复已拦截',
        'model_suggestion':'模型建议','review_disagrees':'复核分歧','unknown':'无匹配',
        'frame_gap':'采样中断','order':'顺序错误','old':'复核超时','disabled':'未启用'}


class Score:
    def __init__(self):
        self.target=''
        self.answers=[]
        self.total=0
        self.correct=[0]*len(MODES)

    def begin(self,key):
        self.target=KEYS[key-1]
        self.answers=[[] for _ in MODES]

    def finish(self):
        if not self.target:
            return
        self.total+=1
        expected=[] if self.target=='none' else [self.target]
        for j,answers in enumerate(self.answers):
            self.correct[j]+=int(answers==expected)
        row=dict(packet='SCORE',expected=self.target,answers=self.answers,
                 trials=self.total,correct=list(self.correct))
        self.target=''
        return row


@lru_cache(None)
def font(size,bold):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size)


def action_name(row):
    action=row.get('decision','')
    name=NAMES.get(action,action)
    if action in ('raised','lowered','left','right','cw','ccw'):
        pose=row.get('finger_pose','')
        prefix='四指/全掌' if pose in ('four','whole') else FINGER_NAMES.get(pose,'')
        if prefix and pose not in ('other','unknown'):
            return prefix+' · '+name
    return name


def stage_panel(d,label,lane):
    stages=lane.stages
    first=stages.get('FIRST',{})
    check=stages.get('EXTRA') or stages.get('VERIFY') or {}
    last=next(reversed(stages.values()),{})
    def names(s):
        return ' · '.join(NAMES.get(l,l) for l in s.split('|') if l) or '等待动作'
    def fit(x,y,s,size=15,color='#dce6f1'):
        while size>11 and d.textlength(s,font=font(size,False))>1015-x:
            size-=1
        label(x,y,s,size,color)
    label(678,120,'1   起点 · 预判 ×3 · 筛选 ×3 · 备用 ×1',16,COLORS[1],True)
    fit(678,145,names(first.get('labels','')))
    for j,(kind,offset,count) in enumerate((('START',0,1),('FIRST',1,3),('VERIFY',4,3),('EXTRA',7,1))):
        frames=lane.keyframes.get(kind,[])
        for k in range(count):
            x=678+42*(offset+k)
            d.rounded_rectangle((x,171,x+39,249),5,fill='#1c2938')
            if k>=len(frames):
                if kind=='EXTRA' and lane.unused is not None:
                    label(x+5,190,'弃用',13,'#91a8bf')
                    label(x+2,227,str(lane.unused),10,'#91a8bf')
                continue
            number,p=frames[k]
            q=p[:14,:2]*[640,360]
            q=(q-(q.max(0)+q.min(0))/2)*34/max(1,np.ptp(q,axis=0).max())+[x+20,199]
            for chain in CHAINS:
                d.line([tuple(q[i]) for i in chain],fill=COLORS[j],width=2)
            label(x+2,227,str(number),10,COLORS[j])
    label(678,257,'2   复核   /   下摆辅助 + 白名单',16,COLORS[-1],True)
    axis=check.get('axis','').split()
    model=f'{NAMES.get(axis[0],axis[0])} {axis[1]}' if axis else '—'
    bank=NAMES.get(check.get('nearest'),'—')
    if check.get('template_distance') is not None:
        bank+=f"  距离 {check['template_distance']:.2f}"
    fit(678,281,f'方向模型 {model}    模板 {bank}')
    verdict=check.get('decision','')
    message=action_name(check) if verdict else STATES.get(check.get('reason'),'等待复核')
    fit(678,303,(names(check['reviewed'])+'   →   ' if check.get('reviewed') else '')+message)
    guard=last.get('guard','pending')
    payload=last.get('uplink')
    command=f"#{payload['session']}  {payload['gesture']}" if payload else '—'
    label(678,330,'3   防护   /   模拟上行',16,COLORS[2],True)
    fit(678,353,f'{STATES.get(guard,guard)}    指令 {command}',16)


def panel(frame,lanes,score,ms,cost,source):
    img=Image.new('RGB',(1032,650),'#101822')
    d=ImageDraw.Draw(img)
    def label(x,y,s,size=17,color='#dce6f1',bold=False):
        d.text((x,y),s,font=font(size,bold),fill=color)
    a=lanes[-1]
    p=a.points
    view=cv.flip(frame,1)
    x,y,u,v=a.cam.c['zone']
    cv.rectangle(view,(int(x*640),int(y*360)),(int(u*640),int(v*360)),(175,234,90),2)
    pose='—'
    if p is not None:
        pts=np.rint(p[:,:2]*[640,360]).astype(np.int32)
        for chain in CHAINS:
            cv.polylines(view,[pts[list(chain)]],False,(175,234,90),2,cv.LINE_AA)
        draw_v9_points(cv,view,a.cam)
        f=features(p)
        pose={'back':'手背','palm':'掌心','side':'侧掌'}[surface(f)]+'  /  '+FINGER_NAMES[finger_pose(p,f)]
    img.paste(Image.fromarray(cv.cvtColor(view,cv.COLOR_BGR2RGB)),(16,16))
    label(680,14,f'V9    {source}    #{a.cam.session}',21,COLORS[-1],True)
    state=a.waiting or a.cam.state
    if state=='confirming':
        state=f'确认摊掌中   {a.cam.rise}/3'
    if state=='first' and a.predicted:
        state='预判'+NAMES.get(a.predicted,a.predicted)+'，等待复验'
    label(680,47,STATES.get(state,state),19,'#ffffff',True)
    label(680,74,f'框内 {a.cam.inside_count}/14    {pose}    {cost:.0f} ms / 帧',15)
    if a.predicted and a.cam.state=='idle':
        label(680,95,'上次预判   '+NAMES.get(a.predicted,a.predicted)+'（未复验）',14)
    else:
        label(680,95,'最近事件   '+STATES.get(a.reason,a.reason),14)
    stage_panel(d,label,a)
    for j,lane in enumerate(lanes):
        x=16+j*252
        color=COLORS[j]
        d.rounded_rectangle((x,392,x+243,553),12,fill='#1c2938')
        label(x+15,404,TITLES[j],17,color,True)
        label(x+175,406,f'共 {lane.count} 次',15)
        last=lane.last
        if last:
            title=action_name(last)
            label(x+14,438,title,19 if len(title)>7 else 23 if len(title)>4 else 29,'#ffffff',True)
            label(x+164,448,f"{last['ms']/1000:.1f} s",16)
            reason=STATES.get(last['reason'],last['reason'])
            if last['distance']!='':
                reason+=f"   距离 {last['distance']:.2f}"
            label(x+15,474,reason,15,color)
            if last.get('path_label'):
                source=last['path_label']
                track='食中指' if source.startswith('双指') else '掌心'
                note='支持' if last['path_support'] else ('仅观察' if last['path_reason']=='类别仅观察' else '未匹配')
                label(x+15,495,f"{track}轨迹 {source[-2:]}  {note}",14,color)
        else:
            label(x+15,442,'暂无结果',23,'#8499ac')
        label(x+15,516,f"测评 {score.correct[j]} / {score.total}   模板通过 {lane.supported}",15)
    test='自由测试' if not score.target else '本轮目标   '+NAMES[score.target]
    label(19,568,test,18,COLORS[-1],True)
    label(238,569,'1 左   2 右   3 上   4 下   5 顺时针   6 逆时针   7 静止   8 掌心转手背   9 手背转掌心   空格结算',16)
    label(19,608,'左手连续摊掌 3 帧启动，全程至少 10/14 点在框内。Esc 退出     |     仅预览，不保存画面、不发送键鼠指令',16,'#98aec3')
    return cv.cvtColor(np.asarray(img),cv.COLOR_RGB2BGR)


def totals():
    path=OUT/'scores.json'
    if not path.exists():
        return ['—']*len(MODES)
    report=json.loads(path.read_text(encoding='utf8'))
    rows=[r for r in report.values() if 'hits' in r['assist']]
    return [f"{sum(r[m]['hits'] for r in rows)} / {sum(r[m]['total'] for r in rows)}" for m in MODES]


def run(camera=0,clip=None):
    OUT.mkdir(parents=True,exist_ok=True)
    dest=OUT/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.jsonl')
    folder=active_bank(profile())
    lanes=[Lane(m,folder,live=True) for m in MODES]
    score=Score()
    model=CameraSide('VIDEO',1)
    cap=cv.VideoCapture(clip or camera)
    i=0
    start=perf_counter()
    last=-1
    with dest.open('x',encoding='utf8') as log:
        def emit(row):
            log.write(json.dumps(row,ensure_ascii=False)+'\n')
            log.flush()
        try:
            if not cap.isOpened():
                raise RuntimeError('Cannot open camera or clip')
            cv.namedWindow(TITLE,cv.WINDOW_NORMAL)
            cv.resizeWindow(TITLE,1032,650)
            while True:
                ok,frame=cap.read()
                if not ok:
                    if not i:raise RuntimeError('No frames')
                    break
                t=perf_counter()
                ms=max(last+1,round(cap.get(cv.CAP_PROP_POS_MSEC) if clip else (t-start)*1000))
                last=ms
                frame=cv.resize(frame,(640,360),interpolation=cv.INTER_AREA)
                hands=model.read(cv.cvtColor(frame,cv.COLOR_BGR2RGB),ms)
                previous=lanes[-1].predicted
                results=push_live(lanes,i,ms,hands,t)
                if results is None:
                    # Return straight to capture. Logging and the window event
                    # pump can both block long enough to delay the next frame.
                    i+=1
                    continue
                for j,rows in enumerate(results):
                    for row in rows:
                        emit(row)
                        if score.target and row['decision']:
                            score.answers[j].append(row['decision'])
                cost=(perf_counter()-t)*1000
                if i%3==0 or any(results) or lanes[-1].predicted!=previous or lanes[-1].waiting=='confirming':
                    cv.imshow(TITLE,panel(frame,lanes,score,ms,cost,'录像回放' if clip else '实时对照'))
                if i==0 or i%120==0:
                    emit(dict(packet='LIVE',frame=i,ms=ms,counts=[lane.count for lane in lanes]))
                i+=1
                key=cv.waitKey(1)&255
                if key in (27,ord('q')) or cv.getWindowProperty(TITLE,cv.WND_PROP_VISIBLE)<1:break
                if ord('1')<=key<=ord('9') and not score.target:
                    score.begin(key-ord('0'))
                    emit(dict(packet='TRIAL',frame=i,expected=score.target))
                if key==32 and score.target:
                    emit(score.finish())
        finally:
            for lane in lanes:
                for row in lane.link.close():
                    emit(row)
            emit(dict(packet='END',frames=i,trials=score.total,correct=score.correct))
            cap.release()
            model.close()
            cv.destroyAllWindows()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--clip')
    args=parser.parse_args()
    run(args.camera,args.clip)
