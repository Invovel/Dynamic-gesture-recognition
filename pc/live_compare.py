"""Local side-by-side camera test. Only the preview window reads scoring keys."""
import argparse
import json
import secrets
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
from pc.v9_session import Session
from pc.v9_trajectory import surface, finger_pose, FINGER_NAMES
from pc.v8_flow import features

TITLE='V9 | Gesture comparison | Esc to exit'
NAMES={'left':'向左','right':'向右','raised':'向上','lowered':'向下',
       'cw':'顺时针','ccw':'逆时针','palm_to_back':'掌心转手背','back_to_palm':'手背转掌心',
       'thumb':'拇指','middle':'中指','none':'静止','other':'未定'}
KEYS='left right raised lowered cw ccw none palm_to_back back_to_palm'.split()
TITLES=('轨迹与手形','加入白名单','下摆辅助','下摆辅助 + 白名单')
PHASE_TITLES=('当前采样','当前＋补轨迹','概率采样','概率＋补轨迹')
TURN_TITLES=('原采样·原判定','原采样·旋转模型','概率·原判定','概率·旋转模型')
COLORS=('#bac8d8','#8dbaff','#f5c575','#68e5be')
STATES={'idle':'等待摊掌','open':'已启动','locked':'等待重新摊掌','fallback':'补采中',
        'tracking_pause':'暂时丢点，等待左手恢复',
        'left_unconfirmed':'等待左手','coverage_cancel':'框内不足 10 点',
        'back_cannot_start':'手背不启动，可斜掌或侧掌',
        'missing_landmarks':'未检测到手','base_clipped':'手掌出框','open_palm_to_start':'请摊开左手',
        'confirming':'确认摊掌中',
        'verify_timeout':'复验超时','cancel':'握拳取消','unseen':'缺少模板','expired':'处理超时',
        'candidate':'模板通过','near_template':'近邻建议','geometry':'几何判定',
        'calibrated_right':'人工标定 · 全掌向右',
        'turn_model':'旋转模型 · 仅预览',
        'trajectory_only':'轨迹建议','surface_transition':'翻掌建议','four_fingers_down':'四指下翻',
        'thumb_extension':'拇指伸展建议',
        'path_review':'轨迹白名单建议','path_conflict':'轨迹候选冲突',
        'weak_motion':'位移不足','turn_or_arc':'有翻转或弧线，保留待核',
        'no_path_vote':'无合格轨迹票','path_mismatch':'轨迹与位移不符',
        'model_disagrees':'模型与轨迹不一致',
        'armed':'已启动','distance':'模板距离过大','first':'等待复验',
        'conflict':'候选冲突','no_budget':'补帧时间不足','pending':'等待复核',
        'pass':'通过','unverified':'仅建议，未上行','duplicate':'重复已拦截',
        'model_suggestion':'模型建议','review_disagrees':'复核分歧','unknown':'无匹配',
        'frame_gap':'采样中断','order':'顺序错误','old':'复核超时','disabled':'未启用'}


class Score:
    def __init__(self, lane_count=len(MODES)):
        self.target=''
        self.answers=[]
        self.total=0
        self.correct=[0]*lane_count
        self.turn_trials={k:[0,0] for k in ('cw','ccw')}
        self.focus={'left':[0,0,0],'lowered':[0,0,0]}
        self.latest={}

    def observe(self,row):
        if row['packet']=='START':
            self.latest={}
        if row['packet'] in ('STOP','CANCEL') and self.latest.get('VERIFY',{}).get('receiver')=='fallback' and 'EXTRA' not in self.latest:
            self.latest['halt']=row
        if row['packet'] in ('VERIFY','EXTRA'):
            if row['packet']=='VERIFY':
                self.latest={}
            self.latest[row['packet']]=row

    def begin(self,key):
        self.target=KEYS[key-1]
        self.answers=[[] for _ in self.correct]

    def finish(self):
        if not self.target:
            return
        self.total+=1
        expected=[] if self.target=='none' else [self.target]
        for j,answers in enumerate(self.answers):
            self.correct[j]+=int(answers==expected)
        if self.target in self.turn_trials:
            stats=self.turn_trials[self.target]
            stats[0]+=int(self.answers[-1]==expected)
            stats[1]+=1
        if self.target in self.focus:
            stats=self.focus[self.target]
            opposite='lowered' if self.target=='left' else 'left'
            stats[0]+=int(self.answers[-1]==expected)
            stats[1]+=1
            stats[2]+=int(opposite in self.answers[-1])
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
    check=stages.get('VERIFY',{})
    final=stages.get('EXTRA',{})
    last=next(reversed(stages.values()),{})
    def names(s):
        return ' · '.join(NAMES.get(l,l) for l in s.split('|') if l) or '等待动作'
    def fit(x,y,s,size=15,color='#dce6f1'):
        while size>11 and d.textlength(s,font=font(size,False))>1015-x:
            size-=1
        label(x,y,s,size,color)
    label(678,120,'1   起点 · 预判 ×3 · 核验 ×3 · 终检 ×1',16,COLORS[1],True)
    fit(678,145,names(first.get('labels','')))
    # Align all thumbnails in one coordinate system so the motion stays visible.
    points=[p[:14,:2]*[640,360] for group in lane.keyframes.values() for _,p in group]
    if points:
        all_points=np.concatenate(points)
        center=(all_points.max(0)+all_points.min(0))/2
        scale=34/max(1,np.ptp(all_points,axis=0).max())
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
            if number in (check.get('turn_frames') or check.get('model_frames',())) or kind=='EXTRA':
                d.line((x+5,174,x+34,174),fill=COLORS[-1],width=2)
            q=p[:14,:2]*[640,360]
            q=(q-center)*scale+[x+20,199]
            for chain in CHAINS:
                d.line([tuple(q[i]) for i in chain],fill=COLORS[j],width=2)
            label(x+2,227,str(number),10,COLORS[j])
    label(678,257,'2   必经核验   /   模型 + 白名单',16,COLORS[-1],True)
    axis=check.get('axis','').split()
    model=f'{NAMES.get(axis[0],axis[0])} {axis[1]}' if axis else '—'
    bank=NAMES.get(check.get('nearest'),'—')
    if check.get('template_distance') is not None:
        bank+=f"  距离 {check['template_distance']:.2f}"
    arc=check.get('arc_reference')
    turn=check.get('turn_model',{})
    if 'score' in turn:
        vote=NAMES.get(turn['vote'],'非旋转')
        fit(678,281,f"旋转分 {turn['score']:.2f}  {vote}    方向 {model}    模板 {bank}")
    elif arc:
        fit(678,281,f'四指/全掌 · {NAMES[arc]}轨迹参考（不触发）',15,COLORS[2])
    else:
        votes=names(check['path_votes']) if check.get('path_votes') else '—'
        fit(678,281,f'方向模型 {model}    模板 {bank}    轨迹票 {votes}')
    verdict=check.get('decision','')
    message=action_name(check) if verdict else STATES.get(check.get('reason'),'等待复核')
    if not verdict and check.get('path_review'):
        message=STATES.get(check['path_review'],message)
    fit(678,303,(names(check['reviewed'])+'   →   ' if check.get('reviewed') else '')+message)
    guard=last.get('guard','pending')
    payload=last.get('uplink')
    command=f"#{payload['session']}  {payload['gesture']}" if payload else '—'
    label(678,330,'3   终检与防护   /   模拟上行',16,COLORS[2],True)
    outcome=action_name(final) if final else ''
    if not check:
        outcome='未进入终检'
    elif guard=='fallback':
        outcome='等待新证据'
    elif final:
        outcome='补帧 '+(outcome or STATES.get(final['reason'],final['reason']))
    fit(678,353,f'{outcome}  {STATES.get(guard,guard)}    指令 {command}',16)


def timing_panel(d,label,score):
    check=score.latest.get('VERIFY',{})
    extra=score.latest.get('EXTRA',{})
    final=score.latest.get('halt') or (extra if extra and extra['receiver']!='unused' else check)
    def gap(row,key):
        return f"{row[key]:.2f} ms" if key in row else '—'
    d.rounded_rectangle((16,560,1015,627),9,fill='#162b37')
    label(29,566,f"本机发送   #{check.get('session','—')}",16,COLORS[0],True)
    label(217,566,'第一组 → 第二组    '+gap(check,'group_send_gap_ms'),16,COLORS[1],True)
    label(510,566,'第二组 → 备用    '+gap(extra,'reserve_send_gap_ms'),16,COLORS[2],True)
    reserve='等待' if not extra else '已复核' if extra['reserve_used'] else '弃用' if extra['receiver']=='unused' else '未使用'
    if 'halt' in score.latest:
        reserve='中止'
    label(839,566,'备用帧  '+reserve,16,COLORS[-1],True)
    verdict=action_name(final) or STATES.get(final.get('reason'),'等待结果')
    guard=final.get('guard','pending')
    label(29,596,f"复核   {verdict}    {STATES.get(guard,guard)}",15,'#ffffff')
    for i,(direction,(hits,total,other)) in enumerate(score.focus.items()):
        opposite='下' if direction=='left' else '左'
        label(465+i*277,596,f'{NAMES[direction]}  命中 {hits}/{total}    含误判{opposite} {other}',15,COLORS[-1])


def panel(frame,lanes,score,ms,cost,source):
    img=Image.new('RGB',(1032,705),'#101822')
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
    if a.cam.visibility_reason=='tracking_pause':
        state='tracking_pause'
    if state=='confirming':
        state=f'确认摊掌中   {a.cam.rise}/3'
    if state=='open':
        state='已就绪，请做动作'
    elif state=='first':
        direction=NAMES.get(a.predicted,a.predicted) if a.predicted else ''
        state=f'采集中  {direction}   {ms-a.cam.first:.0f} ms'
    elif state=='locked':
        state='请收手后重新摊掌' if a.cam.rise>=3 else f'重新摊掌   {a.cam.rise}/3'
    elif state=='fallback':
        state='等待新的补帧证据' if a.cam.awaiting_evidence else '本轮已复核'
    label(680,47,STATES.get(state,state),19,'#ffffff',True)
    label(680,74,f'框内 {a.cam.inside_count}/14    {pose}    {cost:.0f} ms / 帧',15)
    if a.stages.get('VERIFY') and a.cam.state in ('locked','fallback'):
        check=a.stages['VERIFY']
        method='位置停稳' if check.get('sample_reason')=='position_settled' else '动态采样'
        if check.get('sampling_seed') is not None:
            method='概率采样 · '+NAMES.get(check['timing_family'],{'circle':'画圈','pooled':'综合'}.get(check['timing_family'],'综合'))
        if check.get('sample_reason')=='early_review':
            method='提前复核 · '+NAMES.get(check['early_vote']['label'],'')
        extra=a.stages.get('EXTRA',{})
        final=extra if extra.get('reserve_used') else check
        if final.get('movement_ms') is not None and 'early_vote' in check:
            label(680,95,f"动作 {final['movement_ms']:.0f} ms   起势 {final['response_ms']:.0f} ms   {method}",13)
        else:
            label(680,95,f"起势至复核  {final.get('response_ms',check['verify_ms']):.0f} ms    {method}",14)
    elif a.predicted and a.cam.state=='idle':
        label(680,95,'上次预判   '+NAMES.get(a.predicted,a.predicted)+'（未复验）',14)
    else:
        label(680,95,'最近事件   '+STATES.get(a.reason,a.reason),14)
    stage_panel(d,label,a)
    for j,lane in enumerate(lanes):
        x=16+j*252
        color=COLORS[j]
        d.rounded_rectangle((x,392,x+243,553),12,fill='#1c2938')
        titles=PHASE_TITLES if a.cam.c.get('sampling_seed') is not None else TITLES
        if a.turn_model is not None:
            titles=TURN_TITLES if len(lanes)>1 else ('最近有效输出',)
        label(x+15,404,titles[j],17,color,True)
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
            if last.get('manual_method')=='turn':
                label(x+15,495,'人工参考  '+last['manual_ref'],14,color)
            elif last.get('path_label'):
                source=last['path_label']
                track='食中指' if source.startswith('双指') else '掌心'
                note='支持' if last['path_support'] else ('仅观察' if last['path_reason']=='类别仅观察' else '未匹配')
                label(x+15,495,f"{track}轨迹 {source[-2:]}  {note}",14,color)
        else:
            label(x+15,442,'暂无结果',23,'#8499ac')
        label(x+15,516,f"测评 {score.correct[j]} / {score.total}   模板通过 {lane.supported}",15)
    if len(lanes)==1:
        check=score.latest.get('VERIFY',{})
        turn=check.get('turn_model',{})
        d.rounded_rectangle((268,392,1015,553),12,fill='#1c2938')
        label(287,404,'旋转模型   /   你的视角',17,COLORS[3],True)
        if 'score' in turn:
            label(287,444,'旋转分  %.2f    %s'%(turn['score'],NAMES.get(turn['vote'],'非旋转')),22,'white',True)
            label(287,487,f"轨迹 {turn['count']} 帧   ·   {turn['end']-turn['start']:.0f} ms",16)
        else:
            label(287,450,'等待两指或三指轨迹',18)
        for i,key in enumerate(('cw','ccw')):
            hits,total=score.turn_trials[key]
            path='上 → 右 → 下 → 左' if key=='cw' else '上 → 左 → 下 → 右'
            label(631,415+i*44,f"{5+i}  {NAMES[key]}   {path}   {hits} / {total}",17,COLORS[i+1],True)
        label(287,518,'按数字键标记目标，完成一次动作后按空格。漏识别和重复输出均计为未命中。',15)
    test='自由测试' if not score.target else '本轮目标   '+NAMES[score.target]
    timing_panel(d,label,score)
    label(19,633,test,18,COLORS[-1],True)
    label(238,634,'1 左   2 右   3 上   4 下   5 顺时针   6 逆时针   7 静止   8 掌心转手背   9 手背转掌心   空格结算',16)
    if a.cam.c.get('sampling_seed') is not None:
        mode='单路模型＋白名单' if len(lanes)==1 else '四组均启用白名单'
        if a.early_model is not None:
            mode='Full · 成本调度' if getattr(a.early_model,'domain',None)=='personal' else '早期预测＋白名单'
        hint=f"{mode}。5 顺时针、6 逆时针，做一次后空格结算。Esc 退出。仅预览。随机种子 {a.cam.c['sampling_seed']}"
    else:
        hint='先按 1 或 4，左手摊掌 3 帧后做一次动作，空格结算。Esc 退出    |    白名单辅助组计分，含预览建议，不发送键鼠'
    label(19,670,hint,15,'#98aec3')
    return cv.cvtColor(np.asarray(img),cv.COLOR_RGB2BGR)


def totals():
    path=OUT/'scores.json'
    if not path.exists():
        return ['—']*len(MODES)
    report=json.loads(path.read_text(encoding='utf8'))
    rows=[r for r in report.values() if 'hits' in r['assist']]
    return [f"{sum(r[m]['hits'] for r in rows)} / {sum(r[m]['total'] for r in rows)}" for m in MODES]


def build_lanes(folder,seed=None,turn_model=None,single=False,early_model=None):
    if single and (turn_model is None or seed is None):
        raise ValueError('Single preview requires a rotation model and sampling seed')
    if seed is None:
        return [Lane(m,folder,live=True) for m in MODES]
    from pc.v9_phase import timing_profiles
    profiles=timing_profiles(folder.parent)
    print('Sampling seed',seed,'reference counts',{k:len(v['spans']) for k,v in profiles.items()},flush=True)
    lanes=[]
    for tag,randomized,bridge in (('baseline',False,False),('bridge',False,True),
                                  ('random',True,False),('assist',True,True)):
        if single and tag!='assist':
            continue
        lane=Lane('assist',folder,live=True,sampling_seed=seed if randomized else None,
                  bridge_turns=bridge or turn_model is not None,timing_profiles=profiles,
                  turn_model=turn_model if bridge else None,
                  early_model=early_model if tag=='assist' else None)
        lane.mode=tag
        lanes.append(lane)
    return lanes


def run(camera=0,clip=None,record=None,seed=None,turn_path=None,single=False,early=False,early_model=None):
    if clip and record:
        raise ValueError('Live capture only')
    OUT.mkdir(parents=True,exist_ok=True)
    dest=OUT/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.jsonl')
    folder=active_bank(profile())
    turn_model=None
    if turn_path:
        from pc.v9_turn import TurnModel
        turn_model=TurnModel.load(turn_path)
        if seed is None:
            seed=secrets.randbits(32)
    if early:
        from pc.v9_early import EarlyModel
        early_model=EarlyModel()
    lanes=build_lanes(folder,seed,turn_model,single,early_model)
    score=Score(len(lanes))
    model=CameraSide('VIDEO',1)
    cap=cv.VideoCapture(clip or camera)
    i=0
    start=perf_counter()
    last=-1
    with dest.open('x',encoding='utf8') as log:
        recording=None
        def emit(row):
            log.write(json.dumps(row,ensure_ascii=False)+'\n')
            log.flush()
            if recording:
                recording.event(row)
        try:
            if not cap.isOpened():
                raise RuntimeError('Cannot open camera or clip')
            source='录像回放' if clip else '实时对照'
            if record:
                path=dest.with_suffix('.sqlite')
                recording=Session(path,folder,camera,record=='video')
                source='录制中' if recording.images else '记录点位'
                print(path,flush=True)
            cv.namedWindow(TITLE,cv.WINDOW_NORMAL)
            cv.resizeWindow(TITLE,1032,705)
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
                detector_ms=(perf_counter()-t)*1000
                previous=lanes[-1].predicted
                results=push_live(lanes,i,ms,hands,t)
                if recording:
                    recording.frame(i,ms,(t-start)*1000,detector_ms,hands,lanes[-1],score.target,frame)
                for j,rows in enumerate(results):
                    for row in rows:
                        if j==len(lanes)-1:
                            score.observe(row)
                        emit(row)
                        if score.target and row['decision']:
                            score.answers[j].append(row['decision'])
                cost=(perf_counter()-t)*1000
                if i%3==0 or any(results) or lanes[-1].predicted!=previous or lanes[-1].waiting=='confirming':
                    cv.imshow(TITLE,panel(frame,lanes,score,ms,cost,source))
                if i==0 or i%120==0:
                    emit(dict(packet='LIVE',frame=i,ms=ms,counts=[lane.count for lane in lanes]))
                i+=1
                key=cv.waitKey(1)&255
                if key in (27,ord('q')) or cv.getWindowProperty(TITLE,cv.WND_PROP_VISIBLE)<1:break
                if ord('1')<=key<=ord('9') and not score.target:
                    score.begin(key-ord('0'))
                    emit(dict(packet='TRIAL',frame=i,expected=score.target))
                if key==32 and score.target:
                    emit(dict(score.finish(),frame=i-1,ms=ms))
        finally:
            for lane in lanes:
                for row in lane.link.close():
                    emit(row)
            emit(dict(packet='END',frames=i,trials=score.total,correct=score.correct))
            cap.release()
            model.close()
            cv.destroyAllWindows()
            if recording:
                recording.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--clip')
    parser.add_argument('--record',choices=('points','video'))
    parser.add_argument('--phase-sampling',action='store_true')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--turn-model',help='Local rotation weights for paired preview comparisons')
    parser.add_argument('--single',action='store_true',help='Run only the trained rotation preview lane')
    parser.add_argument('--early',action='store_true',help='Enable the trained prefix scheduler in the assisted lane')
    args=parser.parse_args()
    seed=secrets.randbits(32) if args.phase_sampling and args.seed is None else args.seed
    if args.early and not args.turn_model:
        parser.error('--early requires --turn-model')
    run(args.camera,args.clip,args.record,seed,args.turn_model,args.single,args.early)
