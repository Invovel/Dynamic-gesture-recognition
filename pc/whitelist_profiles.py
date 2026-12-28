"""Unfiltered signatures and per-model statistics. These never enable whitelist actions."""
from collections import defaultdict,Counter
import numpy as np

ALIAS={'向左':'整掌向左','向右':'整掌向右','向上':'整掌向上','向下':'整掌向下',
       '双指向左摆':'双指向左','双指向右摆':'双指向右','双指下压':'双指向下','双指上抬':'双指向上',
       '屈指':'收指','掌面转手背候选':'翻掌','手背转掌面候选':'翻掌','掌面翻转':'翻掌',
       '指尖接近':'拇食接近','指尖分开':'拇食分开','同时握拳候选':'双手握拳','摊开':'双手摊开',
       '双手收拳候选':'双手握拳','双手向外摊开':'双手摊开','收指留拇指候选':'收指留拇指',
       '靠拢':'双手靠拢','恢复张开':'伸指'}
FIELDS=['TI','TM','IM','thumb_base','palm_x','palm_y','pair_x','pair_y','turn','scale_px','index_ext','middle_ext']
DELTA=['delta_'+f for f in FIELDS]
def describe(rows,keys=FIELDS):
    if not rows:return None
    vals=np.array(rows)
    return {k:np.round(col,4).tolist() for k,col in zip(keys,np.percentile(vals,[10,50,90],axis=0).T)}
def add_profiles(db,export):
    by=defaultdict(list)
    for clip,ms,frame,engine,side,pose,quality,*vals in db.execute("""SELECT clip,ms,frame,engine,side,pose,quality,
        TI,TM,IM,thumb_base,palm_x,palm_y,pair_x,pair_y,turn,scale_px,index_ext,middle_ext FROM detectors ORDER BY clip,frame"""):
        by[clip].append((ms,frame,engine,side,pose,quality,vals))
    segments=[];profiles=defaultdict(list);counts=defaultdict(Counter);changes=defaultdict(list)
    roles={o:r for o,r in db.execute("SELECT source,role FROM timeline WHERE source<>''")}
    intervals=[('相位',sid,c,a,b,roles[sid],x) for sid,c,a,b,x in db.execute(
        'SELECT source,clip,start_ms,end_ms,category FROM source_intervals')]
    intervals.extend(('分组',*row) for row in db.execute('SELECT segment,clip,start_ms,end_ms,role,family FROM windows'))
    for kind,sid,clip,a,b,role,label in intervals:
        local=[x for x in by[clip] if a<=round(x[0])<b]
        for eng in ['mediapipe','rtmpose','yolo']:
            for h in ('LR' if role=='B' else role):
                detections=[x for x in local if x[2]==eng and x[3]==h]
                samples=[x[-1] for x in detections if x[-1][0] is not None]
                signature=describe(samples)
                status='可测' if samples else ('采样间隙' if not local else '无匹配手')
                clean=sum(x[5]=='正常' for x in detections)
                if samples and clean<len(samples):status='含偏差'
                row=dict(level=kind,source=sid,clip=clip,action=label,role=role,engine=eng,hand=h,measured=len(samples),
                    clean=clean,status=status,shapes=dict(Counter(x[4] for x in detections)),summary=signature)
                key=(kind,label,role,eng,h)
                # Endpoint change is descriptive only. Never infer velocity from one frame.
                delta=None
                if len({x[1] for x in detections})==len(samples) and len(samples)>=2:
                    v=np.array(samples[-1])-samples[0]
                    v[4:6]/=signature['scale_px'][1]
                    changes[key].append(v)
                    delta=dict(zip(DELTA,v.round(4).tolist()))
                row.update(delta=delta)
                segments.append(row)
                counts[key][status]+=1
                if signature:profiles[key].append([signature[f][1] for f in FIELDS])
    aggregate=[]
    for (kind,label,role,eng,h),counter in counts.items():
        key=(kind,label,role,eng,h)
        aggregate.append(dict(level=kind,action=label,role=role,engine=eng,hand=h,n=sum(counter.values()),
            measured=len(profiles[key]),quality=dict(counter),summary=describe(profiles[key]),
            dynamic_n=len(changes[key]),delta=describe(changes[key],DELTA)))
    export(db,'signatures',segments,'level,source,engine,hand')
    export(db,'all_profiles',aggregate,'level,action,role,engine,hand')
    db.executescript("""
    CREATE VIEW action_catalog AS SELECT a.*,b.action AS canonical,b.role,
        max(b.measured) AS best_samples,sum(b.measured>0) AS observed_tracks
        FROM all_actions a JOIN signatures b ON a.source=b.source AND b.level='相位' GROUP BY a.source;
    CREATE VIEW motion_library AS SELECT p.*,coalesce(c.status,'仅归档') AS template_status
        FROM all_profiles p LEFT JOIN class_profiles c ON p.level='相位' AND p.action=c.label
        AND (p.role='L' OR (p.role='B' AND p.action LIKE '双手%'));
    CREATE VIEW sequence_all AS
      WITH s AS (SELECT source,clip,start_ms,end_ms,role,category,evidence,
        lag(category) over w AS prior,lead(category) over w AS following,
        start_ms-lag(end_ms) over w AS gap_ms,lag(source) over w AS previous_id
        FROM action_catalog WINDOW w AS (PARTITION BY clip ORDER BY start_ms,end_ms,source))
      SELECT *,CASE WHEN gap_ms<0 THEN '边界重叠' WHEN gap_ms IS NULL THEN '起点' ELSE '相邻' END AS relation FROM s;
    CREATE VIEW action_links AS SELECT role,prior,category AS following,count(*) AS n,
      count(distinct clip) AS clips,sum(gap_ms<0) AS overlaps,min(gap_ms) AS min_gap,max(gap_ms) AS max_gap
      FROM sequence_all WHERE prior IS NOT NULL GROUP BY role,prior,category;
    """)
    assert db.execute('SELECT count(*) FROM action_catalog').fetchone()==(657,)
    assert db.execute("SELECT count(distinct source) FROM signatures WHERE level='分组'").fetchone()==(48,)
    assert not db.execute('SELECT source FROM signatures GROUP BY level,source HAVING count(distinct engine)<>3').fetchall()
