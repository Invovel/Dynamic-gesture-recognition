"""D14–D17 offline review. Manual phase boundaries, no OS control or model training."""
import sqlite3
from statistics import median
import numpy as np
from pc.hold_study import OUT,DB,get_data,clean,classify,csvwrite
from pc.gesture_session import Observation, Session, VerticalOrigin

# Zero-based frame indices. Each tuple is departure, arrival, last observed tail.
# D14/15 start at the raised preparatory pose. D16 has both compact and extended starts.
MAIN={
 14:[(83,91,163),(261,268,307),(401,409,455),(530,537,597)],
 15:[(117,124,150),(213,221,243),(290,298,330),(377,384,416),(471,478,509),(559,566,601)],
 16:[(105,112,175),(258,265,305),(371,378,425),(486,493,536),(556,562,585)]}
# Alternation is partial evidence only. Never generate commands from these examples.
CHAINS=[[(83,94),(98,106),(110,118),(122,128),(132,143),(149,156),(161,173),(179,185),(191,205),(211,220),(226,244),(251,256),(264,287),(294,302),(307,316)],
        [(375,388),(397,407),(414,423),(430,443),(449,461),(467,478),(484,500),(507,518),(528,541),(547,557)]]
def spans(k):
    if k in MAIN:
        for a,b,c in MAIN[k]:
            yield a,b,c,'up' if k==16 else 'down','sample'
    else:
        for h,chain in enumerate(CHAINS):
            for j,((_,a),(b,c)) in enumerate(zip(chain,chain[1:])):
                yield a,b,c,('down' if (j+h)%2==0 else 'up'),'branch'

PREP={14:[60,237,380,514],15:[94,180,275,359,453,544],16:[79,256,368,483,554]}
TITLES={14:'向下 · 拇指收起',15:'向下 · 拇指展开',16:'向上 · 两种拇指状态',17:'交替 · 仅作分支'}
def displacement(u,a):
    y=u[:,1]+u[:,2]*u[:,4]
    ref=VerticalOrigin.measure(zip(y[a-3:a+1],u[a-3:a+1,2]))
    return [ref.displacement(z) if ref else None for z in y]

def robust(v,b):
    group=[x for x in v[b:b+4] if x is not None]
    return round(float(median(group)),3) if len(group)>=2 else None

def analyze(db,k):
    tag,name,t,ms,f,v,events,p,pred=get_data(db,k)
    frames=[]
    for i,(mp,tiny) in enumerate(zip(f,v)):
        row=dict(clip=tag,frame=i,video_ms=round(float(ms[i]),2),capture_ms=round(float(t[i]),2),
                 segment=None,phase='context',mp_travel=None,v4_travel=None,preview=None)
        for key,z in [('mp',mp),('v4',tiny)]:
            row[key+'_pose']=classify(z)[0]
            for suffix,val in zip(['tip_y','palm','palm_y','thumb_middle_base','finger_axis'],
                                  [z[1]+z[2]*z[4],z[2],z[1],z[10],z[4]]):
                row[key+'_'+suffix]=clean(val)
        frames.append(row)
    records=[]
    for j,(a,b,c,d,role) in enumerate(spans(k)):
        key=f'{tag}-{j+1:02d}'
        start=PREP[k][j] if k!=17 else a
        mp,tiny=displacement(f,a),displacement(v,a)
        session=Session()
        strict=Session()
        strict_pulse=None
        opened=False
        fired=[];held=[]
        for i in range(start,c+1):
            # Consecutive branches may share a pivot. Both ranges retain it.
            phase='branch' if role=='branch' else 'preparation' if i<a else 'stroke'
            obs=Observation(round(t[i]),'pair',d,new_stroke=i==a,endpoint=i>=b,
                            stable=i>=b,valid=tiny[i] is not None or i<a,
                            phase=phase,travel=tiny[i])
            if strict.push(obs).startswith('scroll_'):
                strict_pulse=i
            # Missing coordinates are not a positive "fist" or "left region"
            # observation. Before any output, let the capture watchdog decide.
            now=round(t[i])
            if phase=='stroke' and tiny[i] is None and (not opened or session.state=='pending'):
                out=session.tick(now)
            elif phase=='stroke' and not opened and i>a:
                # Allow a late first sample only close to a valid fixed origin.
                if t[i]-t[a]>=session.timeout_ms or abs(tiny[i])>=session.min_travel:
                    out='lost'
                else:
                    out=session.push(Observation(now,'pair',d,new_stroke=True,travel=tiny[i]))
            else:
                out=session.push(obs)
            if out=='preview':opened=True
            if out.startswith('scroll_'):fired.append(i)
            if out.startswith('hold_'):held.append(i)
            frames[i].update(segment=key,phase='tail' if phase=='stroke' and i>=b else phase,
                             mp_travel=clean(mp[i]) if i>=a and mp[i] is not None else None,
                             v4_travel=clean(tiny[i]) if i>=a and tiny[i] is not None else None,
                             preview=out)
        assert len(fired)<=1 and len(held)<=len(fired)
        if role=='branch':assert not fired and not held
        records.append(dict(segment=key,clip=tag,filename=name,role=role,
                     family='vertical_'+d,direction=d,prep=start,departure=a,arrival=b,tail_last=c,
                     start_ms=round(ms[start]),arrival_ms=round(ms[b]),last_ms=round(ms[c]),
                     travel_ms=round(t[b]-t[a]),tail_ms=round(t[c]-t[b]),
                     mp_net=robust(mp,b),v4_net=robust(tiny,b),
                     strict_pulse=strict_pulse,pulse_frame=fired[0] if fired else None,hold_frame=held[0] if held else None,
                     incomplete_end=int(c==len(t)-1),source='visual_estimate'))
    return frames,records

def save(table,rows,con):
    csvwrite(table+'.csv',rows)
    fields=[]
    for key in rows[0]:
        val=next((r[key] for r in rows if r[key] is not None),None)
        kind='TEXT' if isinstance(val,str) else 'INTEGER' if isinstance(val,(int,np.integer)) else 'REAL'
        fields.append(f'"{key}" {kind}')
    con.execute(f'create table {table} ('+','.join(fields)+')')
    con.executemany(f'insert into {table} values('+','.join('?' for _ in fields)+')',
                    [tuple(r.values()) for r in rows])

def report(rows):
    html=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>上下行程复核</title>
<style>body{font:16px/1.7 "Microsoft YaHei",sans-serif;color:#173145;background:#edf3f4;max-width:1100px;margin:auto;padding:3vw}
section,header{background:white;border-radius:15px;margin-bottom:18px;padding:2vw;overflow:auto}
table{font-variant-numeric:tabular-nums;width:100%;font-size:14px;white-space:nowrap;border-collapse:collapse}
td,th{text-align:left;border-bottom:1px solid #dce6ed;padding:8px}th{background:#f0f6f7}
a,b{color:#00776c}h1,h2,p{margin:0 0 12px}h2{font-size:20px}small{color:#54687a}
nav a{display:inline-block;padding:6px 16px;background:#e6f3ef;border-radius:7px;margin-right:8px}
.bar{width:110px;background:#edf1f4;height:8px;border-radius:4px;display:inline-block;margin-left:8px}
i{display:block;background:#28847e;height:100%;border-radius:4px}
</style><header><small>左手手势　 /　 D14–D17　 /　 离线对照</small>
<h1>行程决定首次触发，停留决定维持</h1>
<p>起手抬指只准备。完整行程只输出一次。回正结束维持，已完成的首次触发保留。交替分支只记录轨迹，不作为完整命令。</p>
<p><b>读表说明</b>　帧号从 0 起算。行程用食指和中指的平均纵向净位移除以起手掌尺度，正值向下。取起手与到达各 4 帧的中位数，窗口有效点少于 2 帧显示空缺。横条按 3 个掌尺度封顶。</p>
<p>试算使用 V4 逐帧位移，暂以同向 1 个掌尺度、至少 60 毫秒为首次触发条件，末端保持 500 毫秒后维持。手势资格、起止、方向、末端由看录像估计后提供。此处只验证时序逻辑，无法代表自动识别准确率。仅首次触发前允许不足 120 毫秒的坐标空缺，已输出后缺点立即停止。星号指片尾仍在维持姿态。</p>
<nav>''']
    html.extend(f'<a href="#D{k}">D{k}</a>' for k in TITLES)
    html.append('</nav></header>')
    for k,title in TITLES.items():
        subset=[r for r in rows if r['clip']==f'D{k}']
        html.append(f'<section id="D{k}"><h2>D{k}　{title}</h2>')
        if k==17:
            html.append('<p>两串往返中的相邻行程分别关联到上、下方向。只作误差与变形参考，表格行数不代表操作次数。</p>')
        else:
            html.append(f'<p>抽查 {len(subset)} 段，遇缺点即重置时触发 {sum(r["strict_pulse"] is not None for r in subset)} 段，保留短暂起手信息后触发 {sum(r["pulse_frame"] is not None for r in subset)} 段，其中进入维持 {sum(r["hold_frame"] is not None for r in subset)} 段。</p>')
        html.append('<table><tr><th>原片</th><th>起动 → 到达 → 尾帧</th><th>方向</th><th>MP 行程</th><th>V4 行程</th><th>末端 ms</th><th>试算</th></tr>')
        for r in subset:
            link=f"""../recordings/raw/{r['filename']}#t={max(0,r['start_ms']/1000-.25):.3f},{r['last_ms']/1000+.2:.3f}"""
            def fmt(x):return '—' if x is None else f'{x:+.2f}'
            w=min(100,abs(r['v4_net'] or 0)*100/3)
            outcome='仅存分支' if k==17 else '未触发' if r['pulse_frame'] is None else '首次' if r['hold_frame'] is None else '首次＋维持'
            html.append(f"""<tr><td><a href="{link}" target="_blank">{r['segment']} ↗</a></td>
<td>{r['departure']} → {r['arrival']} → {r['tail_last']}</td><td>{'向上' if r['direction']=='up' else '向下'}</td>
<td>{fmt(r['mp_net'])}</td><td>{fmt(r['v4_net'])}<span class="bar"><i style="width:{w:.1f}%"></i></span></td>
<td>{r['tail_ms']}{'*' if r['incomplete_end'] else ''}</td><td>{outcome}</td></tr>""")
        html.append('</table></section>')
    (OUT/'上下行程复核.html').write_text(''.join(html)+'</html>',encoding='utf-8')

def main():
    db=sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True)
    frames=[];rows=[]
    for k in TITLES:
        f,r=analyze(db,k)
        frames.extend(f);rows.extend(r)
        print(k,len(f),len(r),sum(x['pulse_frame']!=None for x in r),sum(x['hold_frame']!=None for x in r))
    db.close()
    con=sqlite3.connect(':memory:')
    save('scroll_frames',frames,con);save('scroll_segments',rows,con)
    con.execute('create unique index idx_frame on scroll_frames(clip,frame)')
    con.execute('create unique index idx_segment on scroll_segments(segment)')
    con.execute("create view motion_samples as select * from scroll_segments where role='sample'")
    con.execute("create view motion_branches as select * from scroll_segments where role='branch'")
    con.commit()
    dest=sqlite3.connect(OUT/'scroll.sqlite')
    con.backup(dest);dest.close();con.close()
    report(rows)
if __name__=='__main__':
    main()
