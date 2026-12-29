"""Read-only offline comparison of reference transitions, with no intent assignment."""
import base64
import sqlite3
from collections import defaultdict
import cv2 as cv
import numpy as np
from pc.hold_study import OUT, csvwrite

def collect(db):
    rows = []
    for clip, filename in db.execute("select clip,filename from clips order by clip"):
        poses = list(db.execute("select start_frame,end_frame,pose,axis from poses "
                                "where clip=? and span_ms>=150 order by start_frame", (clip,)))
        frames = list(db.execute("select frame,video_ms,student_pose,cx,cy from frames "
                                 "where clip=? order by frame", (clip,)))
        assert all(i == f[0] for i,f in enumerate(frames))
        for (a,b,p,x),(c,e,q,y) in zip(poses,poses[1:]):
            if (p,x) != ('pair','上') or c-b>6 or min(b-a,e-c)<4:
                continue
            if q!='fist' and (q,y)!=('pair','下'):
                continue
            def count(i,j,label):
                return sum(f[2]==label for f in frames[i:j+1])
            rows.append(dict(clip=clip, filename=filename, start=a, before=b, turn=(b+c)//2,
                             after=c, mid=(c+e)//2, end=e, start_ms=frames[a][1],
                             after_ms=frames[c][1], end_ms=frames[e][1],
                             reference='双指朝下' if q=='pair' else '握拳',
                             v4_before_pair=count(b-4,b,'pair'), v4_first_fist=count(c,c+4,'fist'),
                             v4_last_fist=count(e-4,e,'fist'), v4_fist=count(c,e,'fist'),
                             n=e-c+1, intention='待核'))
    return rows

def thumbnails(db, rows):
    # Same crop across all phases to preserve real displacement.
    out={}
    for clip in sorted({r['clip'] for r in rows}):
        group=[r for r in rows if r['clip']==clip]
        tasks=defaultdict(list)
        for r in group:
            b,c=r['before'],r['after']
            coords=list(db.execute('select cx,cy from frames where clip=? and frame between ? and ? '
                                   'and cx is not null',(clip,b-4,r['end'])))
            x,y=np.rint(np.median(coords,axis=0)).astype(int)
            x=int(np.clip(x-123,0,554))
            y=int(np.clip(y-178,0,170))
            for i in [b-4,b,r['turn'],c+2,r['mid'],r['end']]:
                tasks[i].append((c,x,y))
        cap=cv.VideoCapture(str(OUT.parent/'recordings/raw'/group[0]['filename']))
        try:
            for i in range(max(tasks)+1):
                if not cap.grab():raise ValueError((clip,i))
                if i not in tasks:continue
                ok,im=cap.retrieve()
                if not ok:raise ValueError((clip,i))
                im=cv.flip(cv.resize(im,(800,450),interpolation=cv.INTER_AREA),1)
                for c,x,y in tasks[i]:
                    ok,data=cv.imencode('.jpg',im[y:y+280,x:x+246],[cv.IMWRITE_JPEG_QUALITY,86])
                    if not ok:raise ValueError((clip,i))
                    out[clip,c,i]=base64.b64encode(data).decode()
        finally:
            cap.release()
    return out

def main():
    db=sqlite3.connect((OUT/'hold.sqlite').as_uri()+'?mode=ro',uri=True)
    rows=collect(db)
    images=thumbnails(db,rows)
    csvwrite('transitions.csv',rows)
    n,holds=db.execute('select (select count(*) from frames),sum(hold_candidate) from poses').fetchone()
    db.close()
    html=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>下滚与握拳 · 片段对照</title>
<style>body{font:16px/1.65 "Microsoft YaHei",sans-serif;color:#14313d;background:#eff3f4;margin:0 auto;max-width:1080px;padding:3vw}
section,header{background:white;padding:2vw;border-radius:14px;margin-bottom:18px}
a{color:#046e74}h1,h2,p,figure{margin:0 0 10px}h1{font-size:clamp(22px,4vw,34px)}
h2{font-size:19px}small,figcaption{font-size:14px;color:#47616b}
.grid{display:grid;grid-template-columns:repeat(6,1fr);gap:5px}img{width:100%;display:block;border-radius:5px}
figcaption{text-align:center}b{color:#006c64}section{scroll-margin:12px}
@media(max-width:680px){.grid{grid-template-columns:repeat(3,1fr)}section,header{padding:14px}}
</style><header><small>左手手势　 /　 D06–D13　 /　 离线复核</small><h1>两指下弯，还是握拳停止？</h1>''',
    f'<p>{n:,} 帧中找到 {holds} 个双指稳定区间候选，另筛出 {len(rows)} 处可对照的转变。两种统计可能重叠，都不代表实际指令次数。</p>',
    '<p><b>先看前两组。</b> D08 两指弯下后仍露出指尖，D09 收成拳。再看 D12，手指仍有伸出，参考标签也会出错。建议仅试改下滚的末端，保留两指轮廓，手腕带动向下。握拳沿用原动作。</p>',
    '<p>筛选相邻的稳定类别段，至少 150 毫秒，前段主朝向为双指向上，后段为双指向下或握拳，边界帧号相差不超过 6。参考类别来自 MediaPipe 几何规则。V4 为二维点位规则。下方按完整后段计数，未判定真实意图。短过渡可能与相邻帧重合。</p>']
    for label in ['双指朝下','握拳']:
        sub=[r for r in rows if r['reference']==label]
        html.append(f'<div>参考为{label}的 {len(sub)} 段中，V4 全段均判握拳的有 <b>{sum(r["n"]==r["v4_fist"] for r in sub)} 段</b>。</div>')
    html.append('<p><small>原片链接需要保留本地目录结构。快照已镜像，帧号从 0 起算。每组使用固定裁剪范围。</small></p></header>')
    priority=[('D08',163),('D09',194),('D12',298)]
    for r in sorted(rows,key=lambda r: priority.index((r['clip'],r['after'])) if (r['clip'],r['after']) in priority else 3):
        clip,c=r['clip'],r['after']
        start=max(0,r['start_ms']/1000-.15)
        end=r['end_ms']/1000+.25
        html.append(f"""<section><h2>{clip}　{r['after_ms']/1000:.2f} 秒　·　参考为{r['reference']}</h2>
        <p>转变前 5 帧中有 {r['v4_before_pair']} 帧判双指。后段第 {c}–{r['end']} 帧，V4 判握拳 <b>{r['v4_fist']} / {r['n']}</b> 帧。</p><div class="grid">""")
        for title,i in zip(['起手','变化前','交界','变化后','后段中部','末帧'],
                           [r['before']-4,r['before'],r['turn'],c+2,r['mid'],r['end']]):
            html.append(f'<figure><img alt="{clip} {i}" src="data:image/jpeg;base64,{images[clip,c,i]}"><figcaption>{title} · {i}</figcaption></figure>')
        html.append(f"""</div><a href="../recordings/raw/{r['filename']}#t={start:.3f},{end:.3f}" target="_blank">查看原片片段 ↗</a></section>""")
    (OUT/'动作对照.html').write_text(''.join(html)+'</html>',encoding='utf-8')
    print(len(rows),n,holds)
if __name__=='__main__':
    main()
