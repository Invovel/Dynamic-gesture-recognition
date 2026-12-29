"""Run from the project root with python -m pc.v7_audit."""
import csv
import json
import sqlite3
from pathlib import Path
import numpy as np
from pc.v7_replay import load, run, targets, CLIPS, OUT, DEST, SPANS, POSES, fit_bank
from pc.palm_replay import replay, grade


def trace_to_file(out,data,trace):
    print(len(trace),file=out)
    for label in POSES:
        print(int(label in data[0]),*data[0].get(label,[0]*16),file=out)
    for i,ms,op,cl,d,mode,pkt,ans in trace:
        print(i,round(ms),float(op),float(cl),d,['','wake','verify','stop','cancel'].index(mode),
              POSES.index(ans) if ans else -1,*(pkt or []),file=out)


def compare(k,result):
    starts,events,cancels,keys,t = result
    used = set()
    for a,b in SPANS[k]['open']:
        opts = [(abs(w['first']-a),j) for j,w in enumerate(starts)
                if j not in used and a-6<=w['first']<=b]
        if opts:
            used.add(min(opts)[1])
    check = []
    matched = set()
    for a,b,label in targets(k):
        hit = next((j for j,(i,p) in enumerate(events)
                    if j not in matched and p==label and a-4<=i<=b+2),None)
        if hit is not None:
            matched.add(hit)
        def near(w):
            i = w['second']
            return i is not None and a-4<=i<=b+2
        w = next((w for w in starts if near(w)),{})
        check.append(dict(clip=k,start=a,end=b,label=label,frame=w.get('second'),
                          emitted=w.get('answer',''),top=w.get('top',''),hit=int(hit is not None)))
    fists = []
    for a,b in SPANS[k].get('closed',[]):
        i = next((i for i in cancels if a-2<=i<=b),None)
        fists.append(dict(clip=k,start=a,end=b,frame=i,delay=round(float(t[i]-t[a])) if i is not None else None))
    stats = dict(palms=len(used),extra=len(starts)-len(used),hits=len(matched),other=len(events)-len(matched),
                 cancel=sum(row['frame'] is not None for row in fists),
                 outside=sum(not any(a-2<=i<=b for a,b in SPANS[k].get('closed',[])) for i in cancels),
                 keys=len(set(keys)),second=sum(w['second'] is not None for w in starts))
    return stats,check,fists


def audit():
    dest = Path('build')
    dest.mkdir(exist_ok=True)
    windows, checks, fists, scores = [],[],[],[]
    with (dest/'v7_trace.txt').open('w',encoding='ascii') as f:
        for k in CLIPS:
            data = load(k)
            for tag,delay,aux in [('V6',2,False),('V7+2',2,True),('V7+7',7,True),('V7+8',8,True),
                                  ('V7+9',9,True),('V7+10',10,True),('V7+11',11,True),
                                  ('V7-base',None,False),('V7',None,True)]:
                trace = [] if tag=='V7' else None
                result = replay(k,'enhanced3','single2') if tag=='V6' else run(data,delay,aux,trace)
                stats,rows,closed = compare(k,result)
                scores.append(dict(clip=k,mode=tag,**stats))
                if tag=='V6':
                    baseline = grade(k,'enhanced3','single2')[0]
                    assert all(stats[key]==baseline[key] for key in ('extra','hits','other','cancel','keys'))
                if tag!='V7':
                    continue
                trace_to_file(f,data,trace)
                checks.extend(rows)
                fists.extend(closed)
                t = result[-1]
                for w in result[0]:
                    a,b,c = w['first'],w['confirm'],w['second']
                    def elapsed(i,j):
                        return round(float(t[j]-t[i]),1) if j is not None else None
                    windows.append(dict(clip=k,first=a,confirm=b,depart=w.get('depart'),second=c,
                                        confirmation=elapsed(a,b),pause=elapsed(b,c),
                                        wait=elapsed(w.get('depart'),c),total=elapsed(a,c),
                                        top=w.get('top',''),score=w.get('score'),answer=w.get('answer',''),
                                        status=w.get('exit','sample' if c is not None else 'end')))
    for name,rows in [('windows',windows),('actions',checks),('fists',fists),('scores',scores)]:
        with (DEST/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as output:
            writer = csv.DictWriter(output,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with np.load(OUT/'fold_0.npz') as z:
        (DEST/'stack_bank.json').write_text(json.dumps(fit_bank(z,0),indent=2),encoding='utf8')
    totals = {mode:{key:sum(row[key] for row in scores if row['mode']==mode)
                    for key in list(scores[0])[2:]} for mode in dict.fromkeys(r['mode'] for r in scores)}
    timing = {key:np.round(np.percentile([w[key] for w in windows if w[key]!=None],[0,50,95,100]),1).tolist()
              for key in ['confirmation','pause','wait','total']}
    print(totals,timing,fists)
    print([r for r in checks if not r['hit']])
    print('hits by pose',[(p,sum(r['hit'] for r in checks if r['label']==p),sum(r['label']==p for r in checks)) for p in POSES])
    return totals,timing,windows,checks,fists


if __name__=='__main__':
    audit()
