"""Held-out, causal wake and recheck replay. No manual boundaries in either board's inputs."""
import csv,json,sqlite3
import numpy as np
from pc.palm_trigger import Palm,Review,fit_bank,pack,POSES
from pc.v6_reference import CLIPS,SPANS,OUT,DB

def replay(k,marker,mode):
    with np.load(OUT/f'{marker.rstrip("3")}_{k}.npz') as m:
        probs=m['scores'][m['clip']==k]
    with np.load(OUT/f'fold_{k}.npz') as fold:
        bank=fit_bank(fold,k)
        xy=fold['xy'][fold['clip']==k]
        scores=fold['scores'][fold['clip']==k]
    t=np.load(OUT/f'D{k}_time.npy')
    gate=Palm(3 if marker.endswith('3') else 2)
    single=mode.startswith('single')
    wait=int(mode[-1]) if mode[-1].isdigit() else 0
    board=Review(bank,mode!='free',single)
    starts=[];events=[];keys=[];cancels=[];win=None;due=None
    for i,(now,(_,op,cl)) in enumerate(zip(t,probs)):
        event=gate.push(i,now,op,cl)
        phase=0
        if event=='cancel':
            phase=3
            if not cancels or i-cancels[-1]>3:cancels.append(i)
            win=None
        elif mode=='free':
            phase=2
        elif event=='wake':
            due=None
            win=dict(first=gate.first,confirm=i,second=None)
            starts.append(win)
            for h in range(gate.first,i):
                keys.append(h)
                if board.seq<h:
                    board.push(pack(h,t[h],xy[h],scores[h],probs[h,1],probs[h,2],4))
            phase=1
        elif win is not None and mode=='armed':
            if i>win['confirm']:phase=2
        elif win is not None:
            if win['second'] is None:
                if event=='third':
                    keys.append(i)
                    board.push(pack(i,now,xy[i],scores[i],op,cl,4))
                elif mode=='fixed':
                    if now-t[win['first']]>=100 and i-win['first']>=3:win['second']=i
                else:
                    if event=='verify':due=i+wait
                    if due==i:win['second']=i
            if win['second'] is not None:
                if i-win['second']<(1 if single else 10 if mode=='burst' else 2):phase=2
                else:win=None
        if phase:
            if phase!=3:keys.append(i)
            packet=pack(i,now,xy[i],scores[i],op,cl,phase)
            answer=board.push(packet)
            if answer not in ('','armed','cancel'):
                events.append((i,answer))
                if mode!='free':win=None
            elif answer=='cancel' and (not cancels or i-cancels[-1]>3):cancels.append(i)
    return starts,events,cancels,keys,t

def grade(k,marker,mode):
    starts,events,cancels,keys,t=replay(k,marker,mode)
    def stamp(i):
        return None if i is None else round(float(t[i]),1)
    open_spans=SPANS[k]['open']
    used=set();matched=0;early=0;late=0;inmotion=0;no_second=0;rows=[]
    for j,(a,b) in enumerate(open_spans):
        # Onset margin for coarse visual annotation; one-to-one matching.
        choices=[(abs(w['first']-a),n,w) for n,w in enumerate(starts) if n not in used and a-6<=w['first']<=b]
        first=second=None
        if choices:
            _,n,w=min(choices)
            used.add(n)
            matched+=1
            first=w['first'];second=w['second']
        state='miss' if first is None else 'no_second'
        if second is not None:
            if second<=b:early+=1;state='open'
            elif second<=b+6:inmotion+=1;state='departure'
            else:late+=1;state='late'
        elif first is not None:no_second+=1
        rows.append(dict(clip=k,model=marker,mode=mode,ordinal=j+1,a=a,b=b,first=first,second=second,
                         t0=stamp(first),t2=stamp(second),status=state,
                         offset_ms=round(float(t[second]-t[b]),1) if second is not None else None))
    closed=SPANS[k].get('closed',[])
    cancel_hits=sum(any(a-2<=i<=b for i in cancels) for a,b in closed)
    # Visible gesture candidates only. D18 brief flexion is one group.
    targets=[]
    for p in ('raised','lowered','right','left','back','thumb','middle'):
        for a,b in SPANS[k].get(p,[]):
            if k==18 and a==197:continue
            if k==18 and a==219:a=197
            if k==21 and a==411:continue  # no fresh palm after the fist
            targets.append((a,b,p))
    matched_actions=set()
    records=[]
    for i,label in events:
        hit=next((a for a,b,p in targets if p==label and a-4<=i<=b+2 and a not in matched_actions),None)
        if hit is not None:matched_actions.add(hit)
        records.append(dict(clip=k,model=marker,mode=mode,frame=i,pose=label,match=hit))
    return dict(clip=k,model=marker,mode=mode,palms=len(open_spans),matched=matched,extra=len(starts)-matched,
                early=early,departure=inmotion,late=late,no_second=no_second,closed=len(closed),cancel=cancel_hits,
                keys=len(set(keys)),visible=len(targets),hits=len(matched_actions),other=len(events)-len(matched_actions)),rows,records

def write(name,data):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=data[0]);writer.writeheader();writer.writerows(data)
def run():
    stats=[];windows=[];events=[]
    for marker in ['marker','enhanced','enhanced3']:
        for mode in ['free','armed','fixed','adaptive','burst']+[p+str(n) for p in ('single','double') for n in range(1,7)]:
            group=[]
            for k in CLIPS:
                s,w,e=grade(k,marker,mode)
                group.append(s)
                if mode!='free':windows.extend(w)
                events.extend(e)
            stats.extend(group)
            print(marker,mode,*[sum(s[key] for s in group) for key in list(s)[3:]])
    write('scores.csv',stats);write('windows.csv',windows);write('events.csv',events)
    with np.load(OUT/'fold_0.npz') as f:
        bank=fit_bank(f,0)
    (OUT/'stack_bank.json').write_text(json.dumps(bank,indent=2))
if __name__=='__main__':run()
