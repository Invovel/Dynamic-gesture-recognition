"""Development replay only. Never issues commands or substitutes poses for confirmed intent."""
import csv,json
from time import perf_counter
import numpy as np
from pc.v8_bank import Bank,DEST,export
from pc.v8_flow import Camera,Receiver,profile,select,unpack,hints,VERIFY,EXTRA,START,CANCEL,MAX_WAIT,timing
from pc.v6_reference import CLIPS,SPANS
from pc.v7_replay import targets


def run(k,c,folder):
    bank=Bank(c,folder)
    assert bank.index['excluded']==k
    cam,receiver=Camera(c),Receiver(c,bank)
    rows=[]
    with np.load(DEST/f'D{k}.npz') as z:
        times,side,points,cost=[z[key] for key in ('ms','side','points','cost')]
    available=0
    request_at=0
    for i,(ms,s,p,ct) in enumerate(zip(times,side,points,cost)):
        t=perf_counter()
        data=cam.push(i,ms,s,select(p,monitor=True))
        local=(perf_counter()-t)*1000
        available=max(available,ms)+ct+local
        if not data:continue
        kind,session,_,stamp,_,obs=unpack(data)
        # Conservative loopback: feedback must reach A before an EXTRA can be used.
        if kind==EXTRA and stamp<request_at:
            cam.request(True)
            continue
        now=available+c['link_ms']
        start=perf_counter()
        result=receiver.push(data,now)
        review=(perf_counter()-start)*1000
        ack=now+review+c['host_ms']
        if kind==VERIFY:
            verify=stamp
            request_at=now+review+c['link_ms']
            cam.request(result.status=='fallback')
        prediction=result.prediction
        status=result.status
        if prediction and ack>receiver.deadline:
            status='expired'
            prediction=''
        rows.append(dict(clip=k,session=session,frame=i,stamp=round(stamp,3),
            kind=['','start','first','verify','extra','lost','cancel'][kind],
            size=len(data),hints='|'.join(hints(data,c)),labels='|'.join(result.labels),
            status=status,prediction=prediction,binding=result.binding if prediction else '',
            camera_ms=round(ct+local,3),review_ms=round(review,3),sim_ack=round(ack,3) if prediction else '',
            after_verify_ms=round(ack-verify,3) if prediction else '',cache=bank.bytes))
    return rows,times,cost


def grade(k,rows,times):
    used=set()
    scores=[]
    for a,b,label in targets(k):
        chosen=next((r for r in rows if r['prediction']==label and a-4<=r['frame']<=b+2
                     and r['frame'] not in used),None)
        record=dict(clip=k,begin=a,end=b,label=label,frame='',stage='miss',relative_to_onset_ms='',proxy='')
        if chosen:
            used.add(chosen['frame'])
            record.update(frame=chosen['frame'],stage=chosen['kind'],
                relative_to_onset_ms=round(chosen['sim_ack']-times[a],2),
                proxy=timing(times[a],chosen['sim_ack']))
        scores.append(record)
    return scores,sum(bool(r['prediction']) and r['frame'] not in used for r in rows)


def save(path,rows):
    if not rows:return
    with path.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def report():
    base=profile()
    live=export(base)
    folders={k:export(base,k) for k in CLIPS}
    summary={}
    for mode,strict,templates,name in [('sample',True,True,'sample'),('signal',True,True,'signal'),
            ('signal',False,False,'rules'),('signal',False,True,'assisted')]:
        c=dict(base,mode=mode,require_template=strict,use_templates=templates)
        scores,events,costs=[],[],[]
        extras=0
        for k in CLIPS:
            rows,times,cost=run(k,c,folders[k])
            result,other=grade(k,rows,times)
            events.extend(rows)
            scores.extend(result)
            extras+=other
            costs.extend(cost)
        save(DEST/f'{name}_events.csv',events)
        save(DEST/f'{name}_targets.csv',scores)
        replies=[r['after_verify_ms'] for r in events if r['prediction']]
        hits=sum(s['stage']!='miss' for s in scores)
        stats=dict(targets=len(scores),first_two=sum(s['stage']=='verify' for s in scores),
            requests=sum(r['status']=='fallback' for r in events),hits=hits,extra_outputs=extras,
            starts=sum(r['kind']=='start' for r in events),geometry=sum(r['status']=='geometry' for r in events),
            expired=sum(r['status'] in ('no_budget','expired') for r in events),
            packets=len(events),bytes=sum(r['size'] for r in events),frames=len(costs),
            median_camera_pc_ms=round(float(np.median(costs)),3),
            sim_verify_to_ack_ms_p50_p95_max=np.percentile(replies,[50,95,100]).round(2).tolist() if replies else [],
            proxy_onset={key:sum(s['proxy']==key for s in scores) for key in ('early','ideal','limit','expired')},
            misses=[(s['clip'],s['label'],s['begin']) for s in scores if s['stage']=='miss'])
        if name=='signal':
            audit=[dict(expected=r['label'],prediction=r['label'] if r['stage']!='miss' else '',
                        stage=3 if r['stage']=='extra' else 2) for r in scores]
            audit.extend(dict(expected='',prediction='unmatched') for _ in range(extras))
        summary[name]=stats
        print(name,stats)
    summary['bank_bytes']=sum((live/file).stat().st_size for file in ['index.json','poses.bin'])
    summary['cache_payload_bytes']=sum(
        v[1]*len(base['weights'])*4 for v in Bank(base,live).index['groups'].values())
    from pc.v8_accept import assess
    # No synchronized hardware ACKs or truth in the development corpus.
    summary['acceptance']=assess(audit)
    summary['qualified']=summary['acceptance']['meets_limit']
    summary['missing']=['independent intent labels','physical completion','host ACK','device RAM and latency']
    (DEST/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')


if __name__=='__main__':report()
