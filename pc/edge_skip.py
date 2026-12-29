from pathlib import Path
import csv, json, sqlite3, numpy as np
from pc.edge_stages import OUT,ROOT,feat,predict,dictionary
from pc.gesture_session import Sampler
def run():
    bank=dictionary()
    with np.load(OUT/'s04_dense.npz') as z: raw=dict(z)
    data={c:feat(raw[c][1]) for c in raw if not c.endswith('_t')}
    con=sqlite3.connect((ROOT/'Database/whitelist/gestures.sqlite').as_uri()+'?mode=ro',uri=True)
    result=[]
    for key,c,a,b,role,target in con.execute("select event,clip,start_ms,end_ms,role,original from playback order by clip,start_ms"):
        if role!='L':continue
        times=raw[c+'_t'];ix=np.flatnonzero((times.round()>=a)&(times.round()<b))
        f,s=data[c];tick=Sampler();calls=[];candidate='';verified=''
        for k,i in enumerate(ix):
            # Conditional scenario only: presence constant, no observed IR. Do not tell the sampler the last frame.
            if not tick.ask(int(round(times[i])),True,early=bool(candidate)):continue
            calls.append(i)
            if k>=2 and not candidate:
                candidate=predict(f,s,ix[0],i,bank)
            if k>=6 and not verified:verified=predict(f,s,ix[0],i,bank)
        result.append(dict(event=key,frames=len(ix),calls=len(calls),candidate=candidate,review=verified,original=target))
    con.close()
    with (OUT/'skip_simulation.csv').open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    print('conditional stable IR only, presegmented',len(result),sum(x['calls'] for x in result),sum(x['frames'] for x in result),sum(bool(x['review']) for x in result),sum(x['review']==x['original'] for x in result))
if __name__=='__main__':run()
