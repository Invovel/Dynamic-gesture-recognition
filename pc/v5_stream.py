"""Causal PC-only replay of the vertical whitelist. Reports events, never sends input."""
import csv,json
import numpy as np
from pc.v5_filter import OUT,Filter,load,read,valid_mean

class Stream:
    """One impulse per excursion. Release of a previous movement cannot trigger its inverse."""
    def __init__(self,engine,history=False):
        self.engine=engine
        self.history=history
        self.reset()
    def reset(self):
        self.samples=[]
        self.sign=0
        self.quiet=0
        self.extreme=None
        self.last=None

    def push(self,ts,x):
        if self.last is not None and ts<=self.last:return ''
        if not np.isfinite(x).all():
            if self.last is not None and ts-self.last>=120:self.reset()
            return ''
        if self.last is not None and ts-self.last>=120:self.reset()
        self.last=ts
        self.samples.append((ts,x))
        self.samples=self.samples[-10:]
        if self.sign:
            y=self.sign*x[1]
            self.extreme=max(self.extreme,y)
            if self.extreme-y>.45*self.scale:
                self.sign=0
                self.quiet=1
                self.samples=[(ts,x)]
            return ''
        if self.quiet:
            if len(self.samples)>=4:
                yy=[z[1] for _,z in self.samples[-5:]]
                if max(yy)-min(yy)<.22*x[2]:
                    self.quiet=0
            return ''
        if len(self.samples)<5 or ts-self.samples[-5][0]>205:return ''
        start=np.array([z for _,z in self.samples[-5:-2]])
        origin=start.mean(0)
        first,final,_=self.engine.verify(start,x[None,:])
        if not final or first!=final:return ''
        # The raised side of either gesture should resemble paired fingers.
        high=origin if final=='down' else x
        if high[4]>-.95 or high[9]>.53:return ''
        if self.history and final=='down':
            # A closing open palm can mimic down. Require paired fingers before
            # the 5-frame decision window. Never count an unobserved history.
            prior=[z for stamp,z in self.samples[:-5] if ts-stamp<=360]
            if sum(z[4]<-.95 and z[9]<.53 for z in prior)<3:return ''
        if abs(x[4]-origin[4])<.30:return ''
        self.scale=origin[2]
        self.sign=1 if final=='down' else -1
        self.extreme=x[1]*self.sign
        return final

def predict(cache,engine,guard):
    result=[]
    for clip in ['D14','D15','D16']:
        data,t=cache[clip]
        stream=Stream(engine,history=guard==2)
        previous='';last=-999.
        for i,x in enumerate(data):
            if guard:
                label=stream.push(t[i],x)
            elif i>=4:
                _,label,_=engine.verify(data[i-4:i-1],x[None,:])
            else:continue
            if not label:continue
            # Identical de-duplication in both runs.
            if label!=previous or t[i]-last>200:
                result.append(dict(clip=clip,frame=i,ms=round(float(t[i]),2),direction=label))
            previous=label;last=t[i]
    return result

def score(events,main,cache):
    remaining={r[1]:r for r in main}
    stats=dict(reference=len(remaining),hits=0,extras=0,before=0,in70=0,return_extra=0)
    for r in events:
        i=r['frame'];tag=r['clip']
        r.update(match='',delay='',kind='outside')
        for clip,key,d,_,a,b,c in main:
            if tag!=clip:continue
            t=cache[tag][1]
            if a<=i and t[i]<=t[b]+20:
                r['kind']='wrong_or_duplicate'
                if key in remaining and r['direction']==d:
                    r.update(match=key,delay=round(float(t[i]-t[a]),2),kind='hit')
                    stats['hits']+=1
                    stats['before']+=int(i<b)
                    stats['in70']+=int(t[i]-t[a]<=70)
                    del remaining[key]
                break
            if c<=i<=c+9:
                r['kind']='return'
                stats['return_extra']+=1
                break
        if not r['match']:stats['extras']+=1
    stats['missed']=list(remaining)
    return stats

def run():
    stats={};log=[]
    for model in ['s10','s9','s14','p10']:
        cache=load(model)
        bank=json.loads((OUT/(model+'_bank.json')).read_text())['records']
        for bonus in (False,True):
            engine=Filter(bank,bonus)
            for guard in (0,1,2):
                events=predict(cache,engine,guard)
                main=[r for r in read()[0] if r[3]=='sample']
                key=f'{model}_{int(bonus)}_{int(guard)}'
                stats[key]=score(events,main,cache)
                log.extend([dict(run=key,**r) for r in events])
                if model=='s10':print(key,stats[key])
    (OUT/'continuous.json').write_text(json.dumps(stats,indent=2))
    with open(OUT/'continuous.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=log[0])
        w.writeheader();w.writerows(log)
if __name__=='__main__':run()
