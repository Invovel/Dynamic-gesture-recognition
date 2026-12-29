"""Build a compact, bounded working set at export time. No scans during verification."""
import json
from pathlib import Path
import numpy as np
from pc.v8_flow import features,select,ROOT
from pc.v6_reference import CLIPS,SPANS

DEST=ROOT/'Database'/'v8'


def export(c,exclude=None,*,folder=None,spans=SPANS,confirmed_left=False):
    if folder is None:
        folder=DEST/('bank' if exclude is None else f'without_D{exclude}')
    folder.mkdir(parents=True,exist_ok=True)
    keys=list(c['weights'])
    groups={}
    for name,rule in c['gestures'].items():
        if not rule.get('enabled',True):continue
        rows=[[v[key] for key in keys] for v in c['personal'].get(name,[])]
        if rule.get('builtin',True):
            for k in CLIPS:
                if k==exclude:continue
                with np.load(DEST/f'D{k}.npz') as z:
                    points=z['points']
                    if confirmed_left:
                        points[z['side']<.75]=np.nan
                for a,b in spans[k].get(name,[]):
                    block=[]
                    for raw in points[a:b+1]:
                        p=select(raw)
                        if p is not None:
                            f=features(p)
                            block.append([f[key] for key in keys])
                    if block:rows.append(np.median(block,axis=0))
        if rows:groups[name]=np.asarray(rows,dtype='<f4')
    index=dict(keys=keys,excluded=exclude,groups={})
    stride=len(keys)*4
    quota=c['cache_bytes']//stride//max(1,len(groups))
    if quota<1:raise ValueError('insufficient template cache')
    with (folder/'poses.bin').open('wb') as out:
        for name,rows in groups.items():
            if not np.isfinite(rows).all():raise ValueError(name)
            # Stratify on disk so the first contiguous block fits even for a large archive.
            active=np.linspace(0,len(rows)-1,min(len(rows),quota),dtype=int)
            index['groups'][name]=[out.tell(),len(active),len(rows)]
            rows[active].tofile(out)
            np.delete(rows,active,axis=0).tofile(out)
    (folder/'index.json').write_text(json.dumps(index,ensure_ascii=False),encoding='utf8')
    return folder


class Bank:
    def __init__(self,c,folder):
        self.c=c
        self.folder=Path(folder)
        self.index=json.loads((self.folder/'index.json').read_text(encoding='utf8'))
        self.keys=self.index['keys']
        if self.keys!=list(c['weights']):raise ValueError('rebuild index')
        self.weights=np.array(list(c['weights'].values()),np.float32)
        self.rows={}
        self.ready=False
        self.bytes=0

    def prefetch(self,anchor):
        if self.ready or not self.c['use_templates']:return
        rows={}
        total=0
        with (self.folder/'poses.bin').open('rb') as f:
            for name,(offset,n,full) in self.index['groups'].items():
                if name not in self.c['gestures'] or not 0<n<=full:raise ValueError(name)
                count=n*len(self.keys)
                total+=4*count
                if total>self.c['cache_bytes']:raise ValueError('rebuild with smaller cache')
                f.seek(offset)
                rows[name]=np.fromfile(f,dtype='<f4',count=count).reshape(n,len(self.keys))
                if not np.isfinite(rows[name]).all():raise ValueError('invalid template')
        self.rows,self.bytes,self.ready=rows,total,True

    def distances(self,f):
        q=np.array([f[k] for k in self.keys],np.float32)
        def nearest(rows):
            best=float('inf')
            for i in range(0,len(rows),64):
                delta=rows[i:i+64]-q
                best=min(best,float(((delta*delta)@self.weights).min()))
            return best**.5
        return {name:nearest(rows) for name,rows in self.rows.items()}
