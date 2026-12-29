"""Structural checks for the reviewed batch. No camera, inference or network."""
import csv
import json
import numpy as np
from pc.distill import BASE,OUT,RAW,FUSED,key,CORE,TIPS

def read(name):
    with (OUT/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def main():
    rows=read('clips.csv')
    clips={r['id']:r for r in rows}
    assert len(rows)==len(clips)==47
    phases=read('phases.csv')
    parts={r['segment']:r for r in phases}
    assert len(parts)==len(phases)
    for p in phases:
        assert p['id'] in clips and 0<=int(p['start_ms'])<int(p['end_ms'])<=15000
        if p['similar']:
            q=parts[p['similar']]
            assert q['id']!=p['id'] and q['phase']==p['phase'] and q['hand']==p['hand']
            assert q['status']==p['status']=='可用候选'
    with np.load(OUT/'consensus_14plus1.npz',allow_pickle=False) as ds:
        x=ds['xy_mirror']
        original=ds['xy_original']
        assert np.allclose(x[...,0],1-original[...,0],equal_nan=True,atol=1e-6)
        assert np.allclose(x[...,1],original[...,1],equal_nan=True)
        assert np.array_equal(ds['valid'],np.isfinite(x).all(-1))
        assert np.allclose(x[:,:,14],x[:,:,list(BASE)].mean(2),equal_nan=True,atol=1e-6)
        assert np.isin(ds['source_mask'],[0,3,5,6,7]).all()
        assert np.array_equal(ds['source_mask']>0,ds['valid'][:,:,:14])
        for code,c in clips.items():
            path=RAW/c['filename']
            assert path.exists() and key(path.stem)==code
            role={'双手':[0,1],'左手':[0],'右手':[1]}[c['hand']]
            a=ds['clip']==code
            assert a.sum()==int(c['usable'])
            assert ds['valid'][a][:,role][:,:,CORE].all()
            assert np.array_equal(ds['strict'][a],(ds['source_mask'][a][:,role][:,:,TIPS]==7).all((1,2)))
            with np.load(FUSED/(path.stem+'.npz')) as raw:
                t=json.loads(path.with_suffix('.timing.json').read_text())
                assert np.array_equal(raw['frame'],np.arange(0,len(t),3))
                assert np.allclose(raw['capture_ms'],t[::3])
                assert np.all(np.diff(raw['capture_ms'])>0)
    assert len(read('flip_check.csv'))==14
    checks={p['segment']:p for p in read('thumb_review.csv')}
    assert set(checks)=={p['segment'] for p in phases
        if p['status']=='可用候选' and p['group'] in ('掌移','双指摆动')}
    shortlist=read('direction_shortlist.csv')
    assert {p['segment'] for p in shortlist}=={k for k,r in checks.items() if r['priority']=='1'}
    for row in checks.values():
        p=parts[row['segment']]
        assert all(p[k]==row[k] for k in ['phase','start_ms','end_ms','thumb'])
        clear=len({row['q25'],row['q50'],row['q75']})==1 and row['q50']!='待核'
        assert (row['priority']=='1')==(clear and not row['transition'])
    assert sum(int(r['usable_frames']) for r in shortlist)==260
    assert sum(int(r['strict_frames']) for r in shortlist)==131
    print('Verified clip, phase, timing, source-mask, coordinate and palm invariants.')
if __name__=='__main__':main()
