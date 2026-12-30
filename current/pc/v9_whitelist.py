"""Package the reviewed local references. No replay, fitting or evaluation."""
import csv
import json
from pathlib import Path

import numpy as np

from pc.v8_bank import export
from pc.v8_flow import ROOT, profile
from pc.whitelist import OUT, describe, load_model


DEST=ROOT/'Database'/'v9'/'whitelist'
INDEX=DEST/'index.json'
CALIBRATION=DEST.parent/'calibration'
ACTIVE=CALIBRATION/'active.json'
FAMILIES={'two':'双指','three':'双指','four':'整掌','whole':'整掌'}
DIRECTIONS={'左':'left','右':'right','上':'raised','下':'lowered'}


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def references(labels):
    files={}
    for base in (ROOT/'Database'/'hand_study',ROOT/'Database'/'stream_study'):
        for r in rows(base/'clips.csv'):
            tag=r.get('id',r.get('clip'))
            if tag.startswith(('L_','N_')):
                tag='C_'+tag
            files[tag]=base/'fused'/Path(r['filename']).with_suffix('.npz')
    for r in rows(OUT/'examples.csv'):
        if r['status']!='参考' or r['role']!='L' or r['label'] not in labels:
            continue
        a,b=int(r['start_ms']),int(r['end_ms'])
        with np.load(files[r['clip']]) as z:
            t=z['video_ms']
            mask=(t>=a)&(t<b)
            d,err=describe(z['xy'][mask],t[mask])
        if d is None:
            raise ValueError(f"{r['sample']} {err}")
        yield dict(sample=r['sample'],clip=r['clip'],label=r['label'],
                   start_ms=a,end_ms=b,path=d['path'],thumb=d['thumb'])


def active_bundle():
    if ACTIVE.is_file():
        version=json.loads(ACTIVE.read_text(encoding='utf8'))['version']
        folder=(CALIBRATION/version).resolve()
        if folder.parent!=CALIBRATION.resolve():
            raise ValueError('invalid calibration version')
        return folder
    return None


def active_bank(c):
    folder=active_bundle()
    if folder:
        return folder/'bank'
    return DEST/'bank' if INDEX.exists() else export(c)


def build():
    source=load_model()
    labels={family+'向'+suffix for family in FAMILIES.values() for suffix in DIRECTIONS}
    templates=[t for t in source['templates'] if t['role']=='L' and t['label'] in labels]
    enabled=sorted(set(source['enabled']) & {t['label'] for t in templates})
    # Keep the original one-vote-per-recording representatives and thresholds.
    # The full reference set is available for tracing, never counted twice.
    archive=list(references(labels))
    ids={(r['label'],r['sample']) for r in archive}
    for t in templates:
        for ref in t['source']:
            if (t['label'],ref) not in ids:
                raise ValueError(f'Untraceable reference {ref}')
    catalog={}
    for pose,family in FAMILIES.items():
        for suffix,direction in DIRECTIONS.items():
            label=family+'向'+suffix
            catalog[pose+'_'+direction]=dict(label=label,enabled=label in enabled)
    for pose in ('two','three'):
        for turn in ('cw','ccw'):
            catalog[pose+'_'+turn]=dict(enabled=False,reason='awaiting_labeled_samples')
    bank=export(profile(),folder=DEST/'bank')
    groups=json.loads((bank/'index.json').read_text(encoding='utf8'))['groups']
    counts=dict(poses=sum(v[1] for v in groups.values()),references=len(archive),
                representatives=sum(len(t['paths']) for t in templates),
                approved=sum(len(t['paths']) for t in templates if t['label'] in enabled))
    for path,data in ((DEST/'references.json',archive),
                      (INDEX,dict(templates=templates,enabled=enabled,catalog=catalog,counts=counts))):
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data,ensure_ascii=False),encoding='utf8')
        tmp.replace(path)
    print(DEST,counts,enabled)


if __name__=='__main__':
    build()
