"""Train the local V9 turn head on confirmed intervals and reproduce the paired replay."""
import argparse
import csv
import json
from pathlib import Path

from pc.v8_flow import ROOT
from pc.v9_compare import OUT, replay
from pc.v9_import_140349 import SOURCE, grade, read
from pc.v9_phase import timing_profiles
from pc.v9_stroke_audit import validate
from pc.v9_turn import TurnModel
from pc.v9_whitelist import active_bundle


RECORDING = '20261229_220648_685599'
DEST = OUT / RECORDING / 'turn-screen'
WEIGHTS = ROOT / 'Models' / 'v9' / 'turn-screen.npz'
# Only the original recording used the opposite viewpoint. Keep that CSV
# immutable and train directly on operator-view labels for all new recordings.
ORIGINAL = OUT / RECORDING / 'turn-training' / 'targets.csv'


def screen_label(label):
    return {'cw':'ccw', 'ccw':'cw'}.get(label, label)


def write_table(file, rows):
    with file.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit(rows):
    return TurnModel.fit([r['turn_vector'] for r in rows], [r['target'] for r in rows])


def audit(rows):
    # Remove the original before normalization, class balancing and mirroring.
    result = []
    for i, row in enumerate(rows):
        model = fit(rows[:i]+rows[i+1:])
        label, score, cw = model.predict(row['turn_vector'])
        result.append(dict(source=row['clip'], frame=row['frame'], target=row['target'],
                           prediction=label or 'other', rotation_score=score, cw_score=cw))
    return result


def verified(events):
    return {r['frame']: r for r in events if r['packet']=='VERIFY'}


def train(labels, weights):
    bundle = active_bundle()
    groups = [g for g in read(bundle/'intervals.json') if g['source']==SOURCE]
    with (labels or ORIGINAL).open(encoding='utf-8-sig') as f:
        annotations = list(csv.DictReader(f))
    if labels is None or labels.resolve()==ORIGINAL.resolve():
        for row in annotations:
            row['target']=screen_label(row['target'])
    key = {int(r['frame']): r for r in annotations}
    if len(key)!=len(annotations) or any(r['target'] not in ('cw','ccw','raised','lowered','') for r in annotations):
        raise ValueError('Duplicate frame or invalid direction in annotations')
    logged = [json.loads(line) for line in (OUT/(RECORDING+'.jsonl')).read_text(encoding='utf8').splitlines()]
    log = verified(r for r in logged if r.get('mode')=='assist')
    seeds = {r['sampling_seed'] for r in log.values()}
    if len(seeds)!=1 or not key.keys() <= log.keys():
        raise ValueError('Recording and labels disagree')
    seed = seeds.pop()

    def evaluate(source, model=None):
        options = dict(sampling_seed=seed, bridge_turns=True,
                       timing_profiles=timing_profiles(bundle)) if source==RECORDING else {}
        _, events = replay(OUT/source/(source+'.npz'), bundle/'bank', ['assist'],
                           collect_turns=True, turn_model=model, **options)
        validate(events)
        return events

    old = evaluate(SOURCE)
    base = evaluate(RECORDING)
    packets = {(r['packet'], r['session']):r['sample_frames'] for r in logged
               if r.get('mode')=='assist' and r['packet'] in ('FIRST','VERIFY')}
    reproduced = {(r['packet'], r['session']):r['sample_frames'] for r in base
                  if r['packet'] in ('FIRST','VERIFY')}
    if packets != reproduced:
        raise ValueError('Replay did not reproduce the recorded triplets')
    samples = []
    for g in groups:
        if g['role']!='positive' or g['pose'] not in ('two','three'):
            continue
        if g['label'] not in ('left','right','raised','lowered'):
            continue
        example = next((r for r in old if 'turn_vector' in r and g['start']<=r['frame']<=g['end']), None)
        if example:
            samples.append(dict(example, target='other'))
    for frame, row in key.items():
        event = verified(base)[frame]
        if int(row['round'])!=event['session']:
            raise ValueError('Wrong round in labels')
        if row['target'] in ('cw','ccw'):
            if 'turn_vector' not in event:
                raise ValueError(f'Missing two/three finger trajectory at {frame}')
            samples.append(dict(event, target=row['target']))
    checks = audit(samples)
    model = fit(samples)
    new = evaluate(RECORDING, model)
    regression = evaluate(SOURCE, model)
    before, after = grade(groups, old), grade(groups, regression)
    comparisons = []
    for frame, r in verified(new).items():
        if frame not in log:
            continue
        turn = r.get('turn_model', {})
        comparisons.append(dict(round=r['session'], frame=frame, target=key.get(frame,{}).get('target',''),
                                recorded=log[frame]['gesture_id'], recorded_guard=log[frame]['guard'],
                                baseline=verified(base)[frame]['gesture_id'], trained=r['gesture_id'],
                                guard=r['guard'], score=turn.get('score',''), cw_score=turn.get('cw',''),
                                frames=turn.get('frames',[]), observed=turn.get('count',0)))
        if turn.get('selected') and (r['guard']=='pass' or r['uplink']):
            raise ValueError('Rotation proposal escaped preview')
    report = dict(source=RECORDING, seed=seed, bank=bundle.name, triplets=len(packets),
                  examples=len(samples), rotation_count=sum(r['target']!='other' for r in samples),
                  leave_one_out=sum(r['target']==r['prediction'] for r in checks),
                  regression_before=before, regression_after=after)
    DEST.mkdir(exist_ok=True)
    if labels is None:
        write_table(DEST/'targets.csv',annotations)
    write_table(DEST/'loo.csv', checks)
    write_table(DEST/'comparison.csv', comparisons)
    (DEST/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, default=int), encoding='utf8')
    weights.parent.mkdir(exist_ok=True, parents=True)
    model.save(weights)
    print(weights, len(samples), 'LOO', report['leave_one_out'], 'directions', before['grouped'], after['grouped'])
    for row in comparisons:
        if row['frame'] in key or row['round'] in (41,45):
            print(row['round'], row['baseline'], row['trained'], row['guard'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--labels', type=Path, help='Operator-view labels for the same recording')
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    args = parser.parse_args()
    train(args.labels, args.weights)
