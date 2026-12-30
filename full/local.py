"""Inventory existing V9 points and annotations without changing the original project."""
import argparse
from ast import literal_eval
from collections import Counter
import csv
import json
from pathlib import Path
import sqlite3
from zipfile import BadZipFile

import numpy as np

from pc.v9_early import LABELS
from pc.v9_turn_train import RECORDING
from .data import observations
from .recordings import read_stream


def intervals(v9):
    active = v9/'calibration'/'active.json'
    if not active.is_file():
        return []
    version = json.loads(active.read_text(encoding='utf8'))['version']
    bundle = (active.parent/version).resolve()
    if bundle.parent != active.parent.resolve():
        raise ValueError('Invalid active calibration path')
    source = bundle/'intervals.json'
    return json.loads(source.read_text(encoding='utf8')) if source.is_file() else []


def annotations(source, folder, groups, events):
    """Do not turn machine votes, unconfirmed trials or mirrored labels into truth."""
    for group in groups:
        if group['source'] != source:
            continue
        if group['role'] == 'negative':
            label = 'other'
        elif group['role'] == 'positive' and group['label'] in LABELS:
            label = group['label']
        else:
            continue
        yield group['start'], group['end'], label, 'reviewed'
    # The old turn-training file uses reversed labels. Only read the converted CSV.
    targets = folder/'turn-screen'/'targets.csv'
    if source == RECORDING and targets.is_file():
        starts = {e['session']: e['frame'] for e in events
                  if e['packet'] == 'START' and e.get('mode') == 'assist'}
        with targets.open(encoding='utf-8-sig', newline='') as stream:
            for rec in csv.DictReader(stream):
                if rec['target'] in LABELS and int(rec['round']) in starts:
                    yield starts[int(rec['round'])], int(rec['frame']), rec['target'], 'turn-screen'
    pending = None
    for e in events:
        if e['packet'] == 'TRIAL':
            pending = e
        elif e['packet'] == 'SCORE':
            if pending and pending['expected'] == e['expected']:
                yield pending['frame'], e['frame'], e['expected'], 'prompt-only'
            pending = None


def exported_events(folder):
    """Read V9 export metadata if the original database and JSON log are absent."""
    path = folder/'events.csv'
    if not path.is_file():
        return
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row['packet'] not in ('START', 'TRIAL', 'SCORE'):
                continue
            row['frame'] = int(row['frame'])
            if row['packet'] == 'START':
                row['session'] = int(row['session'])
            if row['packet'] == 'SCORE' and row.get('answers'):
                # csv.DictWriter stores per-lane lists as Python literals.
                row['answers'] = literal_eval(row['answers'])
            yield row


def prompt_scores(events):
    """Score the recorded primary lane against prompts, separately from human labels."""
    counts = Counter()
    for e in events:
        if e['packet'] != 'SCORE' or not e.get('answers'):
            continue
        expected, answers = e['expected'], e['answers'][-1]
        if not isinstance(answers, list) or not all(isinstance(a, str) for a in answers):
            raise ValueError('Bad trial answers')
        counts['trials'] += 1
        if answers == ([] if expected == 'none' else [expected]):
            counts['exact'] += 1
        elif expected == 'none':
            counts['false_activation'] += 1
        elif not answers:
            counts['miss'] += 1
        elif len(answers) > 1:
            counts['multiple'] += 1
        else:
            counts[f"{expected}->{answers[0]}"] += 1
    return counts


def inspect(root, dest):
    v9 = root/'Database'/'v9'
    clips = v9/'comparison'
    if not clips.is_dir():
        raise FileNotFoundError(f'No V9 comparison data under {root}')
    groups = intervals(v9)
    # Prefer a finished point archive over its exported copy.
    streams = {p.stem: p for p in clips.glob('*/*.npz') if p.parent.name == p.stem}
    streams.update({p.stem: p for p in clips.glob('*.sqlite')})
    report, review = {}, []
    for source, path in sorted(streams.items()):
        try:
            data, events = read_stream(path)
            log = clips/(source+'.jsonl')
            if not events and log.is_file():
                with log.open(encoding='utf8') as f:
                    events = [json.loads(line) for line in f if line.strip()]
            if not events:
                events = list(exported_events(clips/source))
            count = len(data['ms'])
            valid = np.array([s.ms for s in observations(data, 0, count-1)])
            records = []
            for a, b, expected, origin in annotations(source, clips/source, groups, events):
                if not 0 <= a <= b < count:
                    raise ValueError('Annotation outside recording')
                n = int(np.searchsorted(valid, data['ms'][b], side='right')
                        - np.searchsorted(valid, data['ms'][a]))
                label = expected if origin != 'prompt-only' else ''
                records.append(dict(file=str(path.resolve()), session=source, start=a, end=b,
                                    label=label, split='', origin=origin, expected=expected, usable=n))
            report[source] = dict(frames=count, usable=len(valid), prompt_scores=prompt_scores(events),
                                  left=int(np.sum((data['side'] >= .75).any(axis=1))),
                                  right=int(np.sum((data['side'] <= -.75).any(axis=1))),
                                  intervals=len(records), short=sum(r['usable'] < 6 for r in records))
            review.extend(records)
        except (sqlite3.Error, ValueError, KeyError, OSError, BadZipFile, EOFError,
                TypeError, SyntaxError, csv.Error) as exc:
            report[source] = {'error': str(exc)}
    summary = dict(sessions=report, labels=Counter(r['label'] for r in review if r['label']),
                   prompts=sum(not r['label'] for r in review))
    labels = {r['label'] for r in review if r['usable'] >= 6}
    summary['missing_candidate_labels'] = sorted({*LABELS, 'other'} - labels)
    summary['sessions_with_usable_candidates'] = len({r['session'] for r in review
                                           if r['label'] and r['usable'] >= 6})
    summary['has_manual_manifest'] = (root/'Database'/'full'/'labels.csv').is_file()
    dest.mkdir(parents=True, exist_ok=True)
    (dest/'inventory.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')
    with (dest/'candidates.csv').open('w', encoding='utf-8-sig', newline='') as f:
        fields = 'file session start end label split origin expected usable'.split()
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(review)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--out', type=Path, default=Path('build/full/local'))
    args = parser.parse_args()
    print(json.dumps(inspect(args.root, args.out), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
