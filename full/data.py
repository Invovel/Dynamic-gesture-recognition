"""Keep public depth skeletons and human-labelled operator-view clips separate."""
import csv

import numpy as np

from pc.v8_flow import features, profile, select
from pc.v9_early import LABELS
from pc.v9_motion import MIN_INSIDE, inside_mask
from pc.v9_trajectory import Sample
from tools.select_v1 import LABELS as PUBLIC_LABELS, project
from tools.sampling_study import load
from .features import checkpoints


def public(split, compact=False):
    poses, labels = load(split)
    for i, (pose, label) in enumerate(zip(poses, labels, strict=True)):
        # Map metres to a common pixel scale and flip the vertical world axis.
        points = project(pose) * [1000/640, -1000/360, 1000/640]
        samples = [Sample.observe(j*1000/30, p, features(p)) for j, p in enumerate(points)]
        yield f'{split}-{i}', PUBLIC_LABELS[label-1], checkpoints(samples, None if compact else pose)


def observations(data, start, end):
    zone = profile()['zone']
    result = []
    for i in range(start, end+1):
        for side, hand in zip(data['side'][i], data['points'][i], strict=True):
            if not np.isfinite(side) or side < .75:
                continue
            raw = hand.copy()
            raw[:, 0] = 1 - raw[:, 0]
            p = select(raw, partial=True)
            if p is not None and inside_mask(p[:14], zone).sum() >= MIN_INSIDE:
                result.append(Sample.observe(float(data['ms'][i]), p, features(p)))
            break
    return result


def personal(manifest):
    """A recording belongs to exactly one session, a session to one split."""
    groups = {name: [] for name in ('train', 'calibration', 'test')}
    sources, sessions = {}, {}
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            session, split, label = row['session'], row['split'], row['label']
            if not session.strip() or split not in groups or label not in (*LABELS, 'other'):
                raise ValueError(f'Invalid annotation {row}')
            path = (manifest.parent / row['file']).resolve()
            if sessions.setdefault(session, split) != split:
                raise ValueError('Session split across partitions')
            owner, spans = sources.setdefault(path, (session, []))
            if owner != session:
                raise ValueError('Recording reused across sessions')
            spans.append((int(row['start']), int(row['end']), label))
    for path, (session, spans) in sources.items():
        with np.load(path, allow_pickle=False) as z:
            data = {key: z[key] for key in ('points', 'side', 'ms')}
        ms, points, sides = data['ms'], data['points'], data['side']
        if (ms.ndim != 1 or not np.isfinite(ms).all() or np.any(np.diff(ms.astype(float)) <= 0)
                or sides.ndim != 2 or len(sides) != len(ms) or points.shape != (*sides.shape, 21, 3)):
            raise ValueError(f'Invalid V9 point stream in {path.name}')
        previous = -1
        for start, end, label in sorted(spans):
            if not previous < start <= end < len(data['ms']):
                raise ValueError(f'Invalid or overlapping intervals in {path.name}')
            previous = end
            samples = observations(data, start, end)
            uid = f'{session}/{path.name}:{start}-{end}'
            groups[sessions[session]].append((uid, label, checkpoints(samples)))
    if not all(groups.values()):
        raise ValueError('Need separate training, calibration and test sessions')
    trained = {label for _, label, _ in groups['train']}
    if trained != {*LABELS, 'other'}:
        raise ValueError('Training requires seven operator labels and other')
    return groups
