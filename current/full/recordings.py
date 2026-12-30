"""Read only the numeric part of finished V9 sessions. Never decode camera images."""
from contextlib import closing
import json
import sqlite3

import numpy as np


def sqlite_stream(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        end = db.execute('SELECT payload FROM events ORDER BY seq DESC LIMIT 1').fetchone()
        if not end or json.loads(end[0]).get('packet') != 'END':
            raise ValueError('Unfinished recording')
        rows = db.execute('SELECT frame, ms, hand, confidence, points FROM frames ORDER BY frame').fetchall()
        if len(rows) != json.loads(end[0])['frames']:
            raise ValueError('Incomplete frame sequence')
        events = [json.loads(r[0]) for r in db.execute(
            "SELECT payload FROM events WHERE packet IN ('TRIAL','SCORE','START') ORDER BY seq")]
    points = np.full((len(rows), 1, 21, 3), np.nan, np.float32)
    side = np.zeros((len(rows), 1))
    times = np.empty(len(rows), dtype=float)
    for i, (frame, ms, hand, score, blob) in enumerate(rows):
        if i != frame:
            raise ValueError('Missing camera frame')
        times[i] = ms
        if blob is not None:
            points[i, 0] = np.frombuffer(blob, '<f4').reshape(21, 3)
            side[i, 0] = (score or 0) * (1 if hand == 'Left' else -1)
    return dict(ms=times, points=points, side=side), events


def read_stream(path):
    if path.suffix.lower() == '.sqlite':
        data, events = sqlite_stream(path)
    else:
        with np.load(path, allow_pickle=False) as z:
            data = {key: z[key] for key in ('points', 'side', 'ms')}
        events = []
    ms, points, sides = data['ms'], data['points'], data['side']
    if (ms.ndim != 1 or not len(ms) or not np.isfinite(ms).all() or np.any(np.diff(ms.astype(float)) <= 0)
            or sides.ndim != 2 or len(sides) != len(ms) or points.shape != (*sides.shape, 21, 3)):
        raise ValueError(f'Invalid V9 point stream in {path.name}')
    return data, events
