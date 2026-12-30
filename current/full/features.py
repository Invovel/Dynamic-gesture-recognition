"""Causal prefix descriptors shared by training and the V9 preview adapter."""
import numpy as np

from pc.v9_early import prefix_features
from .motion import motion_features


def describe(samples, *, dynamics=False):
    samples = list(samples)
    t = np.array([s.ms for s in samples], dtype=float)
    if len(t) < 6 or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("Need at least six observations with increasing timestamps")
    t -= t[0]
    xy = np.stack([np.vstack([s.center, s.circle_points]) for s in samples])
    scale = samples[0].f['scale']
    if not np.isfinite(xy).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid landmark geometry")
    xy = (xy - xy[0, 0]) / scale
    dt = np.diff(t) / 1000
    velocity = np.diff(xy, axis=0) / dt[:, None, None]
    palm_speed = np.linalg.norm(velocity[:, 0], axis=1)
    tips = velocity[:, 2:].mean(axis=1)
    speed = np.linalg.norm(tips, axis=1)
    recent = speed[-3:].mean()
    wrist = np.unwrap([s.wrist for s in samples])
    timing = [t[-1], dt.max(), palm_speed.mean(), speed.mean(), recent,
              (wrist[-1] - wrist[-4]) / dt[-3:].sum(),
              (recent - speed[-5:-3].mean()) / dt[-5:].sum(),
              np.linalg.norm(tips[-3:].sum(axis=0)) / max(speed[-3:].sum(), 1e-6)]
    # Preserve trajectory order even for strokes with the same area and endpoints.
    knots = np.linspace(0, t[-1], 8)
    path = np.array([np.interp(knots, t, c) for c in xy.reshape(len(t), -1).T])
    if dynamics:
        points = path.T.reshape(8, 4, 2)
        summary = motion_features(points, points[:, 0], [0, 1, 2, 3], 1.)
        return np.concatenate([prefix_features(samples), timing, path.ravel(), summary])
    return np.concatenate([prefix_features(samples), timing, path.ravel()])


def skeleton_features(pose, *, dynamics=False):
    """SHREC-only world coordinates. Sample motion and joint distances within the prefix."""
    knots = np.rint(np.linspace(0, len(pose)-1, 8)).astype(int)
    p = pose[knots].astype(float)
    scale = max(np.median(np.linalg.norm(p[:, 0]-p[:, 10], axis=1)), 1e-6)
    palm = p[:, [0, 6, 10, 14, 18]].mean(axis=1)
    motion = (p - p[0]) / scale
    relative = (p - palm[:, None]) / scale
    # Wrist, palm and five fingertips. Changes capture pinch and expansion.
    anchor = p[:, [0, 1, 5, 9, 13, 17, 21]]
    i, j = np.triu_indices(anchor.shape[1], 1)
    distances = np.linalg.norm(anchor[:, i] - anchor[:, j], axis=2) / scale
    base = np.concatenate([motion.ravel(), relative.ravel(), np.diff(motion, axis=0).ravel(),
                           distances.ravel(), (distances[-1]-distances[0])])
    if not dynamics:
        return base
    summary = motion_features(p, palm, [0, 1, 5, 9, 13, 17, 21], scale)
    return np.concatenate([base, summary])


def checkpoints(samples, skeleton=None, *, dynamics=False):
    """One prefix at each 100 ms opportunity plus the known offline clip end."""
    next_ms = -np.inf
    rows = []
    for i in range(5, len(samples)):
        if samples[i].ms >= next_ms or i == len(samples)-1:
            row = describe(samples[:i+1], dynamics=dynamics and skeleton is None)
            if skeleton is not None:
                track = skeleton_features(skeleton[:i+1], dynamics=dynamics)
                row = np.concatenate([row, track])
            rows.append(row)
            next_ms = samples[i].ms + 100 - 1e-6
    if not rows:
        raise ValueError("Too few usable frames")
    return np.stack(rows)
