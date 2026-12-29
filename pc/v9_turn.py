"""Local rotation classifier for the PC comparison, independent of direction weights."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pc.v9_trajectory import CIRCLE_TIPS


def signature(tips, scale):
    """Signed swept area, circularity and path length per fingertip, in time order."""
    q = (np.asarray(tips, float) - tips[0]) / scale
    lengths = np.linalg.norm(np.diff(q, axis=0), axis=2).sum(axis=0)
    perimeter = lengths + np.linalg.norm(q[-1], axis=1)
    twice_area = (q[:-1, :, 0]*q[1:, :, 1] - q[:-1, :, 1]*q[1:, :, 0]).sum(axis=0)
    compact = 2*np.pi*twice_area / np.maximum(perimeter**2, 1e-9)
    chord_ratio = np.linalg.norm(q[-1], axis=1) / np.maximum(lengths, 1e-9)
    centered = q - q.mean(axis=0)
    minor = np.linalg.svd(centered.transpose(1, 0, 2), compute_uv=False)[:, 1]/np.sqrt(len(q))
    return np.stack([twice_area, compact, lengths, chord_ratio, minor])


@dataclass(frozen=True)
class Trace:
    pose: str
    start_ms: float
    end_ms: float
    count: int
    scale: float
    shape: np.ndarray


def summarize(samples):
    """Bound the actual trajectory by two separate observations of eligible fingers."""
    seen = list(samples)
    active = [i for i, s in enumerate(seen) if s.fingers in CIRCLE_TIPS]
    if len(active) < 2:
        return None
    trail = seen[active[0]:active[-1]+1]
    if len(trail) < 3:
        return None  # area needs three positions
    pose = 'three' if trail[0].fingers == trail[-1].fingers == 'three' else 'two'
    scale = float(np.median([s.f['scale'] for s in trail]))
    tips = np.array([s.circle_points[-len(CIRCLE_TIPS[pose]):] for s in trail])
    return Trace(pose, float(trail[0].ms), float(trail[-1].ms), len(trail), scale, signature(tips, scale))


def describe(trace, poses):
    """Fuse continuous motion with the two real triplets received at VERIFY."""
    if np.shape(poses) != (6, 15, 3):
        raise ValueError('Expected two ordered V9 triplets')
    tips = np.asarray(poses)[:, [6, 9], :2]*[640, 360]
    sparse = signature(tips, trace.scale)
    dense = trace.shape
    # Share a model between two and three fingers. Use signed areas to retain
    # handedness and minimum motion to distinguish a single moving finger.
    return np.array([np.arcsinh(dense[0, -2:].mean()), dense[1, -2:].mean(),
                     np.arcsinh(sparse[0].mean()), sparse[1].mean(),
                     np.log1p(dense[2, -2:].mean()), np.log1p(dense[2].min()),
                     np.arcsinh(np.abs(dense[0]).min()), dense[3, -2:].mean(),
                     dense[4, -2:].mean()])


def logistic(x, y):
    """Class-balanced L2 logistic regression with an unpenalized intercept."""
    x = np.column_stack([x, np.ones(len(x))])
    y = np.asarray(y, int)
    counts = np.bincount(y, minlength=2)
    if not counts.all():
        raise ValueError('Need both classes')
    weights = len(y)/(2*counts[y])
    penalty = np.eye(x.shape[1])
    penalty[-1, -1] = 0
    w = np.zeros(x.shape[1])
    for _ in range(50):
        p = sigmoid(x@w)
        h = x.T @ ((weights*p*(1-p))[:, None]*x) + penalty
        delta = np.linalg.solve(h, x.T @ (weights*(p-y)) + penalty@w)
        w -= delta
        if np.linalg.norm(delta) < 1e-8:
            break
    return w


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z, -50, 50)))


@dataclass
class TurnModel:
    scale: np.ndarray
    detect: np.ndarray
    orient: np.ndarray

    @classmethod
    def fit(cls, x, labels):
        x = np.asarray(x, float)
        labels = np.asarray(labels)
        if x.shape != (len(labels), 9) or not np.isfinite(x).all():
            raise ValueError('Invalid rotation observations')
        pos = np.isin(labels, ('cw', 'ccw'))
        scale = np.maximum(np.sqrt(np.mean(x*x, axis=0)), 1e-8)
        x = x/scale
        detect = logistic(abs(x), pos)
        # Mirroring a trace swaps orientation, but does not create another trial.
        signed = x[pos, :4]
        cw = labels[pos] == 'cw'
        orient = logistic(np.vstack([signed, -signed]), np.r_[cw, ~cw])
        return cls(scale, detect, orient)

    def predict(self, vector):
        x = vector/self.scale
        turn = float(sigmoid(np.r_[abs(x), 1.] @ self.detect))
        cw = float(sigmoid(np.r_[x[:4], 1.] @ self.orient))
        label = ('cw' if cw > .5 else 'ccw') if turn > .5 and cw != .5 else ''
        return label, turn, cw

    def save(self, path):
        np.savez(path, scale=self.scale, detect=self.detect, orient=self.orient)

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as z:
            arrays = [z[k] for k in ('scale', 'detect', 'orient')]
        if ([a.shape for a in arrays] != [(9,), (10,), (5,)] or
                not all(np.isfinite(a).all() for a in arrays) or np.any(arrays[0] <= 0)):
            raise ValueError('Invalid V9 rotation model')
        return cls(*arrays)
