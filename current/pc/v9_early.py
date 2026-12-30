"""Causal prefix prediction for the local V9 sampling scheduler."""
from pathlib import Path
import json

import numpy as np

from pc.v9_direction import OUT

FOLDER = OUT / 'early-screen'
LABELS = ('left','right','raised','lowered','thumb','cw','ccw')


def prefix_features(samples):
    """Every statistic is relative to a real observation already seen."""
    samples = list(samples)
    scale = samples[0].f['scale']
    center = np.array([s.center for s in samples])
    tips = np.array([s.circle_points[1:].mean(axis=0) for s in samples])
    points = np.stack([center, tips, tips-center], axis=1)
    q = (points-points[0])/scale
    lengths = np.linalg.norm(np.diff(q, axis=0), axis=2).sum(axis=0)
    area = (q[:-1,:,0]*q[1:,:,1]-q[1:,:,0]*q[:-1,:,1]).sum(axis=0)
    ratio = np.linalg.norm(q[-1],axis=1)/np.maximum(lengths,1e-6)
    wrist = np.unwrap([s.wrist for s in samples])
    pair = np.array([s.fingers in ('two','three') for s in samples])
    compact = np.array([s.f['ratio'] for s in samples])
    f = samples[-1].f
    return np.concatenate([q[-1].ravel(), q.min(0).ravel(), q.max(0).ravel(),
                           lengths, area, ratio, [wrist[-1]-wrist[0]],
                           [f[k] for k in ('x','y','index','middle','thumb','ratio','face','spread')],
                           [pair.any(),pair.mean(),pair[-1],compact.min(),compact.max()]])


class EarlyModel:
    def __init__(self, folder=FOLDER):
        import cv2
        folder = Path(folder)
        if not (folder/'prefix.xml').is_file() or not (folder/'references.json').is_file():
            raise FileNotFoundError('Train the local prefix model first with python -m pc.v9_early_train')
        self.forest = cv2.ml.RTrees_load(str(folder/'prefix.xml'))
        self.refs = json.loads((folder/'references.json').read_text(encoding='utf8'))
        self.scale = np.array(self.refs['scale'])
        self.paths = np.array([r['features'] for r in self.refs['items']])
        if not self.forest.isTrained() or self.forest.getVarCount()!=len(self.scale):
            raise ValueError('Incompatible prefix model')

    def predict(self, samples):
        x = prefix_features(samples)
        votes = self.forest.getVotes(x[None].astype(np.float32),0)
        j = votes[1].argmax()
        label = LABELS[int(votes[0,j])]
        share = float(votes[1,j]/votes[1].sum())
        distance = np.linalg.norm((self.paths-x)/self.scale,axis=1)
        idx = int(distance.argmin())
        ref = self.refs['items'][idx]
        return dict(label=label, share=share, reference=ref['id'], nearest=ref['label'],
                    distance=round(float(distance[idx]),4))
