"""Full prefix classifier and a validation-derived cost of waiting."""
from collections import defaultdict

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from .features import describe

ELAPSED = 41
MARGINS = [.15, .35, .55, .75]
HORIZONS = (100, 200, 300)


def training_arrays(rows):
    # Equal total weight per gesture, independent of its duration.
    x = np.vstack([a for _, _, a in rows])
    y = np.concatenate([np.repeat(label, len(a)) for _, label, a in rows])
    w = np.concatenate([np.full(len(a), 1/len(a)) for _, _, a in rows])
    return x, y, w


def bins(scores):
    first, second = np.sort(scores, axis=1)[:, -1:-3:-1].T
    return np.searchsorted(MARGINS, first-second, side='right')


def calibrate(rows, scores, classes, delay_cost, min_actions=5):
    """Pair current and future errors on the same action, then average per action."""
    gains = defaultdict(list)
    for (_, truth, x), prob in zip(rows, scores, strict=True):
        times = x[:, ELAPSED]
        correct = (classes[prob.argmax(axis=1)] == truth).astype(float)
        per_action = defaultdict(list)
        for i, bucket in enumerate(bins(prob)):
            for horizon in HORIZONS:
                j = np.searchsorted(times, times[i]+horizon-1e-6)
                if j < len(times):
                    # An error costs one unit. Charge actual elapsed time for the wait.
                    gain = correct[j]-correct[i]-delay_cost*(times[j]-times[i])/1000
                    per_action[int(bucket), horizon].append(gain)
        for key, values in per_action.items():
            gains[key].append(np.mean(values))
    policy = []
    for bucket in range(len(MARGINS)+1):
        choices = {h: float(np.mean(gains[bucket, h])) for h in HORIZONS
                   if len(gains[bucket, h]) >= min_actions}
        # Sparse evidence defers to the normal review path.
        best = max(choices, key=choices.get) if choices else None
        policy.append(dict(wait=best is None or choices[best] > 0,
                           gains=choices, actions=len(gains[bucket, HORIZONS[0]])))
    return policy


class FullModel:
    def __init__(self, domain, delay_cost=.10, trees=128):
        if domain not in ('shrec', 'personal') or not np.isfinite(delay_cost) or delay_cost < 0:
            raise ValueError('Invalid domain or waiting cost')
        self.domain = domain
        self.delay_cost = delay_cost
        self.forest = ExtraTreesClassifier(n_estimators=trees, max_depth=18,
                                           random_state=42, n_jobs=1)

    def probabilities(self, rows):
        p = self.forest.predict_proba(np.vstack([x for _, _, x in rows]))
        return np.split(p, np.cumsum([len(x) for _, _, x in rows])[:-1])

    def fit(self, train, calibration):
        x, y, w = training_arrays(train)
        self.forest.fit(x, y, sample_weight=w)
        self.policy = calibrate(calibration, self.probabilities(calibration),
                                self.forest.classes_, self.delay_cost)
        if self.domain == 'personal':
            self.scale = np.maximum(x.std(axis=0), 1e-6)
            self.paths = x / self.scale
            self.labels = y
            self.ids = np.concatenate([np.repeat(uid, len(a)) for uid, _, a in train])
            # Compare prefixes to prefixes. Estimate a per-class radius on other sessions.
            radii = defaultdict(list)
            for _, label, prefixes in calibration:
                paths = self.paths[self.labels == label]
                distances = [np.linalg.norm(paths - row/self.scale, axis=1).min()
                             for row in prefixes]
                radii[label].append(np.median(distances))
            self.radii = {k: float(np.percentile(v, 90)) for k, v in radii.items() if len(v) >= 3}
        return self

    def nearest(self, row):
        distance = np.linalg.norm(self.paths - row/self.scale, axis=1)
        idx = int(distance.argmin())
        return idx, float(distance[idx])

    def predict(self, samples):
        if self.domain != 'personal':
            raise ValueError('SHREC weights cannot be used for camera gestures')
        if len(samples) < 6:
            return dict(wait=True, label='', reason='short_prefix')
        row = describe(samples)
        scores = self.forest.predict_proba(row[None])
        label = str(self.forest.classes_[scores.argmax()])
        bucket = int(bins(scores)[0])
        idx, distance = self.nearest(row)
        nearest = str(self.labels[idx])
        if distance > self.radii.get(nearest, -1):
            nearest = ''
        return dict(label=label, share=float(scores.max()), nearest=nearest,
                    reference=str(self.ids[idx]), distance=distance, bucket=bucket,
                    wait=label == 'other' or self.policy[bucket]['wait'])
