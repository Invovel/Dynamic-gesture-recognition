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
    # Old V9-compatible artifacts have no completion head.
    completion = None
    minimum_ms = 0

    def __init__(self, domain, delay_cost=.10, trees=128, *, prefix_size=None):
        if domain not in ('shrec', 'personal') or not np.isfinite(delay_cost) or delay_cost < 0:
            raise ValueError('Invalid domain or waiting cost')
        self.domain = domain
        self.delay_cost = delay_cost
        self.forest = ExtraTreesClassifier(n_estimators=trees, max_depth=18,
                                           random_state=42, n_jobs=1)

        self.prefix_size = prefix_size
        if prefix_size is not None:
            self.completion = ExtraTreesClassifier(n_estimators=192, max_depth=18,
                                                   random_state=42, n_jobs=1)

    def completion_input(self, x):
        return np.column_stack([x[:, :49], x[:, self.prefix_size:]])

    def scores(self, x):
        """The completion head only sees the currently observed prefix at inference."""
        if self.completion is None:
            prefix = self.forest.predict_proba(x)
            return prefix, prefix
        prefix = self.forest.predict_proba(x[:, :self.prefix_size])
        complete = self.completion.predict_proba(self.completion_input(x))
        return prefix, (prefix + complete) / 2

    def predictions(self, rows):
        offsets = np.cumsum([len(x) for _, _, x in rows])[:-1]
        prefix, combined = self.scores(np.vstack([x for _, _, x in rows]))
        return zip(np.split(prefix, offsets), np.split(combined, offsets), strict=True)

    def probabilities(self, rows):
        return [combined for _, combined in self.predictions(rows)]

    def eligible(self, prefix, combined, elapsed):
        winners = combined.argmax(axis=1)
        allowed = np.array([not self.policy[b]['wait'] for b in bins(prefix)])
        allowed &= self.forest.classes_[winners] != 'other'
        if self.completion is not None:
            top = np.sort(prefix, axis=1)
            allowed &= (top[:, -1] - top[:, -2] >= .45)
            allowed &= prefix.argmax(axis=1) == winners
            allowed &= np.r_[False, winners[1:] == winners[:-1]]
        return allowed & (np.asarray(elapsed) >= self.minimum_ms - 1e-6)

    def calibrate_minimum(self, rows, scores):
        """Choose a minimum age for early offers by replaying the actual stop rule."""
        candidates = np.arange(0, 801, 100)
        costs = np.zeros(len(candidates))
        for (_, truth, x), (prefix, combined) in zip(rows, scores, strict=True):
            times = x[:, ELAPSED]
            allowed = self.eligible(prefix, combined, times)
            allowed[-1] = True  # the known end is the offline fallback
            indices = np.flatnonzero(allowed)
            idx = np.searchsorted(times[indices], candidates-1e-6)
            stops = indices[np.minimum(idx, len(indices)-1)]
            guesses = self.forest.classes_[combined[stops].argmax(axis=1)]
            costs += (guesses != truth) + self.delay_cost * times[stops] / 1000
        return int(candidates[costs.argmin()])

    def fit(self, train, calibration):
        x, y, w = training_arrays(train)
        self.forest.fit(x[:, :self.prefix_size], y, sample_weight=w)
        if self.completion is not None:
            ends = np.cumsum([len(a) for _, _, a in train])-1
            self.completion.fit(self.completion_input(x[ends]), y[ends])
        scores = list(self.predictions(calibration))
        forecasts = [p for p, _ in scores]
        self.policy = calibrate(calibration, forecasts, self.forest.classes_, self.delay_cost)
        self.minimum_ms = 0
        if self.completion is not None:
            self.minimum_ms = self.calibrate_minimum(calibration, scores)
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
        samples = list(samples)
        if samples[-1].ms-samples[0].ms < self.minimum_ms - 1e-6:
            return dict(wait=True, label='', reason='minimum_duration')
        row = describe(samples, dynamics=self.completion is not None)
        x = row[None]
        if self.completion is not None:
            # Match the training interval even when the camera frame rate varies.
            prior = next((i for i in range(len(samples)-2, 4, -1)
                          if samples[-1].ms-samples[i].ms >= 100-1e-6), None)
            if prior is None:
                return dict(wait=True, label='', reason='need_history')
            x = np.stack([describe(samples[:prior+1], dynamics=True), row])
        prefix, combined = self.scores(x)
        label = str(self.forest.classes_[combined[-1].argmax()])
        bucket = int(bins(prefix)[-1])
        idx, distance = self.nearest(row)
        nearest = str(self.labels[idx])
        if distance > self.radii.get(nearest, -1):
            nearest = ''
        return dict(label=label, share=float(prefix[-1].max()), nearest=nearest,
                    reference=str(self.ids[idx]), distance=distance, bucket=bucket,
                    wait=not bool(self.eligible(prefix, combined, x[:, ELAPSED])[-1]))
