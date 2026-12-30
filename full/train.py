"""Train a separate Full model. Run from the repository root."""
import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split

from .data import personal, public
from .model import ELAPSED, FullModel


def evaluate(model, rows):
    classes = model.forest.classes_
    records = []
    for (_, truth, x), (prefix, prob) in zip(rows, model.predictions(rows), strict=True):
        predicted = classes[prob.argmax(axis=1)]
        last = len(x)-1
        usable = np.flatnonzero(model.eligible(prefix, prob, x[:, ELAPSED]))
        stop = int(usable[0]) if len(usable) else last
        records.append((truth, predicted[last], predicted[stop], stop < last,
                        x[last, ELAPSED], x[stop, ELAPSED]))
    metrics = {'actions': len(rows), 'early_count': sum(r[3] for r in records)}
    for key, pos, time in [('end', 1, 4), ('adaptive', 2, 5)]:
        counts = Counter(r[0] for r in records)
        hits = Counter(r[0] for r in records if r[pos] == r[0])
        metrics[key] = dict(correct=sum(hits.values()), accuracy=sum(hits.values())/len(rows),
                            median_ms=float(np.median([r[time] for r in records])),
                            p90_ms=float(np.percentile([r[time] for r in records], 90)),
                            per_class={k: [hits[k], n] for k, n in sorted(counts.items())})
    return metrics


def train(groups, domain, delay_cost, dest, *, prefix_size=None):
    model = FullModel(domain, delay_cost, prefix_size=prefix_size).fit(groups['train'], groups['calibration'])
    report = dict(domain=domain, seed=42, sklearn=sklearn.__version__, delay_cost=delay_cost,
                  features=groups['train'][0][2].shape[1], policy=model.policy,
                  minimum_ms=model.minimum_ms, prefix_features=model.forest.n_features_in_,
                  completion_features=model.completion.n_features_in_ if model.completion is not None else 0,
                  counts={k: len(rows) for k, rows in groups.items()},
                  test=evaluate(model, groups['test']))
    dest.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, dest/'model.joblib', compress=3)
    (dest/'report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--shrec', action='store_true')
    source.add_argument('--shrec-compact', action='store_true', help='14-point reference experiment')
    source.add_argument('--manifest', type=Path, help='Private annotations CSV')
    parser.add_argument('--baseline', action='store_true', help='Reproduce the single-forest experiment')
    parser.add_argument('--delay-cost', type=float, default=.10, help='Error units per second')
    parser.add_argument('--out', type=Path, default=Path('build/full'))
    args = parser.parse_args()
    if args.shrec or args.shrec_compact:
        rows = list(public('train', args.shrec_compact, dynamics=not args.baseline))
        fit, cal = train_test_split(rows, test_size=.2, random_state=42,
                                    stratify=[r[1] for r in rows])
        groups = dict(train=fit, calibration=cal, test=list(public('test', args.shrec_compact, dynamics=not args.baseline)))
        domain = 'shrec'
    else:
        groups = personal(args.manifest, dynamics=not args.baseline)
        domain = 'personal'
    name = 'shrec-compact' if args.shrec_compact else domain
    if args.baseline:
        name += '-baseline'
    size = 1820 if args.shrec else 113
    train(groups, domain, args.delay_cost, args.out/name, prefix_size=None if args.baseline else size)


if __name__ == '__main__':
    main()
