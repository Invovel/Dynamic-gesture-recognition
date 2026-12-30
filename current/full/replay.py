"""Compare Full to V9 Early on the same local point stream, without opening a camera."""
import argparse
import json
from pathlib import Path

from pc.v9_latency import compare, metrics, replay, summary
from .preview import load_personal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', help='Exported V9 session name, without .npz')
    parser.add_argument('--model', type=Path, default=Path('build/full/personal/model.joblib'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if Path(args.source).name != args.source or args.source in ('', '..'):
        parser.error('Use just the session name')
    model = load_personal(args.model)
    base = replay(args.source, args.seed, True, args.worker)
    full = replay(args.source, args.seed, True, args.worker, early_model=model)
    pairs = compare(base, full)
    matched = [p for p in pairs if p['matched'] and p['progress'] is not None]
    report = dict(source=args.source, seed=args.seed, worker=args.worker,
                  v9=metrics(base), full=metrics(full), windows=pairs,
                  v9_motion=summary([p['base_motion'] for p in matched]),
                  full_motion=summary([p['fast_motion'] for p in matched]))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
