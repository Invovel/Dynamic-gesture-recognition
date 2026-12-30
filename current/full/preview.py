"""Opt-in local preview with a personally trained Full model."""
import argparse
from pathlib import Path

import joblib

from .model import FullModel


def load_personal(path):
    # joblib is executable. Only use a trusted artifact from local training.
    model = joblib.load(path)
    if not isinstance(model, FullModel) or model.domain != 'personal':
        raise ValueError('Preview requires operator-view weights trained with --manifest')
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('build/full/personal/model.joblib'),
                        help='Trusted output of full.train --manifest')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--clip')
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Missing personal Full model: {args.model}. Supply --model or use Live.cmd for V9 Early.")
    model = load_personal(args.model)
    from pc.live_compare import run
    from pc.v9_turn_train import WEIGHTS
    run(camera=args.camera, clip=args.clip, seed=args.seed, turn_path=WEIGHTS,
        single=True, early_model=model)


if __name__ == '__main__':
    main()
