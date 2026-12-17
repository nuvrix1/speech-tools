#!/usr/bin/env python3
"""Seed one Applio CLI process before constructing or running its inference models."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-help", action="store_true")
    args, remaining = parser.parse_known_args()
    if args.seed_help:
        print("usage: infer_seeded.py [--seed INTEGER] APPLIO_COMMAND [APPLIO_OPTIONS]\n"
              "Sets Python, NumPy and Torch random seeds before invoking Applio.\n"
              "A seed controls sampling; CUDA execution is not guaranteed bitwise deterministic.")
        return
    if not 0 <= args.seed < 2 ** 32:
        parser.error("--seed must be between 0 and 4294967295")
    engine = Path(__file__).resolve().parents[1] / "vendor/Applio"
    os.chdir(engine)
    sys.path.insert(0, str(engine))
    import numpy as np
    import torch
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    # manual_seed_all queues CUDA seeding; it does not initialize a CUDA context.
    torch.cuda.manual_seed_all(args.seed)
    from core import cli
    cli.main(args=remaining, prog_name="Applio", standalone_mode=True)


if __name__ == "__main__":
    main()
