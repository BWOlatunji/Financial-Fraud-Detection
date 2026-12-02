"""Write a small SYNTHETIC, PaySim-shaped CSV for smoke-testing the project.

This is not the real dataset and results on it say nothing about real
performance. It lets you check that training, prediction and the API run
end to end before downloading the 470 MB Kaggle file.

Example::

    python scripts/make_sample_data.py
    python scripts/train.py --data data/raw/sample_transactions.csv
"""

from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from src.config import resolve_path
from src.data.synthetic import generate_synthetic_transactions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=int, default=60_000, help="Legitimate rows to generate")
    parser.add_argument("--output", default="data/raw/sample_transactions.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = generate_synthetic_transactions(n_legit=args.rows, seed=args.seed)
    output = resolve_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"Wrote {len(df)} synthetic rows ({int(df['isFraud'].sum())} fraud) to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
