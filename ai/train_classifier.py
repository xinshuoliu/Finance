"""Train the local merchant classifier and save it to models/classifier/.

    python -m ai.train_classifier                    # your labels in eval/labels.csv
    python -m ai.train_classifier --extra eval/synthetic_labels.csv eval/synthetic_local.csv

Uses every labelled merchant (no hold-out): for a measured accuracy, run
``python -m eval.run_eval --classifier`` instead, which trains on the train
split only. Needs ``pip install -r requirements-ml.txt``.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from ai.classifier import MODEL_DIR, MerchantClassifier, ml_available
from eval.run_eval import LABELS_FILE, load_labels


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=LABELS_FILE)
    parser.add_argument("--extra", type=Path, nargs="*", default=[], help="extra labelled CSVs to train on")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--out", type=Path, default=MODEL_DIR)
    args = parser.parse_args(argv)

    if not ml_available():
        print("Error: torch/transformers missing — pip install -r requirements-ml.txt", file=sys.stderr)
        return 1

    frames = [load_labels(path) for path in [args.labels, *args.extra]]
    data = pd.concat(frames, ignore_index=True).drop_duplicates("merchant_key")
    print(f"Training on {len(data)} merchants ({len(frames[0])} from {args.labels.name})")

    classifier = MerchantClassifier.fit(
        data["merchant_key"].tolist(),
        data["category"].tolist(),
        epochs=args.epochs,
        progress=lambda e, n, loss: print(f"  epoch {e}/{n}  loss {loss:.4f}"),
    )
    classifier.save(args.out)
    print(f"Saved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
