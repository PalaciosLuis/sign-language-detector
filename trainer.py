#!/usr/bin/env python3
"""Standalone offline training script.

Usage:
    python trainer.py --data data/landmarks.csv --out assets/model.pkl

Reads all landmark CSVs in a directory (or a single CSV file), trains a
RandomForestClassifier, reports holdout accuracy and per-class metrics, then
serializes the model to disk with joblib.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np


def _load_dataframes(data_dir: Path):
    """Load one or more CSVs from *data_dir* (file or directory)."""
    import pandas as pd  # noqa: PLC0415

    if data_dir.is_file():
        paths = [data_dir]
    elif data_dir.is_dir():
        paths = sorted(data_dir.glob("*.csv"))
        if not paths:
            sys.exit(f"Error: no CSV files found in '{data_dir}'.")
    else:
        sys.exit(f"Error: '{data_dir}' does not exist.")

    frames = []
    for p in paths:
        try:
            frames.append(pd.read_csv(p))
        except Exception as exc:  # noqa: BLE001
            sys.exit(f"Error reading '{p}': {exc}")

    if not frames:
        sys.exit("Error: no data loaded.")

    return pd.concat(frames, ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train a RandomForest sign classifier from landmark CSVs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data",
        default="data/",
        metavar="PATH",
        help="CSV file or directory containing CSV files",
    )
    parser.add_argument(
        "--output",
        "--out",
        default="assets/model.pkl",
        dest="output",
        metavar="PATH",
        help="Output path for the serialized model",
    )
    args = parser.parse_args(argv)

    import pandas as pd  # noqa: PLC0415
    from sklearn.ensemble import RandomForestClassifier  # noqa: PLC0415
    from sklearn.metrics import classification_report  # noqa: PLC0415
    from sklearn.model_selection import train_test_split  # noqa: PLC0415

    data_path = Path(args.data)
    output_path = Path(args.output)

    # 1. Load CSV(s)
    df = _load_dataframes(data_path)

    if "label" not in df.columns:
        sys.exit("Error: CSV must have a 'label' column.")

    # 2. Split features and labels
    X = df.drop(columns=["label"]).values.astype(np.float32)
    y = df["label"].values

    if len(np.unique(y)) < 2:
        sys.exit("Error: training data must contain at least 2 distinct classes.")

    # Drop classes with fewer than 2 samples (can't stratify-split them)
    class_counts = df["label"].value_counts()
    rare = class_counts[class_counts < 2].index.tolist()
    if rare:
        print(f"Dropping classes with < 2 samples: {rare}")
        df = df[~df["label"].isin(rare)]
        X = df.drop(columns=["label"]).values.astype(np.float32)
        y = df["label"].values

    print(f"Loaded {len(df)} samples across {len(np.unique(y))} classes.")

    # 3. Normalize each row: reshape (63,) → (21,3) → normalize → flatten
    from normalize import normalize  # noqa: PLC0415 — local import intentional

    X_norm = np.vstack(
        [normalize(row.reshape(21, 3), "right") for row in X]
    )

    # 4. Train / test split (reproducible)
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y, test_size=0.2, random_state=42, stratify=y
    )

    # 5. Train
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    # 6. Evaluate
    y_pred = clf.predict(X_test)
    accuracy = (y_pred == y_test).mean()
    print(f"\nHoldout accuracy: {accuracy:.2%}")
    print("\nPer-class report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # 7. Save model
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, output_path)
    print(f"Model saved to: {output_path}")


if __name__ == "__main__":
    main()
