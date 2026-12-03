"""Evaluate CPI predictions against test and train CSVs (MSE, CI, Spearman, std, mean baseline)."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from lifelines.utils import concordance_index
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error

TESTS_DIR = Path(__file__).resolve().parent


def read_csv_rows(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description="Compute evaluation metrics for CPI predictions.")
    parser.add_argument("--preds_csv", required=True, help="CSV containing predicted 'label' column.")
    parser.add_argument("--test_csv", required=True, help="Ground-truth test CSV with 'label' column.")
    parser.add_argument("--train_csv", required=True, help="Training CSV with 'label' column for constant-mean MSE.")
    parser.add_argument(
        "--out_json",
        default=str(TESTS_DIR / "eval_metrics_out.json"),
        help="Output JSON path (default: tests/eval_metrics_out.json).",
    )
    args = parser.parse_args()

    pred_rows = read_csv_rows(Path(args.preds_csv))
    test_rows = read_csv_rows(Path(args.test_csv))
    train_rows = read_csv_rows(Path(args.train_csv))

    if len(pred_rows) != len(test_rows):
        raise ValueError(f"Row count mismatch: preds={len(pred_rows)} vs test={len(test_rows)}")

    if "smiles" in pred_rows[0] and "smiles" in test_rows[0]:
        for i, (p, t) in enumerate(zip(pred_rows, test_rows)):
            if p["smiles"] != t["smiles"]:
                raise ValueError(f"SMILES mismatch at row {i}")

    preds = [float(r["label"]) for r in pred_rows]
    labels = [float(r["label"]) for r in test_rows]
    train_labels = [float(r["label"]) for r in train_rows]

    train_mean = float(np.mean(train_labels))
    const_preds = [train_mean] * len(labels)

    metrics = {
        "n_test": len(labels),
        "n_train": len(train_labels),
        "mse": float(mean_squared_error(labels, preds)),
        "ci": float(concordance_index(labels, preds)),
        "spearman": float(spearmanr(labels, preds)[0]),
        "pred_std": float(np.std(preds)),
        "train_label_mean": train_mean,
        "train_mean_constant_mse": float(mean_squared_error(labels, const_preds)),
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))
    print(f"Saved metrics to {out_path}")


if __name__ == "__main__":
    main()
