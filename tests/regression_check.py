"""Baseline regression guard for Perceiver CPI (G1, G2, G3)."""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from lifelines.utils import concordance_index
from sklearn.metrics import mean_squared_error
from tape import TAPETokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "model"
TESTS_DIR = Path(__file__).resolve().parent

if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from chemprop.data import MoleculeDataLoader, MoleculeDataset, empty_cache  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.data.data import MoleculeDatapoint  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.features import set_explicit_h, set_reaction  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.train.predict import predict  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.utils import load_args, load_checkpoint, load_scalers  # noqa: E402  # pyright: ignore[reportMissingImports]

GOLDEN_DAVIS_100 = TESTS_DIR / "golden_davis_100.json"
GOLDEN_TOY = TESTS_DIR / "golden_toy.json"
DAVIS_TEST_CSV = MODEL_DIR / "data" / "davis_novel_pair" / "novel_pair_0_test.csv"

EXPECTED_DAVIS_MSE = 0.4369
EXPECTED_DAVIS_CI = 0.6117
G2_TOL = 0.0005
G1_TOL = 1e-5
G3_TOL = 1e-4


def resolve_checkpoint_path() -> Path:
    raw = os.environ.get("DAVIS_CKPT_DIR", "results/davis_np_fold0")
    base = Path(raw)
    if not base.is_absolute():
        candidate_model = MODEL_DIR / base
        base = candidate_model if candidate_model.exists() else (REPO_ROOT / base)

    for rel in [Path("fold_0/model_0/model.pt"), Path("model.pt")]:
        ckpt = base / rel
        if ckpt.is_file():
            return ckpt
    raise FileNotFoundError(f"Could not find model.pt under {base}")


def predict_csv_rows(ckpt_path: Path, csv_path: Path, max_rows: int | None = None):
    device = torch.device("cpu")
    train_args = load_args(str(ckpt_path))
    train_args.device = device
    train_args.cuda = False

    set_explicit_h(train_args.explicit_h)
    set_reaction(train_args.reaction, train_args.reaction_mode)
    empty_cache()

    model = load_checkpoint(str(ckpt_path), device=device)
    scaler, _, _, _ = load_scalers(str(ckpt_path))
    tokenizer = TAPETokenizer(vocab="unirep")

    datapoints = []
    labels = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if max_rows is not None and i >= max_rows:
                break
            datapoints.append(
                MoleculeDatapoint(
                    smiles=[row["smiles"]],
                    sequences=[row["sequence"]],
                    targets=[[float(row["label"])]],
                )
            )
            labels.append(float(row["label"]))

    loader = MoleculeDataLoader(
        dataset=MoleculeDataset(datapoints),
        batch_size=train_args.batch_size,
        num_workers=0,
        shuffle=False,
    )
    raw_preds = predict(
        model=model,
        data_loader=loader,
        args=train_args,
        disable_progress_bar=True,
        scaler=scaler,
        tokenizer=tokenizer,
    )
    preds = [float(p[0]) for p in raw_preds]
    return preds, labels


def run_toy_one_epoch() -> float:
    with tempfile.TemporaryDirectory(prefix="perceiver_g3_") as tmpdir:
        cmd = [
            sys.executable,
            "train.py",
            "--data_path", "./toy_dataset/novel_pair_0_train.csv",
            "--separate_val_path", "./toy_dataset/novel_pair_0_val.csv",
            "--separate_test_path", "./toy_dataset/novel_pair_0_test.csv",
            "--metric", "mse",
            "--dataset_type", "regression",
            "--save_dir", tmpdir,
            "--target_columns", "label",
            "--epochs", "1",
            "--ensemble_size", "1",
            "--num_folds", "1",
            "--batch_size", "5",
            "--aggregation", "mean",
            "--dropout", "0.1",
            "--seed", "0",
            "--pytorch_seed", "0",
            "--no_cuda",
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(MODEL_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
        log_path = Path(tmpdir) / "fold_0" / "verbose.log"
        text = log_path.read_text(encoding="utf-8") if log_path.is_file() else proc.stdout + proc.stderr
        matches = re.findall(r"Validation mse\s*=\s*([0-9eE.+\-]+)", text)
        if not matches:
            raise RuntimeError(f"Could not find Validation mse in toy run output:\n{text[-800:]}")
        return float(matches[-1])


def main():
    parser = argparse.ArgumentParser(description="Baseline regression guard (G1, G2, G3).")
    parser.add_argument("--write-golden", action="store_true", help="Write golden reference files.")
    parser.add_argument("--full", action="store_true", help="Run G2 full Davis test evaluation.")
    args = parser.parse_args()

    ckpt_path = resolve_checkpoint_path()
    print(f"Checkpoint: {ckpt_path}")

    failed = False

    # G1: first 100 rows inference parity
    preds_100, _ = predict_csv_rows(ckpt_path, DAVIS_TEST_CSV, max_rows=100)
    if args.write_golden:
        GOLDEN_DAVIS_100.write_text(
            json.dumps({"count": len(preds_100), "predictions": preds_100}, indent=2),
            encoding="utf-8",
        )
        print(f"[PASS] G1 (--write-golden): wrote {len(preds_100)} predictions to {GOLDEN_DAVIS_100}")
    else:
        golden = json.loads(GOLDEN_DAVIS_100.read_text(encoding="utf-8"))
        diffs = [abs(a - b) for a, b in zip(preds_100, golden["predictions"])]
        max_diff = max(diffs)
        ok = len(preds_100) == len(golden["predictions"]) and max_diff < G1_TOL
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] G1 (100-row parity): max_abs_diff={max_diff:.3e} (tol < {G1_TOL:.0e})")
        if not ok:
            failed = True

    # G2: full Davis test MSE & CI
    if args.full:
        preds_full, labels_full = predict_csv_rows(ckpt_path, DAVIS_TEST_CSV, max_rows=None)
        mse = float(mean_squared_error(labels_full, preds_full))
        ci = float(concordance_index(labels_full, preds_full))
        ok = abs(mse - EXPECTED_DAVIS_MSE) <= G2_TOL and abs(ci - EXPECTED_DAVIS_CI) <= G2_TOL
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] G2 (full {len(preds_full)} rows): "
            f"MSE={mse:.6f} (expected {EXPECTED_DAVIS_MSE}±{G2_TOL}), "
            f"CI={ci:.6f} (expected {EXPECTED_DAVIS_CI}±{G2_TOL})"
        )
        if not ok:
            failed = True

    # G3: 1-epoch toy_dataset smoke
    if args.write_golden:
        val1 = run_toy_one_epoch()
        val2 = run_toy_one_epoch()
        deterministic = (val1 == val2)
        GOLDEN_TOY.write_text(
            json.dumps(
                {
                    "deterministic": deterministic,
                    "val_mse": val1 if deterministic else None,
                    "run1_val_mse": val1,
                    "run2_val_mse": val2,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if deterministic:
            print(f"[PASS] G3 (--write-golden): deterministic val_mse={val1:.6f} saved to {GOLDEN_TOY}")
        else:
            print(
                f"[INFO] G3 (--write-golden): runs differed (run1={val1:.6f}, run2={val2:.6f}); "
                f"marked informational in {GOLDEN_TOY}"
            )
    else:
        val = run_toy_one_epoch()
        if GOLDEN_TOY.is_file():
            g_toy = json.loads(GOLDEN_TOY.read_text(encoding="utf-8"))
            if g_toy.get("deterministic"):
                diff = abs(val - g_toy["val_mse"])
                ok = diff <= G3_TOL
                status = "PASS" if ok else "FAIL"
                print(f"[{status}] G3 (toy 1-epoch): val_mse={val:.6f}, golden={g_toy['val_mse']:.6f}, diff={diff:.3e}")
                if not ok:
                    failed = True
            else:
                print(f"[INFO] G3 (toy 1-epoch, informational): val_mse={val:.6f}")
        else:
            print(f"[INFO] G3 (toy 1-epoch, no golden): val_mse={val:.6f}")

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
