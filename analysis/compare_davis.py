"""Compare baseline 1D-CNN and ESM-2 PerceiverCPI predictions on Davis fold 0."""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, mean_squared_error, roc_auc_score


EXPECTED_ROWS = 1148
EXPECTED_BASE_MSE = 0.4369
EXPECTED_BASE_CI = 0.6117
EXPECTED_ESM2_MSE = 0.4982
EXPECTED_ESM2_CI = 0.6408
RET_VARIANTS = {"RET", "RET(M918T)", "RET(V804L)", "RET(V804M)"}


def unwrap_smiles(series: pd.Series) -> np.ndarray:
    """Normalize SMILES strings whether stored raw or as single-element list repr."""
    out = []
    for val in series.astype(str):
        s = val.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, list) and len(parsed) == 1:
                    s = str(parsed[0])
            except (ValueError, SyntaxError):
                pass
        out.append(s)
    return np.array(out, dtype=object)


def parse_last_run_val_mse(log_path: Path) -> tuple[list[float], int, int]:
    """Extract validation MSE values from the last training run in a verbose.log."""
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    epoch0_indices = [i for i, line in enumerate(lines) if re.match(r"^\s*Epoch 0\b", line)]
    if not epoch0_indices:
        raise ValueError(f"No 'Epoch 0' marker found in {log_path}")

    start_idx = epoch0_indices[-1]
    val_mses: list[float] = []
    for line in lines[start_idx:]:
        m = re.search(r"Validation mse\s*=\s*([0-9]+(?:\.[0-9]+)?)", line)
        if m:
            val_mses.append(float(m.group(1)))

    return val_mses, len(epoch0_indices), start_idx + 1


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, train_mean: float) -> dict[str, float]:
    """Compute regression and ranking metrics for a prediction array."""
    return {
        "mse": float(mean_squared_error(y_true, y_pred)),
        "ci": float(concordance_index(y_true, y_pred)),
        "spearman": float(spearmanr(y_true, y_pred).statistic),
        "pearson": float(pearsonr(y_true, y_pred).statistic),
        "mean_bias": float(np.mean(y_pred - y_true)),
        "pred_std": float(np.std(y_pred)),
        "const_train_mean_mse": float(np.mean((train_mean - y_true) ** 2)),
    }


def build_grid_index(test_df: pd.DataFrame) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Build (n_prot, n_comp) row-index matrix plus per-protein and per-compound index lists."""
    proteins = test_df["protein_name"].astype(str).unique().tolist()
    compounds = test_df["smiles"].astype(str).unique().tolist()
    p_map = {p: i for i, p in enumerate(proteins)}
    c_map = {c: j for j, c in enumerate(compounds)}

    grid = np.full((len(proteins), len(compounds)), -1, dtype=int)
    for row_i, (p, c) in enumerate(zip(test_df["protein_name"].astype(str), test_df["smiles"].astype(str))):
        grid[p_map[p], c_map[c]] = row_i

    if (grid < 0).any():
        raise RuntimeError("Test set is not a complete protein x compound grid.")

    prot_groups = [grid[i, :] for i in range(len(proteins))]
    comp_groups = [grid[:, j] for j in range(len(compounds))]
    return grid, prot_groups, comp_groups


def _eval_bootstrap_indices(
    scheme_name: str,
    index_generator,
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_esm2: np.ndarray,
    n_resamples: int,
) -> list[dict]:
    """Evaluate MSE, CI, Spearman, and Pearson over a sequence of resample index arrays."""
    b_mse, e_mse = np.empty(n_resamples), np.empty(n_resamples)
    b_ci, e_ci = np.empty(n_resamples), np.empty(n_resamples)
    b_sp, e_sp = np.empty(n_resamples), np.empty(n_resamples)
    b_pe, e_pe = np.empty(n_resamples), np.empty(n_resamples)

    for b in range(n_resamples):
        idx = index_generator()
        yt, pb, pe = y_true[idx], pred_base[idx], pred_esm2[idx]
        b_mse[b] = mean_squared_error(yt, pb)
        e_mse[b] = mean_squared_error(yt, pe)
        b_ci[b] = concordance_index(yt, pb)
        e_ci[b] = concordance_index(yt, pe)
        b_sp[b] = spearmanr(yt, pb).statistic
        e_sp[b] = spearmanr(yt, pe).statistic
        b_pe[b] = pearsonr(yt, pb).statistic
        e_pe[b] = pearsonr(yt, pe).statistic

    rows = []
    for metric, ba, ea, direction in [
        ("MSE", b_mse, e_mse, "lower"),
        ("CI", b_ci, e_ci, "higher"),
        ("Spearman", b_sp, e_sp, "higher"),
        ("Pearson", b_pe, e_pe, "higher"),
    ]:
        diff = ea - ba
        frac_better = float(np.nanmean(diff < 0)) if direction == "lower" else float(np.nanmean(diff > 0))
        rows.append(
            {
                "scheme": scheme_name,
                "metric": metric,
                "better_direction": direction,
                "baseline_mean": float(np.nanmean(ba)),
                "baseline_ci95_low": float(np.nanpercentile(ba, 2.5)),
                "baseline_ci95_high": float(np.nanpercentile(ba, 97.5)),
                "esm2_mean": float(np.nanmean(ea)),
                "esm2_ci95_low": float(np.nanpercentile(ea, 2.5)),
                "esm2_ci95_high": float(np.nanpercentile(ea, 97.5)),
                "diff_esm2_minus_base_mean": float(np.nanmean(diff)),
                "diff_ci95_low": float(np.nanpercentile(diff, 2.5)),
                "diff_ci95_high": float(np.nanpercentile(diff, 97.5)),
                "frac_esm2_better": frac_better,
            }
        )
    return rows


def run_all_bootstraps(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_esm2: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Run protein-cluster, compound-cluster, two-way cluster, and pair-level bootstraps."""
    grid, prot_groups, comp_groups = build_grid_index(test_df)
    n_prot, n_comp = grid.shape
    n_pairs = len(y_true)

    rng_prot = np.random.default_rng(seed)
    rng_comp = np.random.default_rng(seed)
    rng_two = np.random.default_rng(seed)
    rng_pair = np.random.default_rng(seed)

    def gen_prot():
        chosen = rng_prot.integers(0, n_prot, size=n_prot)
        return np.concatenate([prot_groups[p] for p in chosen])

    def gen_comp():
        chosen = rng_comp.integers(0, n_comp, size=n_comp)
        return np.concatenate([comp_groups[c] for c in chosen])

    def gen_two_way():
        p_draw = rng_two.integers(0, n_prot, size=n_prot)
        c_draw = rng_two.integers(0, n_comp, size=n_comp)
        return grid[np.ix_(p_draw, c_draw)].ravel()

    def gen_pair():
        return rng_pair.integers(0, n_pairs, size=n_pairs)

    all_rows: list[dict] = []
    for name, gen in [
        ("protein_cluster (n=82)", gen_prot),
        ("compound_cluster (n=14)", gen_comp),
        ("two_way_cluster (82x14)", gen_two_way),
        ("pair-level, ignores dependence", gen_pair),
    ]:
        all_rows.extend(_eval_bootstrap_indices(name, gen, y_true, pred_base, pred_esm2, n_resamples))

    return pd.DataFrame(all_rows)


def binder_detection_analysis(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_esm2: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute ROC-AUC, Average Precision (protein-cluster 95% CIs), and precision@k."""
    grid, prot_groups, _ = build_grid_index(test_df)
    n_prot = grid.shape[0]

    thresholds = [
        ("label > 7.0", y_true > 7.0),
        ("label >= 6.0", y_true >= 6.0),
    ]

    auc_rows = []
    pk_rows = []

    for label_name, y_bin in thresholds:
        y_bin_int = y_bin.astype(int)
        n_pos = int(y_bin_int.sum())
        base_rate = n_pos / len(y_bin_int)

        # Point estimates
        pt_roc_b = float(roc_auc_score(y_bin_int, pred_base))
        pt_roc_e = float(roc_auc_score(y_bin_int, pred_esm2))
        pt_ap_b = float(average_precision_score(y_bin_int, pred_base))
        pt_ap_e = float(average_precision_score(y_bin_int, pred_esm2))

        # Protein-cluster bootstrap
        rng = np.random.default_rng(seed)
        b_roc, e_roc = np.full(n_resamples, np.nan), np.full(n_resamples, np.nan)
        b_ap, e_ap = np.full(n_resamples, np.nan), np.full(n_resamples, np.nan)
        for b in range(n_resamples):
            chosen = rng.integers(0, n_prot, size=n_prot)
            idx = np.concatenate([prot_groups[p] for p in chosen])
            yb = y_bin_int[idx]
            if yb.sum() == 0 or yb.sum() == len(yb):
                continue
            b_roc[b] = roc_auc_score(yb, pred_base[idx])
            e_roc[b] = roc_auc_score(yb, pred_esm2[idx])
            b_ap[b] = average_precision_score(yb, pred_base[idx])
            e_ap[b] = average_precision_score(yb, pred_esm2[idx])

        for metric_name, pt_b, pt_e, arr_b, arr_e in [
            ("ROC-AUC", pt_roc_b, pt_roc_e, b_roc, e_roc),
            ("Average Precision", pt_ap_b, pt_ap_e, b_ap, e_ap),
        ]:
            diff = arr_e - arr_b
            auc_rows.append(
                {
                    "threshold": label_name,
                    "n_pos": n_pos,
                    "base_rate": base_rate,
                    "metric": metric_name,
                    "baseline_point": pt_b,
                    "baseline_ci95_low": float(np.nanpercentile(arr_b, 2.5)),
                    "baseline_ci95_high": float(np.nanpercentile(arr_b, 97.5)),
                    "esm2_point": pt_e,
                    "esm2_ci95_low": float(np.nanpercentile(arr_e, 2.5)),
                    "esm2_ci95_high": float(np.nanpercentile(arr_e, 97.5)),
                    "diff_point": pt_e - pt_b,
                    "diff_ci95_low": float(np.nanpercentile(diff, 2.5)),
                    "diff_ci95_high": float(np.nanpercentile(diff, 97.5)),
                    "frac_esm2_better": float(np.nanmean(diff > 0)),
                }
            )

        # Precision@k
        order_b = np.argsort(-pred_base)
        order_e = np.argsort(-pred_esm2)
        for k in (25, 50, 100):
            pk_b = float(y_bin_int[order_b[:k]].mean())
            pk_e = float(y_bin_int[order_e[:k]].mean())
            pk_rows.append(
                {
                    "threshold": label_name,
                    "n_pos": n_pos,
                    "base_rate": base_rate,
                    "k": k,
                    "baseline_precision_at_k": pk_b,
                    "esm2_precision_at_k": pk_e,
                    "diff_esm2_minus_base": pk_e - pk_b,
                }
            )

    return pd.DataFrame(auc_rows), pd.DataFrame(pk_rows)


def binder_twoway_analysis(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_esm2: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Run two-way cluster bootstrap (82 proteins x 14 compounds) for label > 7.0 ROC-AUC & AP."""
    grid, _, _ = build_grid_index(test_df)
    n_prot, n_comp = grid.shape
    y_bin_int = (y_true > 7.0).astype(int)
    n_pos = int(y_bin_int.sum())
    base_rate = n_pos / len(y_bin_int)

    pt_roc_b = float(roc_auc_score(y_bin_int, pred_base))
    pt_roc_e = float(roc_auc_score(y_bin_int, pred_esm2))
    pt_ap_b = float(average_precision_score(y_bin_int, pred_base))
    pt_ap_e = float(average_precision_score(y_bin_int, pred_esm2))

    rng = np.random.default_rng(seed)
    b_roc, e_roc = np.full(n_resamples, np.nan), np.full(n_resamples, np.nan)
    b_ap, e_ap = np.full(n_resamples, np.nan), np.full(n_resamples, np.nan)
    skipped = 0

    for b in range(n_resamples):
        p_draw = rng.integers(0, n_prot, size=n_prot)
        c_draw = rng.integers(0, n_comp, size=n_comp)
        idx = grid[np.ix_(p_draw, c_draw)].ravel()
        yb = y_bin_int[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            skipped += 1
            continue
        b_roc[b] = roc_auc_score(yb, pred_base[idx])
        e_roc[b] = roc_auc_score(yb, pred_esm2[idx])
        b_ap[b] = average_precision_score(yb, pred_base[idx])
        e_ap[b] = average_precision_score(yb, pred_esm2[idx])

    rows = []
    for metric_name, pt_b, pt_e, arr_b, arr_e in [
        ("ROC-AUC", pt_roc_b, pt_roc_e, b_roc, e_roc),
        ("Average Precision", pt_ap_b, pt_ap_e, b_ap, e_ap),
    ]:
        diff = arr_e - arr_b
        rows.append(
            {
                "scheme": "two_way_cluster (82x14)",
                "threshold": "label > 7.0",
                "n_pos": n_pos,
                "base_rate": base_rate,
                "valid_resamples": n_resamples - skipped,
                "metric": metric_name,
                "baseline_point": pt_b,
                "baseline_ci95_low": float(np.nanpercentile(arr_b, 2.5)),
                "baseline_ci95_high": float(np.nanpercentile(arr_b, 97.5)),
                "esm2_point": pt_e,
                "esm2_ci95_low": float(np.nanpercentile(arr_e, 2.5)),
                "esm2_ci95_high": float(np.nanpercentile(arr_e, 97.5)),
                "diff_point": pt_e - pt_b,
                "diff_ci95_low": float(np.nanpercentile(diff, 2.5)),
                "diff_ci95_high": float(np.nanpercentile(diff, 97.5)),
                "frac_esm2_better": float(np.nanmean(diff > 0)),
            }
        )
    return pd.DataFrame(rows)


def top50_predictions_analysis(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_esm2: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract top-50 predicted pairs for each model and true-positive diversity for top 25/50."""
    base_tbl = pd.DataFrame(
        {
            "protein": test_df["protein_name"].astype(str),
            "compound": test_df["smiles"].astype(str),
            "predicted": pred_base,
            "measured": y_true,
        }
    ).sort_values("predicted", ascending=False, kind="mergesort").head(50).reset_index(drop=True)
    base_tbl.insert(0, "rank", np.arange(1, 51))

    esm2_tbl = pd.DataFrame(
        {
            "protein": test_df["protein_name"].astype(str),
            "compound": test_df["smiles"].astype(str),
            "predicted": pred_esm2,
            "measured": y_true,
        }
    ).sort_values("predicted", ascending=False, kind="mergesort").head(50).reset_index(drop=True)
    esm2_tbl.insert(0, "rank", np.arange(1, 51))

    div_rows = []
    for model_name, tbl in [("ESM-2 (Mean-Pooled)", esm2_tbl), ("Baseline (1D-CNN)", base_tbl)]:
        for k in (25, 50):
            sub = tbl.iloc[:k]
            tp = sub[sub["measured"] > 7.0]
            div_rows.append(
                {
                    "model": model_name,
                    "top_k": k,
                    "true_positives_gt_7": int(len(tp)),
                    "distinct_proteins_in_tp": int(tp["protein"].nunique()),
                    "distinct_compounds_in_tp": int(tp["compound"].nunique()),
                }
            )
    return esm2_tbl, base_tbl, pd.DataFrame(div_rows)


def df_to_md(df: pd.DataFrame, float_fmt: str = ".4f") -> str:
    """Format a DataFrame as a GitHub-flavored markdown table without tabulate."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for c in headers:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append(format(float(v), float_fmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def style_matplotlib() -> None:
    """Configure clean publication-readable matplotlib defaults."""
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def make_figures(
    out_dir: Path,
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_esm2: np.ndarray,
    m_base: dict[str, float],
    m_esm2: dict[str, float],
    per_prot: pd.DataFrame,
    val_base: list[float],
    val_esm2: list[float],
) -> list[str]:
    """Generate the 4 required 300 dpi PNG figures."""
    style_matplotlib()
    created: list[str] = []

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), sharex=True, sharey=True)
    lo = min(y_true.min(), pred_base.min(), pred_esm2.min()) - 0.3
    hi = max(y_true.max(), pred_base.max(), pred_esm2.max()) + 0.3
    for ax, pred, name, m, color in [
        (axes[0], pred_base, "Baseline (1D-CNN)", m_base, "#0F766E"),
        (axes[1], pred_esm2, "ESM-2 (Mean-Pooled)", m_esm2, "#4F46E5"),
    ]:
        ax.scatter(y_true, pred, s=10, alpha=0.35, color=color, edgecolors="none")
        ax.plot([lo, hi], [lo, hi], "--", color="#475569", linewidth=1.0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{name}\nMSE={m['mse']:.4f}, CI={m['ci']:.4f}")
        ax.set_xlabel("Measured pKd")
    axes[0].set_ylabel("Predicted pKd")
    fig.tight_layout()
    p1 = out_dir / "fig1_pred_vs_measured.png"
    fig.savefig(p1)
    plt.close(fig)
    created.append(str(p1))

    res_base = pred_base - y_true
    res_esm2 = pred_esm2 - y_true
    bins = np.linspace(min(res_base.min(), res_esm2.min()), max(res_base.max(), res_esm2.max()), 35)
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.hist(res_base, bins=bins, alpha=0.55, label=f"Baseline (mean={res_base.mean():+.3f})", color="#0F766E")
    ax.hist(res_esm2, bins=bins, alpha=0.50, label=f"ESM-2 (mean={res_esm2.mean():+.3f})", color="#4F46E5")
    ax.axvline(0.0, color="#1E293B", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Residual (Predicted - Measured pKd)")
    ax.set_ylabel("Count")
    ax.set_title("Test Residual Distribution (Davis Fold 0, n=1,148)")
    ax.legend(frameon=False)
    fig.tight_layout()
    p2 = out_dir / "fig2_residual_histograms.png"
    fig.savefig(p2)
    plt.close(fig)
    created.append(str(p2))

    sorted_pp = per_prot.sort_values("mse_diff").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    colors = ["#0F766E" if v < 0 else "#DC2626" for v in sorted_pp["mse_diff"]]
    ax.bar(np.arange(len(sorted_pp)), sorted_pp["mse_diff"], color=colors, width=0.85)
    ax.axhline(0.0, color="#1E293B", linewidth=0.9)
    ax.set_xlabel(f"Proteins sorted by MSE difference (n={len(sorted_pp)})")
    ax.set_ylabel("MSE diff (ESM-2 - Baseline)")
    ax.set_title("Per-Protein MSE Difference (<0 favors ESM-2, >0 favors Baseline)")
    fig.tight_layout()
    p3 = out_dir / "fig3_per_protein_mse_diff.png"
    fig.savefig(p3)
    plt.close(fig)
    created.append(str(p3))

    fig, ax = plt.subplots(figsize=(5.8, 3.3))
    ax.plot(np.arange(len(val_base)), val_base, label=f"Baseline (n={len(val_base)}, best={min(val_base):.4f})", color="#0F766E", linewidth=1.5)
    ax.plot(np.arange(len(val_esm2)), val_esm2, label=f"ESM-2 (n={len(val_esm2)}, best={min(val_esm2):.4f})", color="#4F46E5", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MSE")
    ax.set_title("Validation MSE Curves (Last Run in Each verbose.log)")
    ax.legend(frameon=False)
    fig.tight_layout()
    p4 = out_dir / "fig4_val_mse_curves.png"
    fig.savefig(p4)
    plt.close(fig)
    created.append(str(p4))

    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Baseline vs ESM-2 on Davis fold 0.")
    parser.add_argument("--baseline-preds", type=Path, default=Path("results/smoke_test/davis_preds.csv"))
    parser.add_argument("--esm2-preds", type=Path, default=Path("analysis/in/davis_esm2_preds.csv"))
    parser.add_argument("--train-csv", type=Path, default=Path("model/data/davis_novel_pair/novel_pair_0_train.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("model/data/davis_novel_pair/novel_pair_0_test.csv"))
    parser.add_argument("--baseline-log", type=Path, default=Path("model/results/davis_np_fold0/verbose.log"))
    parser.add_argument("--esm2-log", type=Path, default=Path("analysis/in/esm2_verbose.log"))
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/out"))
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fast-binder",
        action="store_true",
        help="Skip the slow 4-scheme concordance_index bootstrap and run binder two-way + top-50 only.",
    )
    args = parser.parse_args()

    baseline_path = args.baseline_preds
    if not baseline_path.exists():
        fallback = Path("model/results/davis_np_fold0/test_preds.csv")
        if fallback.exists():
            print(f"[INFO] {baseline_path} not found; using full-test baseline predictions at {fallback}")
            baseline_path = fallback
        else:
            raise FileNotFoundError(f"Baseline predictions not found at {baseline_path} or {fallback}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(args.train_csv)
    test_df = pd.read_csv(args.test_csv)
    base_df = pd.read_csv(baseline_path)
    esm2_df = pd.read_csv(args.esm2_preds)

    if len(test_df) != EXPECTED_ROWS or len(base_df) != EXPECTED_ROWS or len(esm2_df) != EXPECTED_ROWS:
        raise RuntimeError(
            f"Row count mismatch: test={len(test_df)}, base={len(base_df)}, esm2={len(esm2_df)} (expected {EXPECTED_ROWS})"
        )

    test_smi = test_df["smiles"].astype(str).str.strip().values
    if not np.array_equal(test_smi, unwrap_smiles(base_df["smiles"])):
        raise RuntimeError("Baseline prediction SMILES order does not match test CSV.")
    if not np.array_equal(test_smi, unwrap_smiles(esm2_df["smiles"])):
        raise RuntimeError("ESM-2 prediction SMILES order does not match test CSV.")

    y_true = test_df["label"].to_numpy(dtype=float)
    pred_base = base_df["label"].to_numpy(dtype=float)
    pred_esm2 = esm2_df["label"].to_numpy(dtype=float)
    train_mean = float(train_df["label"].mean())

    m_base = compute_metrics(y_true, pred_base, train_mean)
    m_esm2 = compute_metrics(y_true, pred_esm2, train_mean)

    if abs(m_base["mse"] - EXPECTED_BASE_MSE) > 1e-4 or abs(m_base["ci"] - EXPECTED_BASE_CI) > 1e-4:
        raise RuntimeError(f"Baseline MSE/CI mismatch: got {m_base['mse']:.4f}/{m_base['ci']:.4f}")
    if abs(m_esm2["mse"] - EXPECTED_ESM2_MSE) > 1e-4 or abs(m_esm2["ci"] - EXPECTED_ESM2_CI) > 1e-4:
        raise RuntimeError(f"ESM-2 MSE/CI mismatch: got {m_esm2['mse']:.4f}/{m_esm2['ci']:.4f}")

    print(
        f"[VERIFIED] n={EXPECTED_ROWS} rows (82 proteins x 14 compounds) | "
        f"Baseline MSE={m_base['mse']:.4f}, CI={m_base['ci']:.4f} | "
        f"ESM-2 MSE={m_esm2['mse']:.4f}, CI={m_esm2['ci']:.4f}"
    )

    # 1. Metrics table
    metrics_df = pd.DataFrame(
        [
            {"model": "Baseline (1D-CNN)", **m_base},
            {"model": "ESM-2 (Mean-Pooled)", **m_esm2},
        ]
    )
    metrics_df.to_csv(args.out_dir / "metrics_table.csv", index=False)
    metrics_md = df_to_md(metrics_df)
    (args.out_dir / "metrics_table.md").write_text(metrics_md + "\n", encoding="utf-8")

    # 2. Cluster & pair-level bootstraps
    if not args.fast_binder:
        boot_df = run_all_bootstraps(test_df, y_true, pred_base, pred_esm2, n_resamples=args.bootstrap_n, seed=args.seed)
        boot_df.to_csv(args.out_dir / "cluster_bootstrap_summary.csv", index=False)
        boot_note = (
            f"Bootstrap over {args.bootstrap_n} resamples (seed={args.seed}).\n"
            "Cluster schemes (protein_cluster, compound_cluster, two_way_cluster) are the MAIN result;\n"
            "the pair-level row ignores 82x14 grid dependence. All reflect test-set sampling noise only, NOT training-seed variance.\n\n"
        )
        boot_md = boot_note + df_to_md(boot_df) + "\n"
        (args.out_dir / "cluster_bootstrap_summary.md").write_text(boot_md, encoding="utf-8")

        # 3. Binder detection (protein-cluster)
        auc_df, pk_df = binder_detection_analysis(
            test_df, y_true, pred_base, pred_esm2, n_resamples=args.bootstrap_n, seed=args.seed
        )
        auc_df.to_csv(args.out_dir / "binder_detection_auc.csv", index=False)
        pk_df.to_csv(args.out_dir / "binder_detection_precision_at_k.csv", index=False)
        binder_md = (
            "### Binder Detection: ROC-AUC & Average Precision (Protein-Cluster Bootstrap 95% CIs)\n\n"
            + df_to_md(auc_df)
            + "\n\n### Binder Detection: Precision@k vs Base Rate\n\n"
            + df_to_md(pk_df)
            + "\n"
        )
        (args.out_dir / "binder_detection.md").write_text(binder_md, encoding="utf-8")
    else:
        boot_md = "(skipped with --fast-binder)"
        binder_md = "(skipped with --fast-binder)"

    # 3b. Binder detection (two-way cluster for label > 7.0)
    tw_binder_df = binder_twoway_analysis(
        test_df, y_true, pred_base, pred_esm2, n_resamples=args.bootstrap_n, seed=args.seed
    )
    tw_binder_df.to_csv(args.out_dir / "binder_detection_twoway.csv", index=False)
    tw_binder_md = df_to_md(tw_binder_df)
    (args.out_dir / "binder_detection_twoway.md").write_text(tw_binder_md + "\n", encoding="utf-8")

    # 3c. Top-50 predicted pairs & TP diversity
    esm2_top50, base_top50, div_df = top50_predictions_analysis(test_df, y_true, pred_base, pred_esm2)
    esm2_top50.to_csv(args.out_dir / "top50_esm2.csv", index=False)
    base_top50.to_csv(args.out_dir / "top50_baseline.csv", index=False)
    div_df.to_csv(args.out_dir / "top50_tp_diversity.csv", index=False)
    top50_md = (
        "### True-Positive (label > 7.0) Diversity in Top 25 & Top 50\n\n"
        + df_to_md(div_df)
        + "\n\n### ESM-2 Top 50 Predicted Pairs\n\n"
        + df_to_md(esm2_top50)
        + "\n\n### Baseline Top 50 Predicted Pairs\n\n"
        + df_to_md(base_top50)
        + "\n"
    )
    (args.out_dir / "top50_summary.md").write_text(top50_md, encoding="utf-8")

    # 4. Per-protein & collapsed RET
    pair_df = pd.DataFrame(
        {
            "protein_name": test_df["protein_name"].astype(str),
            "y_true": y_true,
            "sq_err_base": (pred_base - y_true) ** 2,
            "sq_err_esm2": (pred_esm2 - y_true) ** 2,
        }
    )
    per_prot = (
        pair_df.groupby("protein_name", as_index=False)
        .agg(n=("y_true", "size"), baseline_mse=("sq_err_base", "mean"), esm2_mse=("sq_err_esm2", "mean"))
    )
    per_prot["mse_diff"] = per_prot["esm2_mse"] - per_prot["baseline_mse"]
    per_prot.to_csv(args.out_dir / "per_protein.csv", index=False)

    pair_collapsed = pair_df.copy()
    pair_collapsed["protein_group"] = pair_collapsed["protein_name"].where(
        ~pair_collapsed["protein_name"].isin(RET_VARIANTS), "RET (4 variants collapsed)"
    )
    per_prot_col = (
        pair_collapsed.groupby("protein_group", as_index=False)
        .agg(n=("y_true", "size"), baseline_mse=("sq_err_base", "mean"), esm2_mse=("sq_err_esm2", "mean"))
    )
    per_prot_col["mse_diff"] = per_prot_col["esm2_mse"] - per_prot_col["baseline_mse"]
    per_prot_col.to_csv(args.out_dir / "per_protein_collapsed_ret.csv", index=False)

    share_raw = float((per_prot["mse_diff"] < 0).mean())
    share_col = float((per_prot_col["mse_diff"] < 0).mean())
    ret_row = per_prot_col[per_prot_col["protein_group"] == "RET (4 variants collapsed)"]

    top10_md = (
        f"Uncollapsed proteins: {len(per_prot)} | Share where ESM-2 is better (mse_diff < 0): "
        f"{share_raw:.1%} ({int((per_prot['mse_diff'] < 0).sum())}/{len(per_prot)})\n"
        f"Collapsed RET proteins: {len(per_prot_col)} | Share where ESM-2 is better (mse_diff < 0): "
        f"{share_col:.1%} ({int((per_prot_col['mse_diff'] < 0).sum())}/{len(per_prot_col)})\n\n"
        "### Collapsed RET Group\n\n"
        + df_to_md(ret_row)
        + "\n\n### Top 10 Proteins Where ESM-2 Helps Most (lowest mse_diff)\n\n"
        + df_to_md(per_prot.nsmallest(10, "mse_diff"))
        + "\n\n### Top 10 Proteins Where ESM-2 Hurts Most (highest mse_diff)\n\n"
        + df_to_md(per_prot.nlargest(10, "mse_diff"))
        + "\n"
    )
    (args.out_dir / "per_protein_top10.md").write_text(top10_md, encoding="utf-8")

    # 5. Label-bin breakdown
    bin_rows = []
    for label_name, mask in [
        ("== 5.0", y_true == 5.0),
        ("(5.0, 7.0]", (y_true > 5.0) & (y_true <= 7.0)),
        ("> 7.0", y_true > 7.0),
    ]:
        bin_rows.append(
            {
                "label_bin": label_name,
                "n": int(mask.sum()),
                "baseline_mse": float(mean_squared_error(y_true[mask], pred_base[mask])),
                "esm2_mse": float(mean_squared_error(y_true[mask], pred_esm2[mask])),
                "baseline_mean_pred": float(np.mean(pred_base[mask])),
                "esm2_mean_pred": float(np.mean(pred_esm2[mask])),
            }
        )
    bins_df = pd.DataFrame(bin_rows)
    bins_df.to_csv(args.out_dir / "label_bins.csv", index=False)
    bins_md = df_to_md(bins_df)
    (args.out_dir / "label_bins.md").write_text(bins_md + "\n", encoding="utf-8")

    # 6. Logs & figures
    val_base, base_runs, base_start_line = parse_last_run_val_mse(args.baseline_log)
    val_esm2, esm2_runs, esm2_start_line = parse_last_run_val_mse(args.esm2_log)
    print(f"[LOGS] Baseline last run: {base_runs} 'Epoch 0' markers (last line {base_start_line}), {len(val_base)} epochs.")
    print(f"[LOGS] ESM-2 last run: {esm2_runs} 'Epoch 0' marker (line {esm2_start_line}), {len(val_esm2)} epochs.")

    make_figures(args.out_dir, y_true, pred_base, pred_esm2, m_base, m_esm2, per_prot, val_base, val_esm2)

    print("\n=== 1. METRICS TABLE ===")
    print(metrics_md)
    print("\n=== 2. CLUSTER & PAIR-LEVEL BOOTSTRAP (2,000 resamples) ===")
    print(boot_md)
    print("\n=== 3. BINDER DETECTION ===")
    print(binder_md)
    print("\n=== 3b. BINDER DETECTION TWO-WAY BOOTSTRAP (label > 7.0) ===")
    print(tw_binder_md)
    print("\n=== 3c. TOP 50 PREDICTIONS & TP DIVERSITY ===")
    print(top50_md)
    print("\n=== 4. PER-PROTEIN (WITH COLLAPSED RET) ===")
    print(top10_md)


if __name__ == "__main__":
    main()
