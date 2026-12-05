"""Generate IEEE-sized vector PDF figures, booktabs LaTeX tables, and numbers.tex for BindScope."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error


ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR / "figures"
TAB_DIR = PAPER_DIR / "tables"

SEED = 42
N_RESAMPLES = 2000
RET_VARIANTS = {"RET", "RET(M918T)", "RET(V804L)", "RET(V804M)"}

# Reference paper metrics (Nguyen et al., Bioinformatics 2023) from README.md
PAPER_REFS = {
    "Davis": {"mse": 0.463, "ci": 0.638},
    "KIBA": {"mse": 0.522, "ci": 0.638},
    "Metz": {"mse": 0.658, "ci": 0.675},
    "Davis -> PDBbind": {"mse": 4.612, "ci": 0.532},
}

# Colorblind-safe & grayscale-safe Okabe-Ito palette
C_BASE = "#0072B2"
C_ESM2 = "#D55E00"
C_RET = "#000000"
C_GRAY = "#4D4D4D"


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


def parse_last_run_log(log_path: Path) -> dict:
    """Extract validation MSE curve and parameter count from the last run in verbose.log."""
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    ep0_indices = [i for i, line in enumerate(lines) if re.match(r"^\s*Epoch 0\b", line)]
    if not ep0_indices:
        raise ValueError(f"No 'Epoch 0' marker found in {log_path}")

    start_idx = ep0_indices[-1]
    val_mses = []
    for line in lines[start_idx:]:
        m = re.search(r"Validation mse\s*=\s*([0-9]+(?:\.[0-9]+)?)", line)
        if m:
            val_mses.append(float(m.group(1)))

    n_params = None
    for line in lines[max(0, start_idx - 40) : start_idx]:
        m = re.search(r"Number of parameters\s*=\s*([0-9,]+)", line)
        if m:
            n_params = int(m.group(1).replace(",", ""))

    best_idx = int(np.argmin(val_mses))
    return {
        "val_mses": val_mses,
        "n_epochs": len(val_mses),
        "n_runs": len(ep0_indices),
        "best_val_mse": float(val_mses[best_idx]),
        "best_epoch": best_idx,
        "n_params": n_params,
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, train_mean: float) -> dict[str, float]:
    """Compute regression and correlation metrics."""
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
    """Build (n_prot, n_comp) row-index matrix plus protein and compound index lists."""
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


def run_bootstraps(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_esm2: np.ndarray,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> pd.DataFrame:
    """Run protein-cluster, compound-cluster, two-way cluster, and pair-level bootstraps."""
    grid, prot_groups, comp_groups = build_grid_index(test_df)
    n_prot, n_comp = grid.shape
    n_pairs = len(y_true)

    rng_prot = np.random.default_rng(seed)
    rng_comp = np.random.default_rng(seed)
    rng_two = np.random.default_rng(seed)
    rng_pair = np.random.default_rng(seed)

    schemes = [
        ("protein_cluster (n=82)", lambda: np.concatenate([prot_groups[p] for p in rng_prot.integers(0, n_prot, size=n_prot)])),
        ("compound_cluster (n=14)", lambda: np.concatenate([comp_groups[c] for c in rng_comp.integers(0, n_comp, size=n_comp)])),
        ("two_way_cluster (82x14)", lambda: grid[np.ix_(rng_two.integers(0, n_prot, size=n_prot), rng_two.integers(0, n_comp, size=n_comp))].ravel()),
        ("pair-level, ignores dependence", lambda: rng_pair.integers(0, n_pairs, size=n_pairs)),
    ]

    all_rows = []
    for scheme_name, gen in schemes:
        b_mse, e_mse = np.empty(n_resamples), np.empty(n_resamples)
        b_ci, e_ci = np.empty(n_resamples), np.empty(n_resamples)
        b_sp, e_sp = np.empty(n_resamples), np.empty(n_resamples)
        b_pe, e_pe = np.empty(n_resamples), np.empty(n_resamples)

        for b in range(n_resamples):
            idx = gen()
            yt, pb, pe = y_true[idx], pred_base[idx], pred_esm2[idx]
            b_mse[b] = mean_squared_error(yt, pb)
            e_mse[b] = mean_squared_error(yt, pe)
            b_ci[b] = concordance_index(yt, pb)
            e_ci[b] = concordance_index(yt, pe)
            b_sp[b] = spearmanr(yt, pb).statistic
            e_sp[b] = spearmanr(yt, pe).statistic
            b_pe[b] = pearsonr(yt, pb).statistic
            e_pe[b] = pearsonr(yt, pe).statistic

        for metric, ba, ea, direction in [
            ("MSE", b_mse, e_mse, "lower"),
            ("CI", b_ci, e_ci, "higher"),
            ("Spearman", b_sp, e_sp, "higher"),
            ("Pearson", b_pe, e_pe, "higher"),
        ]:
            diff = ea - ba
            frac_better = float(np.nanmean(diff < 0)) if direction == "lower" else float(np.nanmean(diff > 0))
            all_rows.append(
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
    return pd.DataFrame(all_rows)


def compute_label_bins(y_true: np.ndarray, pred_base: np.ndarray, pred_esm2: np.ndarray) -> pd.DataFrame:
    """Compute MSE and mean prediction across Davis affinity bins."""
    bins = [
        ("== 5.0", y_true == 5.0),
        ("(5.0, 7.0]", (y_true > 5.0) & (y_true <= 7.0)),
        ("> 7.0", y_true > 7.0),
    ]
    rows = []
    for name, mask in bins:
        rows.append(
            {
                "label_bin": name,
                "n": int(mask.sum()),
                "pct": 100.0 * float(mask.mean()),
                "baseline_mse": float(mean_squared_error(y_true[mask], pred_base[mask])),
                "esm2_mse": float(mean_squared_error(y_true[mask], pred_esm2[mask])),
                "baseline_mean_pred": float(pred_base[mask].mean()),
                "esm2_mean_pred": float(pred_esm2[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def compute_reproduction_table() -> pd.DataFrame:
    """Recompute Ours MSE and CI from raw prediction CSVs for Davis, KIBA, Metz, and PDBbind."""
    configs = [
        ("Davis", "model/data/davis_novel_pair/novel_pair_0_test.csv", "model/results/davis_np_fold0/test_preds.csv"),
        ("KIBA", "model/data/kiba_novel_pair/novel_pair_0_test.csv", "model/results/kiba_np_fold0/test_preds.csv"),
        ("Metz", "model/data/metz_novel_pair/novel_pair_0_test.csv", "model/results/metz_np_fold0/test_preds.csv"),
        ("Davis -> PDBbind", "model/data/pdbbind/pdbbind_test_clean.csv", "model/results/davis_np_fold0/pdbbind_preds_all.csv"),
    ]
    rows = []
    for setting, gt_rel, pr_rel in configs:
        gt = pd.read_csv(ROOT / gt_rel)
        pr = pd.read_csv(ROOT / pr_rel)
        assert len(gt) == len(pr), f"Row mismatch for {setting}: {len(gt)} vs {len(pr)}"
        y = gt["label"].to_numpy(dtype=float)
        p = pr["label"].to_numpy(dtype=float)
        rows.append(
            {
                "setting": setting,
                "n": len(gt),
                "ours_mse": float(mean_squared_error(y, p)),
                "paper_mse": PAPER_REFS[setting]["mse"],
                "ours_ci": float(concordance_index(y, p)),
                "paper_ci": PAPER_REFS[setting]["ci"],
                "source": pr_rel,
            }
        )
    return pd.DataFrame(rows)


def style_ieee() -> None:
    """Configure IEEE-compliant vector PDF styling (fonts >= 7 pt, Type 42 fonts)."""
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def make_figures(
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_esm2: np.ndarray,
    m_base: dict[str, float],
    m_esm2: dict[str, float],
    boot_df: pd.DataFrame,
    per_prot: pd.DataFrame,
    bins_df: pd.DataFrame,
    log_base: dict,
    log_esm2: dict,
) -> list[Path]:
    """Generate F1-F4 as vector PDFs at IEEE single (3.5 in) and double (7.16 in) widths."""
    style_ieee()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # F1: Forest plot of paired differences (3.5 in single column)
    metrics_order = ["MSE", "CI", "Spearman"]
    pt_diffs = {
        "MSE": m_esm2["mse"] - m_base["mse"],
        "CI": m_esm2["ci"] - m_base["ci"],
        "Spearman": m_esm2["spearman"] - m_base["spearman"],
    }
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    y_pos = np.arange(len(metrics_order))[::-1]
    for idx, metric in enumerate(metrics_order):
        y = y_pos[idx]
        tw = boot_df[(boot_df["scheme"] == "two_way_cluster (82x14)") & (boot_df["metric"] == metric)].iloc[0]
        pl = boot_df[(boot_df["scheme"] == "pair-level, ignores dependence") & (boot_df["metric"] == metric)].iloc[0]
        pt = pt_diffs[metric]

        # Two-way cluster CI: solid filled marker + solid thick bar
        ax.errorbar(
            pt,
            y + 0.13,
            xerr=[[pt - tw["diff_ci95_low"]], [tw["diff_ci95_high"] - pt]],
            fmt="o",
            color=C_BASE,
            ecolor=C_BASE,
            elinewidth=1.8,
            capsize=3.0,
            markersize=4.8,
            label="Two-way cluster (82x14)" if idx == 0 else None,
        )
        # Pair-level CI: hollow square marker + dashed thin bar
        eb = ax.errorbar(
            pt,
            y - 0.13,
            xerr=[[pt - pl["diff_ci95_low"]], [pl["diff_ci95_high"] - pt]],
            fmt="s",
            color=C_ESM2,
            ecolor=C_ESM2,
            mfc="white",
            mew=1.2,
            elinewidth=1.1,
            capsize=2.5,
            markersize=4.5,
            label="Pair-level (naive)" if idx == 0 else None,
        )
        eb[-1][0].set_linestyle("--")

    ax.axvline(0.0, color=C_GRAY, linestyle=":", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(["MSE\n(<0 favors ESM-2)", "CI\n(>0 favors ESM-2)", "Spearman\n(>0 favors ESM-2)"])
    ax.set_xlabel("Paired difference (ESM-2 - Baseline, 95% CI)")
    ax.set_xlim(-0.12, 0.25)
    ax.set_ylim(-0.5, 2.55)
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        ncol=2,
        frameon=True,
        framealpha=0.9,
        edgecolor="#CCCCCC",
    )
    fig.tight_layout()
    p1 = FIG_DIR / "fig1_forest_diffs.pdf"
    fig.savefig(p1)
    plt.close(fig)
    created.append(p1)

    # F2: Predicted vs measured, two panels (7.16 in double column)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.15), sharex=True, sharey=True)
    lo = min(y_true.min(), pred_base.min(), pred_esm2.min()) - 0.25
    hi = max(y_true.max(), pred_base.max(), pred_esm2.max()) + 0.25
    for ax, pred, title, m, color, marker in [
        (axes[0], pred_base, "Baseline (1D-CNN)", m_base, C_BASE, "o"),
        (axes[1], pred_esm2, "ESM-2 (Mean-Pooled)", m_esm2, C_ESM2, "^"),
    ]:
        ax.scatter(y_true, pred, s=9, alpha=0.35, color=color, marker=marker, edgecolors="none", rasterized=False)
        ax.plot([lo, hi], [lo, hi], "--", color=C_GRAY, linewidth=1.0, label="y = x")
        ax.axvline(5.0, color="#999999", linestyle=":", linewidth=0.9, label="pKd = 5.0 floor (80.3%)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{title}\nMSE={m['mse']:.4f}, CI={m['ci']:.4f}, rho={m['spearman']:.3f}")
        ax.set_xlabel("Measured pKd")
        ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="#CCCCCC")
    axes[0].set_ylabel("Predicted pKd")
    fig.tight_layout()
    p2 = FIG_DIR / "fig2_pred_vs_measured.pdf"
    fig.savefig(p2)
    plt.close(fig)
    created.append(p2)

    # F3: Per-protein MSE diff with RET flagged + Label-bin MSE bars (3.5 in single column, stacked 2x1)
    fig, (ax_l, ax_r) = plt.subplots(2, 1, figsize=(3.5, 4.4), gridspec_kw={"height_ratios": [1.05, 1.0]})
    sorted_pp = per_prot.sort_values("mse_diff").reset_index(drop=True)
    is_ret = sorted_pp["protein_name"].isin(RET_VARIANTS)
    bar_colors = []
    for _, row in sorted_pp.iterrows():
        if row["protein_name"] in RET_VARIANTS:
            bar_colors.append(C_RET)
        elif row["mse_diff"] < 0:
            bar_colors.append(C_BASE)
        else:
            bar_colors.append(C_ESM2)

    x_idx = np.arange(len(sorted_pp))
    ax_l.bar(x_idx, sorted_pp["mse_diff"], color=bar_colors, width=0.82)
    ax_l.axhline(0.0, color=C_GRAY, linewidth=0.9)
    ret_idx = x_idx[is_ret.to_numpy()]
    ret_vals = sorted_pp.loc[is_ret, "mse_diff"].to_numpy()
    ax_l.scatter(ret_idx, ret_vals - 0.08, marker="D", s=18, color=C_RET, zorder=5, label="RET variants (4)")
    ax_l.set_xlabel("Test proteins sorted by MSE diff (n = 82)")
    ax_l.set_ylabel("MSE diff (ESM-2 - Baseline)")
    ax_l.set_title("Per-Protein MSE Difference (<0 favors ESM-2)")
    ax_l.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="#CCCCCC")

    bx = np.arange(len(bins_df))
    w = 0.36
    b1 = ax_r.bar(bx - w / 2, bins_df["baseline_mse"], width=w, color=C_BASE, label="Baseline (1D-CNN)")
    b2 = ax_r.bar(bx + w / 2, bins_df["esm2_mse"], width=w, color=C_ESM2, hatch="///", edgecolor="#222222", linewidth=0.5, label="ESM-2 (35M)")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax_r.text(rect.get_x() + rect.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax_r.set_xticks(bx)
    ax_r.set_xticklabels([f"{r['label_bin']}\n(n={int(r['n'])})" for _, r in bins_df.iterrows()])
    ax_r.set_ylabel("Mean Squared Error (MSE)")
    ax_r.set_ylim(0, max(bins_df["baseline_mse"].max(), bins_df["esm2_mse"].max()) * 1.16)
    ax_r.set_title("Label-Bin MSE Breakdown")
    ax_r.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="#CCCCCC")
    fig.tight_layout()
    p3 = FIG_DIR / "fig3_protein_and_bins.pdf"
    fig.savefig(p3)
    plt.close(fig)
    created.append(p3)

    # F4: Validation MSE curves (3.5 in single column)
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    eb = np.arange(log_base["n_epochs"])
    ee = np.arange(log_esm2["n_epochs"])
    ax.plot(eb, log_base["val_mses"], color=C_BASE, linestyle="-", linewidth=1.4, label=f"Baseline ({log_base['n_epochs']} epochs, best={log_base['best_val_mse']:.3f})")
    ax.plot(ee, log_esm2["val_mses"], color=C_ESM2, linestyle="--", linewidth=1.4, label=f"ESM-2 ({log_esm2['n_epochs']} epochs, best={log_esm2['best_val_mse']:.3f})")
    ax.scatter([log_base["best_epoch"]], [log_base["best_val_mse"]], color=C_BASE, marker="o", s=24, zorder=5)
    ax.scatter([log_esm2["best_epoch"]], [log_esm2["best_val_mse"]], color=C_ESM2, marker="^", s=26, zorder=5)
    ax.set_xlabel("Epoch (0-indexed, last run in verbose.log)")
    ax.set_ylabel("Validation MSE")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="#CCCCCC")
    fig.tight_layout()
    p4 = FIG_DIR / "fig4_val_mse_curves.pdf"
    fig.savefig(p4)
    plt.close(fig)
    created.append(p4)

    return created


def write_tables(
    repro_df: pd.DataFrame,
    m_base: dict[str, float],
    m_esm2: dict[str, float],
    log_base: dict,
    log_esm2: dict,
    bins_df: pd.DataFrame,
    boot_df: pd.DataFrame,
) -> list[Path]:
    """Write booktabs LaTeX tables T1-T4."""
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # T1: Reproduction vs paper
    t1_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Single-fold Perceiver CPI baseline reproduction versus original paper (5-fold, 3-model ensemble, 150 epochs).}",
        r"\label{tab:reproduction}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Setting & Ours MSE $\downarrow$ & Paper MSE $\downarrow$ & Ours CI $\uparrow$ & Paper CI $\uparrow$ \\",
        r"\midrule",
    ]
    for _, r in repro_df.iterrows():
        s = r["setting"].replace("->", r"$\rightarrow$")
        t1_lines.append(f"{s} & {r['ours_mse']:.3f} & {r['paper_mse']:.3f} & {r['ours_ci']:.3f} & {r['paper_ci']:.3f} \\\\")
    t1_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    p1 = TAB_DIR / "t1_reproduction_vs_paper.tex"
    p1.write_text("\n".join(t1_lines) + "\n", encoding="utf-8")
    created.append(p1)

    # T2: Davis ablation
    t2_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Davis novel-pair fold 0 ablation ($n=1{,}148$; $82\times 14$ grid). Best validation MSE is an optimistic best-of-$N$ statistic.}",
        r"\label{tab:davis_ablation}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Model & Test MSE $\downarrow$ & Test CI $\uparrow$ & Spearman $\uparrow$ & Pearson $\uparrow$ & Best Val MSE (best-of-$N$) \\",
        r"\midrule",
        f"Baseline (1D-CNN) & {m_base['mse']:.4f} & {m_base['ci']:.4f} & {m_base['spearman']:.4f} & {m_base['pearson']:.4f} & {log_base['best_val_mse']:.4f} ($N={log_base['n_epochs']}$) \\\\",
        f"ESM-2 (Mean-Pooled) & {m_esm2['mse']:.4f} & {m_esm2['ci']:.4f} & {m_esm2['spearman']:.4f} & {m_esm2['pearson']:.4f} & {log_esm2['best_val_mse']:.4f} ($N={log_esm2['n_epochs']}$) \\\\",
        r"\midrule",
        f"Constant-train-mean & {m_base['const_train_mean_mse']:.4f} & -- & -- & -- & -- \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    p2 = TAB_DIR / "t2_davis_ablation.tex"
    p2.write_text("\n".join(t2_lines) + "\n", encoding="utf-8")
    created.append(p2)

    # T3: Label bins
    t3_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Davis fold 0 test error and mean prediction across measured $\mathrm{p}K_d$ bins.}",
        r"\label{tab:label_bins}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Label Bin & $n$ & Share (\%) & Base MSE & ESM-2 MSE & Base Mean & ESM-2 Mean \\",
        r"\midrule",
    ]
    for _, r in bins_df.iterrows():
        lbl = f"${r['label_bin']}$"
        t3_lines.append(
            f"{lbl} & {int(r['n'])} & {r['pct']:.1f} & {r['baseline_mse']:.4f} & {r['esm2_mse']:.4f} & {r['baseline_mean_pred']:.4f} & {r['esm2_mean_pred']:.4f} \\\\"
        )
    t3_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    p3 = TAB_DIR / "t3_label_bins.tex"
    p3.write_text("\n".join(t3_lines) + "\n", encoding="utf-8")
    created.append(p3)

    # T4: Bootstrap (all 4 schemes x 4 metrics)
    scheme_labels = {
        "two_way_cluster (82x14)": r"Two-way cluster ($82\times 14$)",
        "protein_cluster (n=82)": r"Protein cluster ($n=82$)",
        "compound_cluster (n=14)": r"Compound cluster ($n=14$)",
        "pair-level, ignores dependence": r"Pair-level (naive)",
    }
    t4_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Paired bootstrap differences ($\text{ESM-2} - \text{Baseline}$, 2{,}000 resamples, seed 42) across resampling schemes.}",
        r"\label{tab:bootstrap}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Scheme & Metric & Boot Mean Diff & 95\% CI & \% ESM-2 Better \\",
        r"\midrule",
    ]
    for s_key in ["two_way_cluster (82x14)", "protein_cluster (n=82)", "compound_cluster (n=14)", "pair-level, ignores dependence"]:
        sub = boot_df[boot_df["scheme"] == s_key]
        for i, (_, r) in enumerate(sub.iterrows()):
            s_tex = scheme_labels[s_key] if i == 0 else ""
            t4_lines.append(
                f"{s_tex} & {r['metric']} & {r['diff_esm2_minus_base_mean']:+.4f} & [{r['diff_ci95_low']:+.4f}, {r['diff_ci95_high']:+.4f}] & {100.0 * r['frac_esm2_better']:.1f}\\% \\\\"
            )
        if s_key != "pair-level, ignores dependence":
            t4_lines.append(r"\midrule")
    t4_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    p4 = TAB_DIR / "t4_bootstrap.tex"
    p4.write_text("\n".join(t4_lines) + "\n", encoding="utf-8")
    created.append(p4)

    return created


def write_numbers_tex(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    repro_df: pd.DataFrame,
    m_base: dict[str, float],
    m_esm2: dict[str, float],
    log_base: dict,
    log_esm2: dict,
    bins_df: pd.DataFrame,
    boot_df: pd.DataFrame,
    per_prot: pd.DataFrame,
    base_args: dict,
) -> Path:
    """Write paper/numbers.tex with \\newcommand macros for every reported number."""
    n_prot = test_df["protein_name"].nunique()
    n_comp = test_df["smiles"].nunique()
    ret_sub = per_prot[per_prot["protein_name"].isin(RET_VARIANTS)]

    macros: list[tuple[str, str]] = [
        ("DavisTrainN", f"{len(train_df):,}"),
        ("DavisTestN", f"{len(test_df):,}"),
        ("DavisTestProteins", str(n_prot)),
        ("DavisTestCompounds", str(n_comp)),
        ("DavisTrainMean", f"{train_df['label'].mean():.4f}"),
        ("ConstMeanMSE", f"{m_base['const_train_mean_mse']:.4f}"),
        ("BaseSeqLen", str(base_args["sequence_length"])),
        ("BaseBatchSize", str(base_args["batch_size"])),
        ("BaseHiddenSize", str(base_args["hidden_size"])),
        ("BaseDropout", f"{base_args['dropout']:.1f}"),
        ("BaseEpochsLogged", str(log_base["n_epochs"])),
        ("EsmEpochsLogged", str(log_esm2["n_epochs"])),
        ("BaseParams", f"{log_base['n_params']:,}"),
        ("EsmParams", f"{log_esm2['n_params']:,}"),
        ("BaseBestValMSE", f"{log_base['best_val_mse']:.4f}"),
        ("BaseBestValEpoch", str(log_base["best_epoch"])),
        ("EsmBestValMSE", f"{log_esm2['best_val_mse']:.4f}"),
        ("EsmBestValEpoch", str(log_esm2["best_epoch"])),
        ("BaseDavisMSE", f"{m_base['mse']:.4f}"),
        ("BaseDavisCI", f"{m_base['ci']:.4f}"),
        ("BaseDavisSpearman", f"{m_base['spearman']:.4f}"),
        ("BaseDavisPearson", f"{m_base['pearson']:.4f}"),
        ("BaseDavisBias", f"{m_base['mean_bias']:+.4f}"),
        ("BaseDavisPredStd", f"{m_base['pred_std']:.4f}"),
        ("EsmDavisMSE", f"{m_esm2['mse']:.4f}"),
        ("EsmDavisCI", f"{m_esm2['ci']:.4f}"),
        ("EsmDavisSpearman", f"{m_esm2['spearman']:.4f}"),
        ("EsmDavisPearson", f"{m_esm2['pearson']:.4f}"),
        ("EsmDavisBias", f"{m_esm2['mean_bias']:+.4f}"),
        ("EsmDavisPredStd", f"{m_esm2['pred_std']:.4f}"),
        ("DiffDavisMSE", f"{m_esm2['mse'] - m_base['mse']:+.4f}"),
        ("DiffDavisCI", f"{m_esm2['ci'] - m_base['ci']:+.4f}"),
        ("DiffDavisSpearman", f"{m_esm2['spearman'] - m_base['spearman']:+.4f}"),
        ("DiffDavisPearson", f"{m_esm2['pearson'] - m_base['pearson']:+.4f}"),
        ("BootResamples", f"{N_RESAMPLES:,}"),
        ("BootSeed", str(SEED)),
        ("ProtEsmWinCount", str(int((per_prot["mse_diff"] < 0).sum()))),
        ("ProtEsmWinPct", f"{100.0 * (per_prot['mse_diff'] < 0).mean():.1f}"),
        ("RetVariantCount", str(len(ret_sub))),
        ("RetMeanMseDiff", f"{ret_sub['mse_diff'].mean():+.4f}"),
    ]

    for _, r in repro_df.iterrows():
        key = re.sub(r"[^A-Za-z]", "", r["setting"].replace("Davis -> PDBbind", "Pdbbind"))
        macros.extend(
            [
                (f"Repro{key}N", f"{int(r['n']):,}"),
                (f"Repro{key}OursMSE", f"{r['ours_mse']:.3f}"),
                (f"Repro{key}PaperMSE", f"{r['paper_mse']:.3f}"),
                (f"Repro{key}OursCI", f"{r['ours_ci']:.3f}"),
                (f"Repro{key}PaperCI", f"{r['paper_ci']:.3f}"),
            ]
        )

    bin_keys = {"== 5.0": "Floor", "(5.0, 7.0]": "Mid", "> 7.0": "High"}
    for _, r in bins_df.iterrows():
        bk = bin_keys[r["label_bin"]]
        macros.extend(
            [
                (f"Bin{bk}N", str(int(r["n"]))),
                (f"Bin{bk}Pct", f"{r['pct']:.1f}"),
                (f"Bin{bk}BaseMSE", f"{r['baseline_mse']:.4f}"),
                (f"Bin{bk}EsmMSE", f"{r['esm2_mse']:.4f}"),
            ]
        )

    scheme_keys = {
        "two_way_cluster (82x14)": "TwoWay",
        "protein_cluster (n=82)": "Prot",
        "compound_cluster (n=14)": "Comp",
        "pair-level, ignores dependence": "Pair",
    }
    for _, r in boot_df.iterrows():
        sk = scheme_keys[r["scheme"]]
        mk = r["metric"]
        macros.extend(
            [
                (f"Boot{sk}{mk}Diff", f"{r['diff_esm2_minus_base_mean']:+.4f}"),
                (f"Boot{sk}{mk}Low", f"{r['diff_ci95_low']:+.4f}"),
                (f"Boot{sk}{mk}High", f"{r['diff_ci95_high']:+.4f}"),
                (f"Boot{sk}{mk}PctBetter", f"{100.0 * r['frac_esm2_better']:.1f}"),
            ]
        )

    lines = ["% Auto-generated by paper/make_paper_assets.py; do not edit manually."]
    for name, val in macros:
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    out_path = PAPER_DIR / "numbers.tex"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    train_df = pd.read_csv(ROOT / "model/data/davis_novel_pair/novel_pair_0_train.csv")
    test_df = pd.read_csv(ROOT / "model/data/davis_novel_pair/novel_pair_0_test.csv")
    base_df = pd.read_csv(ROOT / "model/results/davis_np_fold0/test_preds.csv")
    esm2_df = pd.read_csv(ROOT / "analysis/in/davis_esm2_preds.csv")
    base_args = json.loads((ROOT / "tests/baseline_args.json").read_text(encoding="utf-8"))

    # Strict row-alignment assertions
    assert len(test_df) == 1148, f"Expected 1148 test rows, got {len(test_df)}"
    assert len(base_df) == 1148 and len(esm2_df) == 1148, "Prediction row count mismatch"
    assert np.array_equal(test_df["smiles"].astype(str).str.strip(), unwrap_smiles(base_df["smiles"]))
    assert np.array_equal(test_df["smiles"].astype(str).str.strip(), unwrap_smiles(esm2_df["smiles"]))

    n_prot = test_df["protein_name"].nunique()
    n_comp = test_df["smiles"].nunique()
    assert n_prot == 82 and n_comp == 14, f"Expected 82x14 grid, got {n_prot}x{n_comp}"

    y_true = test_df["label"].to_numpy(dtype=float)
    pred_base = base_df["label"].to_numpy(dtype=float)
    pred_esm2 = esm2_df["label"].to_numpy(dtype=float)
    train_mean = float(train_df["label"].mean())

    m_base = compute_metrics(y_true, pred_base, train_mean)
    m_esm2 = compute_metrics(y_true, pred_esm2, train_mean)
    bins_df = compute_label_bins(y_true, pred_base, pred_esm2)
    boot_df = run_bootstraps(test_df, y_true, pred_base, pred_esm2, n_resamples=N_RESAMPLES, seed=SEED)
    repro_df = compute_reproduction_table()

    log_base = parse_last_run_log(ROOT / "model/results/davis_np_fold0/verbose.log")
    log_esm2 = parse_last_run_log(ROOT / "analysis/in/esm2_verbose.log")

    # Known-value assertions (fail loudly on mismatch)
    assert abs(m_base["mse"] - 0.4369) < 5e-5, f"Baseline MSE mismatch: {m_base['mse']}"
    assert abs(m_esm2["mse"] - 0.4982) < 5e-5, f"ESM-2 MSE mismatch: {m_esm2['mse']}"
    assert abs(m_base["ci"] - 0.6117) < 5e-5, f"Baseline CI mismatch: {m_base['ci']}"
    assert abs(m_esm2["ci"] - 0.6408) < 5e-5, f"ESM-2 CI mismatch: {m_esm2['ci']}"
    assert round(m_base["spearman"], 3) == 0.172, f"Baseline Spearman mismatch: {m_base['spearman']}"
    assert round(m_esm2["spearman"], 3) == 0.216, f"ESM-2 Spearman mismatch: {m_esm2['spearman']}"
    assert abs(m_base["const_train_mean_mse"] - 0.4975) < 5e-5, f"Const-mean MSE mismatch: {m_base['const_train_mean_mse']}"
    floor_n = int(bins_df.loc[bins_df["label_bin"] == "== 5.0", "n"].iloc[0])
    assert floor_n == 922, f"Expected 922 floor pairs, got {floor_n}"

    # Cross-check against analysis/out/*.csv
    ref_metrics = pd.read_csv(ROOT / "analysis/out/metrics_table.csv")
    assert np.isclose(ref_metrics.loc[0, "mse"], m_base["mse"], atol=1e-9)
    assert np.isclose(ref_metrics.loc[1, "mse"], m_esm2["mse"], atol=1e-9)
    ref_bins = pd.read_csv(ROOT / "analysis/out/label_bins.csv")
    assert np.allclose(ref_bins["baseline_mse"], bins_df["baseline_mse"], atol=1e-9)
    ref_boot = pd.read_csv(ROOT / "analysis/out/cluster_bootstrap_summary.csv")
    assert np.allclose(ref_boot["diff_ci95_low"], boot_df["diff_ci95_low"], atol=1e-9)
    assert np.allclose(ref_boot["diff_ci95_high"], boot_df["diff_ci95_high"], atol=1e-9)

    per_prot = pd.DataFrame(
        {
            "protein_name": test_df["protein_name"].astype(str),
            "sq_err_base": (pred_base - y_true) ** 2,
            "sq_err_esm2": (pred_esm2 - y_true) ** 2,
        }
    ).groupby("protein_name", as_index=False).agg(baseline_mse=("sq_err_base", "mean"), esm2_mse=("sq_err_esm2", "mean"))
    per_prot["mse_diff"] = per_prot["esm2_mse"] - per_prot["baseline_mse"]

    figs = make_figures(y_true, pred_base, pred_esm2, m_base, m_esm2, boot_df, per_prot, bins_df, log_base, log_esm2)
    tabs = write_tables(repro_df, m_base, m_esm2, log_base, log_esm2, bins_df, boot_df)
    nums = write_numbers_tex(train_df, test_df, repro_df, m_base, m_esm2, log_base, log_esm2, bins_df, boot_df, per_prot, base_args)

    print("ASSERTIONS PASSED:")
    print(f"  Grid: {n_prot} proteins x {n_comp} compounds = {len(test_df)} pairs (floor == 5.0: {floor_n})")
    print(f"  Baseline Davis: MSE={m_base['mse']:.4f}, CI={m_base['ci']:.4f}, Spearman={m_base['spearman']:.4f}")
    print(f"  ESM-2 Davis:    MSE={m_esm2['mse']:.4f}, CI={m_esm2['ci']:.4f}, Spearman={m_esm2['spearman']:.4f}")
    print(f"  Const-mean MSE: {m_base['const_train_mean_mse']:.4f}")
    print(f"  Cross-check vs analysis/out/*.csv: exact match (atol=1e-9)")
    print("GENERATED FILES:")
    for p in [*figs, *tabs, nums]:
        print(f"  {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
