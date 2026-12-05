"""Generate architecture/ablation diagram (fig0), Davis pKd histogram (fig5), and extra macros."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "paper" / "figures"
TAB_DIR = ROOT / "paper" / "tables"
NUMBERS_PATH = ROOT / "paper" / "numbers.tex"

C_BASE = "#0072B2"
C_ESM2 = "#D55E00"
C_NEUT = "#333333"


def style_ieee() -> None:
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


def draw_box(ax, x, y, w, h, text, fc="#F5F7FA", ec="#333333", lw=0.9, ls="-", text_color="#111111", fontsize=7.5):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=text_color)


def make_fig0_architecture() -> Path:
    style_ieee()
    fig, ax = plt.subplots(figsize=(7.16, 2.55))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    # Shared compound pathway (top)
    draw_box(ax, 0.15, 2.45, 1.45, 0.75, "Compound\nSMILES", fc="#EEF2F6", ec=C_NEUT)
    draw_box(ax, 1.95, 2.85, 1.75, 0.55, "ECFP (2048-bit)\nLinear(2048, 300)", fc="#EEF2F6", ec=C_NEUT)
    draw_box(ax, 1.95, 2.15, 1.75, 0.55, "Mol Graph -> D-MPNN\n(depth=3, 300-d)", fc="#EEF2F6", ec=C_NEUT)
    draw_box(ax, 4.10, 2.45, 1.85, 0.75, "Compound Cross-Attn\n(ECFP x D-MPNN)", fc="#E8F1F8", ec=C_BASE)

    # Swapped protein pathway (bottom)
    draw_box(ax, 0.15, 0.65, 1.35, 0.85, "Protein Seq\n(trunc. <= 500 aa)", fc="#EEF2F6", ec=C_NEUT)
    draw_box(ax, 1.80, 1.15, 4.25, 0.72, "Baseline (1D-CNN, 4,672,073 params)\nTAPE UniRep (vocab 31) -> Emb(128)\n-> Conv1d+GLU (3x, k=7) -> FC(8192, 300)", fc="#E8F1F8", ec=C_BASE, lw=1.1, fontsize=7.0)
    draw_box(ax, 1.80, 0.18, 4.25, 0.78, "Ablation (ESM-2, 1,476,361 params)\nFrozen esm2_t12_35M_UR50D -> fp16 Cache (480-d)\n-> LayerNorm+Linear(480,300)+Drop -> Mean Pool", fc="#FDF0E6", ec=C_ESM2, lw=1.1, ls="--", fontsize=7.0)

    # Fusion & head (right)
    draw_box(ax, 6.40, 1.40, 1.85, 0.90, "Nested Cross-Attn\n(CAB)\nCompound x Protein", fc="#EEF2F6", ec=C_NEUT)
    draw_box(ax, 8.60, 1.50, 1.20, 0.70, "MLP Head\n-> pKd", fc="#EEF2F6", ec=C_NEUT)

    arrow_kw = dict(arrowstyle="->", color=C_NEUT, lw=0.9, shrinkA=2, shrinkB=2)
    ax.annotate("", xy=(1.95, 3.12), xytext=(1.60, 2.90), arrowprops=arrow_kw)
    ax.annotate("", xy=(1.95, 2.42), xytext=(1.60, 2.75), arrowprops=arrow_kw)
    ax.annotate("", xy=(4.10, 2.95), xytext=(3.70, 3.12), arrowprops=arrow_kw)
    ax.annotate("", xy=(4.10, 2.70), xytext=(3.70, 2.42), arrowprops=arrow_kw)

    ax.annotate("", xy=(1.80, 1.50), xytext=(1.50, 1.20), arrowprops=dict(arrowstyle="->", color=C_BASE, lw=1.0))
    ax.annotate("", xy=(1.80, 0.58), xytext=(1.50, 0.90), arrowprops=dict(arrowstyle="->", color=C_ESM2, lw=1.0, ls="--"))

    ax.annotate("", xy=(6.40, 2.05), xytext=(5.95, 2.80), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.40, 1.75), xytext=(6.05, 1.50), arrowprops=dict(arrowstyle="->", color=C_BASE, lw=1.0))
    ax.annotate("", xy=(6.40, 1.60), xytext=(6.05, 0.58), arrowprops=dict(arrowstyle="->", color=C_ESM2, lw=1.0, ls="--"))
    ax.annotate("", xy=(8.60, 1.85), xytext=(8.25, 1.85), arrowprops=arrow_kw)

    fig.tight_layout(pad=0.2)
    out = FIG_DIR / "fig0_architecture_ablation.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig5_label_histogram() -> Path:
    style_ieee()
    test_df = pd.read_csv(ROOT / "model/data/davis_novel_pair/novel_pair_0_test.csv")
    y = test_df["label"].to_numpy(dtype=float)
    n_floor = int((y == 5.0).sum())
    pct_floor = 100.0 * n_floor / len(y)

    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    bins = np.linspace(5.0, 10.0, 26)
    counts, edges, patches = ax.hist(y, bins=bins, color=C_BASE, edgecolor="#FFFFFF", linewidth=0.5)
    patches[0].set_facecolor(C_ESM2)
    patches[0].set_hatch("///")
    patches[0].set_edgecolor("#222222")

    ax.annotate(
        f"pKd = 5.0 floor\nn = {n_floor} ({pct_floor:.1f}%)",
        xy=(5.1, counts[0]),
        xytext=(5.9, counts[0] * 0.78),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=0.9),
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF8F3", ec=C_ESM2, lw=0.7),
    )
    ax.set_xlabel("Measured Davis pKd (Fold 0 Test, n = 1,148)")
    ax.set_ylabel("Pair Count")
    fig.tight_layout()
    out = FIG_DIR / "fig5_label_histogram.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def update_t2_and_numbers() -> None:
    # Update T2 to include Params column explicitly
    t2_path = TAB_DIR / "t2_davis_ablation.tex"
    t2_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Davis novel-pair fold 0 ablation ($n=1{,}148$; $82\times 14$ grid). Best validation MSE is an optimistic best-of-$N$ statistic.}",
        r"\label{tab:davis_ablation}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Model & Params & Test MSE $\downarrow$ & Test CI $\uparrow$ & Spearman $\uparrow$ & Pearson $\uparrow$ & Best Val MSE (best-of-$N$) \\",
        r"\midrule",
        r"Baseline (1D-CNN) & \BaseParams & \BaseDavisMSE & \BaseDavisCI & \BaseDavisSpearman & \BaseDavisPearson & \BaseBestValMSE\ ($N=\BaseEpochsLogged$) \\",
        r"ESM-2 (Mean-Pooled) & \EsmParams & \EsmDavisMSE & \EsmDavisCI & \EsmDavisSpearman & \EsmDavisPearson & \EsmBestValMSE\ ($N=\EsmEpochsLogged$) \\",
        r"\midrule",
        r"Constant-train-mean & -- & \ConstMeanMSE & -- & -- & -- & -- \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    t2_path.write_text("\n".join(t2_lines) + "\n", encoding="utf-8")

    # Append extra macros to numbers.tex if not present
    col_df = pd.read_csv(ROOT / "analysis/out/per_protein_collapsed_ret.csv")
    col_wins = int((col_df["mse_diff"] < 0).sum())
    col_total = len(col_df)
    col_pct = 100.0 * col_wins / col_total

    extra = [
        ("ProtEsmWinColCount", str(col_wins)),
        ("ProtColTotal", str(col_total)),
        ("ProtEsmWinColPct", f"{col_pct:.1f}"),
        ("BaseParamsM", "4.67"),
        ("EsmParamsM", "1.48"),
        ("ParamReductionPct", "68.4"),
        ("EsmElapsedTime", "1:20:29"),
        ("KibaElapsedTime", "2:39:51"),
        ("MetzElapsedTime", "1:12:33"),
        ("EsmAdapterDimIn", "480"),
        ("BaseVocabSize", "31"),
        ("BaseProtHidden", "128"),
        ("BaseProtOut", "64"),
        ("BaseProtCnnLayers", "3"),
        ("BaseKernelSize", "7"),
        ("BaseEcfpBits", "2,048"),
        ("BaseEcfpRadius", "2"),
        ("BaseDmpnnDepth", "3"),
        ("BaseSeed", "0"),
        ("BaseFolds", "1"),
        ("BaseEnsemble", "1"),
        ("PaperFolds", "5"),
        ("PaperEnsemble", "3"),
        ("PaperEpochs", "150"),
    ]
    cur = NUMBERS_PATH.read_text(encoding="utf-8")
    to_add = []
    for k, v in extra:
        macro = f"\\newcommand{{\\{k}}}{{{v}}}"
        if f"\\newcommand{{\\{k}}}" not in cur:
            to_add.append(macro)
    if to_add:
        NUMBERS_PATH.write_text(cur.rstrip() + "\n" + "\n".join(to_add) + "\n", encoding="utf-8")


def main() -> None:
    p0 = make_fig0_architecture()
    p5 = make_fig5_label_histogram()
    update_t2_and_numbers()
    print("Generated:", p0.relative_to(ROOT), p5.relative_to(ROOT))


if __name__ == "__main__":
    main()
