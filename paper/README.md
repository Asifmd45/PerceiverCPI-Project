# BindScope Paper Assets

Self-contained generator for IEEE-formatted vector PDF figures, `booktabs` LaTeX tables, and `numbers.tex` macros, recomputed directly from raw prediction and log files.

## Run

```powershell
.\model\venv\Scripts\python.exe paper\make_paper_assets.py
```

## Outputs

- `paper/figures/fig1_forest_diffs.pdf` (3.5 in): Two-way cluster vs. pair-level 95% CIs for paired differences (MSE, CI, Spearman).
- `paper/figures/fig2_pred_vs_measured.pdf` (7.16 in): Predicted vs. measured $\mathrm{p}K_d$ for Baseline (1D-CNN) and ESM-2 (35M).
- `paper/figures/fig3_protein_and_bins.pdf` (7.16 in): Sorted per-protein MSE differences (with `RET` variants flagged) and label-bin MSE bars.
- `paper/figures/fig4_val_mse_curves.pdf` (3.5 in): Last-run validation MSE trajectories with logged epoch counts.
- `paper/tables/t1_reproduction_vs_paper.tex`: Four-setting baseline reproduction vs. original paper.
- `paper/tables/t2_davis_ablation.tex`: Davis fold 0 ablation with best-of-$N$ validation MSE and constant-train-mean reference.
- `paper/tables/t3_label_bins.tex`: Davis fold 0 label-bin MSE and mean predictions.
- `paper/tables/t4_bootstrap.tex`: Four-scheme bootstrap summary (two-way, protein, compound, pair-level) across MSE, CI, Spearman, and Pearson.
- `paper/numbers.tex`: `\newcommand` macros for all reported metrics and counts.
