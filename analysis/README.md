# Davis Fold 0 Comparison: Baseline (1D-CNN) vs. ESM-2 (Mean-Pooled)

Compares the reproduced PerceiverCPI baseline (`1D-CNN`) against the `ESM-2` (`esm2_t12_35M_UR50D`, mean-pooled) protein encoder on Davis novel-pair fold 0 (`n = 1,148` test pairs = complete `82 proteins × 14 compounds` grid).

## Inputs
- **Test set**: `model/data/davis_novel_pair/novel_pair_0_test.csv` (`1,148` rows)
- **Train set**: `model/data/davis_novel_pair/novel_pair_0_train.csv` (used only for constant-train-mean MSE)
- **Baseline predictions**: `results/smoke_test/davis_preds.csv` (falls back to `model/results/davis_np_fold0/test_preds.csv` if absent)
- **ESM-2 predictions**: `analysis/in/davis_esm2_preds.csv`
- **Training logs**:
  - Baseline: `model/results/davis_np_fold0/verbose.log` (last run starts at final `Epoch 0`, line 605; 47 epochs with `Validation mse`)
  - ESM-2: `analysis/in/esm2_verbose.log` (last run starts at `Epoch 0`, line 167; 50 epochs with `Validation mse`)

## Rerun Command

From the repository root:

```powershell
.\model\venv\Scripts\python.exe analysis\compare_davis.py
```

Optional flags:
- `--baseline-preds <path>`
- `--esm2-preds <path>`
- `--bootstrap-n 2000`
- `--seed 42`
- `--out-dir analysis/out`

## Outputs (`analysis/out/`)
- `metrics_table.csv` / `metrics_table.md` — MSE, CI, Spearman, Pearson, mean bias, prediction std, constant-train-mean MSE
- `cluster_bootstrap_summary.csv` / `cluster_bootstrap_summary.md` — 2,000-resample 95% CIs for MSE, CI, Spearman, and Pearson under:
  - `protein_cluster (n=82)`: resample 82 proteins with replacement, keeping all 14 pairs per sampled protein
  - `compound_cluster (n=14)`: resample 14 compounds with replacement, keeping all 82 pairs per sampled compound
  - `two_way_cluster (82x14)`: independently resample 82 proteins and 14 compounds with replacement and take the `82 × 14` Cartesian intersection (including multiplicities)
  - `pair-level, ignores dependence`: i.i.d. pair resample (for reference only)
  *(All intervals reflect test-set sampling noise only, NOT training-seed variance.)*
- `binder_detection_auc.csv`, `binder_detection_precision_at_k.csv`, `binder_detection.md` — ROC-AUC & Average Precision (protein-cluster 95% CIs) plus `precision@25, 50, 100` vs. base rate for `label > 7.0` (`n=53`) and `label >= 6.0` (`n=131`)
- `binder_detection_twoway.csv`, `binder_detection_twoway.md` — Two-way cluster bootstrap (`82 × 14`) ROC-AUC & Average Precision for `label > 7.0`
- `top50_esm2.csv`, `top50_baseline.csv`, `top50_tp_diversity.csv`, `top50_summary.md` — Top-50 predicted pairs per model and distinct proteins/compounds among true positives (`label > 7.0`) in top 25 and top 50
- `per_protein.csv`, `per_protein_collapsed_ret.csv`, `per_protein_top10.md` — per-protein MSE breakdown, top 10 helped/hurt, and share where ESM-2 is better before and after collapsing the 4 `RET` variants (`RET`, `RET(M918T)`, `RET(V804L)`, `RET(V804M)`)
- `label_bins.csv` / `label_bins.md` — breakdown for `== 5.0`, `(5.0, 7.0]`, and `> 7.0`
- `fig1_pred_vs_measured.png`, `fig2_residual_histograms.png`, `fig3_per_protein_mse_diff.png`, `fig4_val_mse_curves.png` — 300 dpi figures
