# Reproducing Baseline & ESM-2 Experiments

All commands assume you are at the repository root on Windows PowerShell using `model\venv\Scripts\python.exe` (or the equivalent Python 3.10 environment).

---

## 1. Automated Verification Guards

Run the baseline regression guard (`G1` 100-row parity, `G2` full 1,148-row Davis MSE/CI, `G3` 1-epoch toy training) and the ESM-2 verification suite:

```powershell
.\model\venv\Scripts\python.exe tests\regression_check.py --full
.\model\venv\Scripts\python.exe tests\verify_esm2.py
```

---

## 2. Baseline Training (1D-CNN Protein Encoder)

Example command for Davis novel-pair fold 0 (50 epochs, batch size 50, single fold):

```powershell
.\model\venv\Scripts\python.exe model\train.py `
  --data_path model\data\davis_novel_pair\novel_pair_0_train.csv `
  --separate_val_path model\data\davis_novel_pair\novel_pair_0_val.csv `
  --separate_test_path model\data\davis_novel_pair\novel_pair_0_test.csv `
  --metric mse --dataset_type regression `
  --save_dir model\results\davis_np_fold0 `
  --target_columns label `
  --epochs 50 --ensemble_size 1 --num_folds 1 --batch_size 50 `
  --aggregation mean --dropout 0.1 --save_preds
```

*(KIBA and Metz novel-pair fold 0 follow the same pattern; KIBA was trained with 35 epochs due to compute budget.)*

---

## 3. ESM-2 Ablation (`esm2-v1`)

### Step A: Precompute Frozen ESM-2 Embeddings Cache

Uses `facebook/esm2_t12_35M_UR50D` (480-d, truncated to 500 residues, fp16 `.pt` cache):

```powershell
.\model\venv\Scripts\python.exe scripts\cache_esm2.py `
  --csvs model\data\davis_novel_pair\novel_pair_0_train.csv `
         model\data\davis_novel_pair\novel_pair_0_val.csv `
         model\data\davis_novel_pair\novel_pair_0_test.csv `
  --cache_dir model\esm2_cache `
  --esm2_model esm2_t12_35M_UR50D `
  --max_protein_len 500 `
  --verify
```

### Step B: Train with `--protein_encoder esm2`

```powershell
.\model\venv\Scripts\python.exe model\train.py `
  --data_path model\data\davis_novel_pair\novel_pair_0_train.csv `
  --separate_val_path model\data\davis_novel_pair\novel_pair_0_val.csv `
  --separate_test_path model\data\davis_novel_pair\novel_pair_0_test.csv `
  --metric mse --dataset_type regression `
  --save_dir davis_np_fold0_esm2 `
  --target_columns label `
  --protein_encoder esm2 `
  --esm2_cache_dir model\esm2_cache `
  --esm2_model esm2_t12_35M_UR50D `
  --epochs 50 --ensemble_size 1 --num_folds 1 --batch_size 50 `
  --aggregation mean --dropout 0.1 --save_preds
```

### Step C: Offline Comparison & Figures

```powershell
.\model\venv\Scripts\python.exe analysis\compare_davis.py
```

Outputs are written to `analysis/out/` (see [analysis/README.md](../analysis/README.md)).
