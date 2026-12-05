# BindScope Paper Facts Sheet

All facts below were verified directly against repository files and logs on branch `paper-assets`. Items that cannot be verified from the repository are explicitly marked **UNVERIFIED**.

---

## 1. Dataset Split Sizes and Counts

| Dataset | Split | File | Rows | Unique Proteins | Unique Compounds | Label Min | Label Max | Label Mean |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Davis | Train | `model/data/davis_novel_pair/novel_pair_0_train.csv` | 15,552 | 360 | 54 | 5.0000 | 10.7212 | 5.5037 |
| Davis | Val | `model/data/davis_novel_pair/novel_pair_0_val.csv` | 3,888 | 360 | 54 | 5.0000 | 10.7959 | 5.5233 |
| Davis | Test | `model/data/davis_novel_pair/novel_pair_0_test.csv` | 1,148 | 82 | 14 | 5.0000 | 9.7447 | 5.2659 |
| KIBA | Train | `model/data/kiba_novel_pair/novel_pair_0_train.csv` | 58,015 | 183 | 1,654 | 0.0000 | 17.2002 | 11.7419 |
| KIBA | Val | `model/data/kiba_novel_pair/novel_pair_0_val.csv` | 14,504 | 183 | 1,572 | 1.1000 | 16.4002 | 11.7346 |
| KIBA | Test | `model/data/kiba_novel_pair/novel_pair_0_test.csv` | 5,621 | 44 | 404 | 9.1000 | 15.3000 | 11.6061 |
| Metz | Train | `model/data/metz_novel_pair/novel_pair_0_train.csv` | 18,625 | 136 | 1,126 | 4.0000 | 11.1000 | 6.2641 |
| Metz | Val | `model/data/metz_novel_pair/novel_pair_0_val.csv` | 4,656 | 136 | 906 | 4.0000 | 9.9000 | 6.2652 |
| Metz | Test | `model/data/metz_novel_pair/novel_pair_0_test.csv` | 1,290 | 33 | 236 | 4.0000 | 9.2000 | 6.0206 |
| PDBbind (clean) | Test | `model/data/pdbbind/pdbbind_test_clean.csv` | 4,250 | 4,250 | 3,552 | 0.6000 | 12.0000 | — |
| PDBbind (nooverlap) | Test | `model/data/pdbbind/pdbbind_test_nooverlap.csv` | 4,250 | 4,250 | 3,552 | 0.6000 | 12.0000 | — |

- **Davis Fold-0 test grid**: Complete `82 proteins × 14 compounds = 1,148` pairs (`analysis/compare_davis.py:20,76-92`, `paper/make_paper_assets.py:424-427`).
- **Davis Fold-0 floor pairs (`label == 5.0`)**: `922 / 1,148` (`80.3%`); `(5.0, 7.0]`: `173` (`15.1%`); `> 7.0`: `53` (`4.6%`) (`analysis/out/label_bins.csv:2-4`, `docs/ESM2_ABLATION.md:28-32`).
- **RET variants in Davis Fold-0 test**: 4 variants (`RET`, `RET(M918T)`, `RET(V804L)`, `RET(V804M)`) (`analysis/compare_davis.py:25`).

---

## 2. Training Arguments (Davis Baseline & ESM-2 Run)

### 2.1 Davis Baseline (`tests/baseline_args.json` & `model/results/davis_np_fold0/args.json`)
Both `tests/baseline_args.json:1-130` and `model/results/davis_np_fold0/args.json:1-140` agree on all model/training hyperparameters (the only difference is `tests/baseline_args.json:124` records `train_data_size: 15552` and `save_dir: "results/davis_np_fold0/fold_0"`, whereas `davis_np_fold0/args.json:92,134` has `train_data_size: null` and `save_dir: "results/davis_np_fold0"`):
- **Dataset & splits**: `dataset_type: "regression"`, `data_path: "./data/davis_novel_pair/novel_pair_0_train.csv"`, `separate_val_path: "./data/davis_novel_pair/novel_pair_0_val.csv"`, `separate_test_path: "./data/davis_novel_pair/novel_pair_0_test.csv"`, `target_columns: ["label"]`, `smiles_columns: ["smiles"]`, `split_type: "random"`, `split_sizes: [0.8, 0.1, 0.1]`.
- **Optimization & schedule**: `epochs: 50`, `batch_size: 50`, `init_lr: 0.0001`, `max_lr: 0.001`, `final_lr: 0.0001`, `warmup_epochs: 2.0`, `lamp_lr: 0.0025`, `num_lrs: 1`, `metric: "mse"`, `minimize_score: true`, `grad_clip: null`, `dropout: 0.1`, `activation: "ReLU"`.
- **Ensemble, folds, seeds**: `num_folds: 1`, `ensemble_size: 1`, `seed: 0`, `pytorch_seed: 0`.
- **D-MPNN & FFN**: `depth: 3`, `hidden_size: 300`, `ffn_hidden_size: 300`, `ffn_num_layers: 2`, `aggregation: "mean"`, `aggregation_norm: 100`, `bias: false`, `atom_messages: false`, `undirected: false`, `mpn_shared: false`.
- **1D-CNN protein encoder**: `sequence_length: 500`, `vocab_size: 31`, `prot_hidden: 128`, `prot_1d_out: 64`, `prot_1dcnn_num: 3`, `kernel_size: 7`, `alpha: 0.5`, `beta: 5`, `tau: [0.0, 5.0]`.
- **Runtime**: `cuda: true`, `device: "cuda"`, `num_workers: 8`, `save_preds: true`.

### 2.2 Davis ESM-2 Run (`analysis/in/esm2_verbose.log:1-120`)
Command line (`analysis/in/esm2_verbose.log:2`):
`python train.py --data_path ./data/davis_novel_pair/novel_pair_0_train.csv --separate_val_path ./data/davis_novel_pair/novel_pair_0_val.csv --separate_test_path ./data/davis_novel_pair/novel_pair_0_test.csv --metric mse --dataset_type regression --save_dir /content/drive/MyDrive/perceivercpi/davis_np_fold0_esm2 --target_columns label --epochs 50 --ensemble_size 1 --num_folds 1 --batch_size 50 --aggregation mean --dropout 0.1 --save_preds --protein_encoder esm2 --esm2_model esm2_t12_35M_UR50D --max_protein_len 500`

Key ESM-2-specific args (`analysis/in/esm2_verbose.log:40-42,66,87`):
- `protein_encoder: 'esm2'`
- `esm2_model: 'esm2_t12_35M_UR50D'`
- `esm2_cache_dir: 'esm2_cache'`
- `esm2_dim: None` (defaults to `480` in `model/chemprop/models/model.py:36`)
- `max_protein_len: 500`
- All shared optimization, D-MPNN, FFN, fold (`num_folds: 1`), ensemble (`ensemble_size: 1`), and seed (`seed: 0`, `pytorch_seed: 0`) arguments match the baseline (`analysis/in/esm2_verbose.log:4-120`).
- **Checkpoint `args.json` for ESM-2**: **UNVERIFIED** (no ESM-2 `args.json` or `model.pt` is committed in the repo; args are verified from `analysis/in/esm2_verbose.log:1-120`).

---

## 3. Seeds, Epochs, Hardware, and Elapsed Times from Logs

| Run | Log File | Runs in Log | Logged Epochs (Last Run) | Best Val MSE (Epoch, 0-idx) | Parameters (Logged) | Hardware | Elapsed Time |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| Davis Baseline | `model/results/davis_np_fold0/verbose.log` | 3 (`L1, L200, L437`) | 47 (`L605-L699`, `Epoch 0..47`) | `0.551381` (Epoch `46`, `L698`) | `4,672,073` (`L603`) | `cuda` (`L604`) | **UNVERIFIED** (log ends at `Epoch 47`, `L699`) |
| Davis ESM-2 | `analysis/in/esm2_verbose.log` | 1 (`L167`) | 50 (`L167-L266`) | `0.485675` (Epoch `45`) | `1,476,361` (`L165`) | `cuda` (`L166`) | `1:20:29` (`L299`) |
| KIBA Baseline | `model/results/kiba_np_fold0/verbose.log` | 1 (`L169`) | 35 (`docs/REPRODUCE.md:34`) | — | `4,672,073` (`L167`) | `cuda` (`L168`) | `2:39:51` (`L307`) |
| Metz Baseline | `model/results/metz_np_fold0/verbose.log` | 2 | — | — | `4,672,073` (`L396`) | `cuda` (`L397`) | `1:12:33` (`L566`) |

- **Specific GPU model name** (e.g., T4/A100/RTX): **UNVERIFIED** (logs only record `Moving model to cuda`).
- **Parameter count note**: `verbose.log` logs `Number of parameters = 4,672,073` (baseline) and `1,476,361` (ESM-2), whereas `docs/ESM2_ABLATION.md:12-13` states `4,671,773` and `1,476,061` trainable parameters (difference of `300` parameters corresponds to a 300-dim buffer/non-trainable or excluded parameter).
- **Training seeds**: `seed = 0`, `pytorch_seed = 0` (`tests/baseline_args.json:83,91`; `analysis/in/esm2_verbose.log:88,96`).

---

## 4. Preprocessing & Model Architecture

- **ECFP fingerprints**: 2048-bit Morgan fingerprint with `radius = 2`, computed via `rdkit.Chem.AllChem.GetMorganFingerprintAsBitVect(d.mol[0], radius = 2, nBits=2048)` (`model/chemprop/data/data.py:288`), projected via `nn.Linear(2048, args.hidden_size)` (`model/chemprop/models/model.py:41,48`).
- **Molecular graph features (D-MPNN)**: Atom and bond featurization in `model/chemprop/features/featurization.py:10-41,102-117,153-158` (atomic number, degree, formal charge, chiral tag, num Hs, hybridization, aromaticity, atomic mass; bond type, conjugation, ring membership, stereochemistry). In the trained checkpoints, `MPNEncoder` input dimensions are `W_i: Linear(147, 300)` and `W_o: Linear(433, 300)` (`model/results/davis_np_fold0/verbose.log:589-591`).
- **Baseline protein tokenizer & truncation**: `TAPETokenizer(vocab='unirep')` with `vocab_size = 31` (`model/chemprop/train/cross_validate.py:18,65`, `model/chemprop/train/make_predictions.py:13,29`, `tests/baseline_args.json:128`), padded with `0` or truncated right-to-left to `sequence_length = 500` (`model/chemprop/train/train.py:66-78`, `model/chemprop/train/predict.py:41-50`).
- **Baseline 1D-CNN protein encoder**: `nn.Embedding(31, 128)` → `nn.Conv1d(500, 64, kernel_size=1)` → `3 × Conv1d(128, 256, kernel_size=7, padding=3)` + `LayerNorm(64)` + `F.glu(..., dim=1)` + residual scaling (`sqrt(0.5)`) → `ReLU` → flatten → `Linear(8192, 300)` + `ReLU` + `Dropout(0.1)` (`model/chemprop/models/model.py:43-51,238-258`). Note: `self.rnns` (`BiGRU`) is instantiated at `model/chemprop/models/model.py:46` but is never called in `forward()`.

---

## 5. ESM-2 Cache Details

- **Model ID**: `facebook/esm2_t12_35M_UR50D` via `transformers.AutoModel` and `transformers.AutoTokenizer` (`scripts/cache_esm2.py:11,14-15,83,115-116`).
- **Truncation**: Sequences truncated to `max_protein_len = 500` residues (`s[:max_len]`, tokenizer `max_length=max_len + 2` for CLS/EOS) (`scripts/cache_esm2.py:41-47,85`).
- **Dtype & device**: Encoded with `torch.cuda.amp.autocast(dtype=torch.float16)` when CUDA is available (fp32 on CPU), special tokens (`cls_token_id`, `eos_token_id`, `pad_token_id`) stripped, and stored on CPU as `torch.float16` `(L_valid, 480)` tensors keyed by SHA-1 hash of the sequence (`scripts/cache_esm2.py:23-24,52-76,108-109`).
- **Pooling & adapter**: During forward pass (`model/chemprop/models/model.py:35-40,229-236`), cached embeddings are cast to `.float()`, passed through `self.esm2_adapter` = `nn.Sequential(nn.LayerNorm(480), nn.Linear(480, 300))` followed by `Dropout(0.1)` (`self.do`), and masked mean-pooled across valid (non-padding) positions (`(x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)`).

---

## 6. Metric Definitions and Code

| Metric | Definition / Library | Code Source |
| :--- | :--- | :--- |
| **MSE** | `sklearn.metrics.mean_squared_error(y_true, y_pred)` | `analysis/compare_davis.py:17,66`, `paper/make_paper_assets.py:16,86` |
| **Concordance Index (CI)** | `lifelines.utils.concordance_index(y_true, y_pred)` | `model/chemprop/train/run_training.py:25,340`, `analysis/compare_davis.py:15,67`, `paper/make_paper_assets.py:14,87` |
| **Spearman $\rho$** | `scipy.stats.spearmanr(y_true, y_pred).statistic` | `analysis/compare_davis.py:16,68`, `paper/make_paper_assets.py:15,88` |
| **Pearson $r$** | `scipy.stats.pearsonr(y_true, y_pred).statistic` | `analysis/compare_davis.py:16,69`, `paper/make_paper_assets.py:15,89` |
| **Constant-train-mean MSE** | `np.mean((train_mean - y_true) ** 2)` (`train_mean = 5.5037`) | `analysis/compare_davis.py:72,565`, `paper/make_paper_assets.py:92,431` |

---

## 7. Bootstrap Procedure and Seed

- **Implementation**: `analysis/compare_davis.py:76-193` and `paper/make_paper_assets.py:96-179`.
- **Parameters**: `seed = 42` (`np.random.default_rng(42)`), `n_resamples = 2000`, 95% percentile CIs (`2.5` and `97.5` percentiles of `esm2 - baseline`).
- **Schemes** (on the complete `82 proteins × 14 compounds` Davis Fold-0 test grid):
  1. `two_way_cluster (82x14)`: Independently sample `82` proteins with replacement and `14` compounds with replacement, then take the `82 × 14` Cartesian subgrid (`grid[np.ix_(p_draw, c_draw)].ravel()`).
  2. `protein_cluster (n=82)`: Sample `82` protein rows with replacement (`1,148` pairs).
  3. `compound_cluster (n=14)`: Sample `14` compound columns with replacement (`1,148` pairs).
  4. `pair-level, ignores dependence`: Sample `1,148` individual pairs with replacement.

---

## 8. Commit Hashes and Tags for Reported Results

- **Tags**:
  - `baseline-reproduced` (`25f46da`): Baseline Perceiver CPI reproduction milestone.
  - `esm2-v1` (`6f46d90`): ESM-2 protein encoder extension milestone.
  - `guard-v1` (`11fe556`): Regression guard tests (`tests/regression_check.py`).
  - `app-v1` (`961e487`): BindScope web app milestone.
  - `v1.0` (`aec68d0`): Production URLs & HF checkpoint release.
- **Tracked analysis & ESM-2 predictions**: `analysis/in/davis_esm2_preds.csv` and `analysis/compare_davis.py` introduced at commit `0794d20` (`Davis baseline vs ESM-2 analysis`).
- **Baseline `test_preds.csv` & `pdbbind_preds_all.csv` files**: Untracked/gitignored under `model/results/` (present locally on disk; exact git commit hash for their generation is **UNVERIFIED**).
