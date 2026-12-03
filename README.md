# BindScope

**Interactive compound–protein binding affinity prediction across Davis, KIBA, and Metz kinase benchmarks.**

- **Web App:** <https://bindscope.vercel.app>
- **API Base URL:** <https://perceivercpi-api.onrender.com>
- **Interactive API Docs:** <https://perceivercpi-api.onrender.com/docs>

---

## Architecture

![BindScope Live Architecture (1D-CNN Baseline)](docs/diagrams/bindscope_baseline_architecture.jpg)

---

## What It Does

BindScope takes a compound **SMILES** string and a protein **amino-acid sequence**, encodes both modalities, and predicts scalar binding affinity on the selected dataset's native scale:
- **Davis**: `pKd` (`5.0 – 9.7`)
- **KIBA**: integrated bioactivity score (`9.1 – 15.3`)
- **Metz**: `pKi` (`4.0 – 9.2`)

### Key Features
- **Custom SMILES & Sequence Editors**: Real-time SMILES syntax highlighting + `SmilesDrawer` parse check + 2D structure preview; 5-tone amino-acid coloring, FASTA header stripping, and numbered 10-residue block view.
- **Staged Inference Pipeline**: Live 5-stage progress trace (`Validate input` → `Encode compound` → `Encode protein` → `Cross-attention` → `Affinity readout`), elapsed timer, and `Cancel` support.
- **Scale Interpretation**: Plain-language affinity tier (`Non-binder / Negligible`, `Weak`, `Moderate`, `Strong`) based on the selected dataset's scale.
- **Light / System / Dark Themes**: WCAG AA contrast-audited palette (`frontend/scripts/contrast-audit.mjs`).

---

## Architecture

```mermaid
flowchart LR
  S["Compound SMILES"] --> C["ECFP + D-MPNN"]
  P["Protein Sequence"] --> E["1D-CNN Encoder"]
  C --> X["Nested Cross-Attention"]
  E --> X
  X --> Y["Predicted Affinity"]
```

BindScope serves reproduced checkpoints of the **Perceiver CPI** architecture (Nguyen et al., *Bioinformatics* 2022), which combines Extended-Connectivity Fingerprints (ECFP) and a Directed Message Passing Neural Network (D-MPNN) with a 1D-CNN protein encoder and nested cross-attention.

---

## Results

### Baseline Reproduction (Novel Pair, Fold 0)

Single-fold checkpoints trained under a reduced budget (`1` fold, ensemble of `1`, `35–50` epochs) compared against the original Perceiver CPI paper (`5` folds, ensemble of `3`, `150` epochs):

| Dataset | Ours MSE (↓) | Ours CI (↑) | Paper MSE (↓) | Paper CI (↑) |
| --- | ---: | ---: | ---: | ---: |
| Davis (`50` epochs) | 0.437 | 0.612 | 0.463 | 0.638 |
| KIBA (`35` epochs) | 0.887 | 0.625 | 0.522 | 0.638 |
| Metz (`50` epochs) | 0.788 | 0.668 | 0.658 | 0.675 |
| Davis → PDBbind (cross-domain) | 4.623 | 0.477 | 4.612 | 0.532 |

### Offline ESM-2 Extension Study (Davis Novel-Pair Fold 0, Single Seed)

We evaluated replacing the 1D-CNN protein encoder with frozen **ESM-2** (`esm2_t12_35M_UR50D`, mean-pooled + adapter) offline:

| Model | MSE (↓) | CI (↑) | Spearman (↑) |
| --- | ---: | ---: | ---: |
| Baseline · 1D-CNN protein encoder | **0.437** | 0.612 | 0.172 |
| ESM-2 (35M, mean-pooled) | 0.498 | **0.641** | **0.216** |

- **Two-way cluster bootstrap (`82 × 14` grid, ESM-2 minus baseline):** `MSE +0.061 [-0.020, +0.173]`, `CI +0.029 [-0.053, +0.163]` — **no reliable difference** at this single-seed budget.
- **Not deployed in the live app** (does not beat the baseline and exceeds Render's 512 MB free-tier memory budget). See [docs/ESM2_ABLATION.md](docs/ESM2_ABLATION.md) for full details.

![BindScope ESM-2 Ablation Architecture](docs/diagrams/bindscope_esm2_ablation.jpg)

#### Comparison Charts (Davis Novel-Pair Fold 0)

| Predicted vs. Measured | Residual Distribution |
| :---: | :---: |
| ![Predicted vs Measured](analysis/out/fig1_pred_vs_measured.png) | ![Residual Histograms](analysis/out/fig2_residual_histograms.png) |

| Per-Protein MSE Difference | Validation MSE Curves |
| :---: | :---: |
| ![Per-Protein MSE Difference](analysis/out/fig3_per_protein_mse_diff.png) | ![Validation MSE Curves](analysis/out/fig4_val_mse_curves.png) |

---

## Repository Structure

```text
.
├── .dockerignore
├── .gitignore
├── LICENSE                  # Root MIT license for BindScope additions
├── README.md
├── analysis/                # Offline Davis baseline vs ESM-2 comparison & figures
├── backend/                 # FastAPI service (Dockerfile, main.py, models.json, requirements.txt)
├── docs/
│   ├── DEPLOYMENT.md        # Hugging Face, Render, and Vercel deployment guide
│   ├── ESM2_ABLATION.md     # ESM-2 vs baseline ablation details
│   ├── REPRODUCE.md         # Training, caching, and guard test commands
│   ├── diagrams/            # Baseline & ESM-2 architecture diagrams
│   └── screenshots/         # UI screenshots
├── frontend/                # React 19 + Vite UI
├── model/                   # Original Perceiver CPI codebase, LICENSE.txt, Streamlit demo, scripts
├── scripts/                 # ESM-2 embedding cache generator (cache_esm2.py)
└── tests/                   # Baseline regression guard & ESM-2 verification tests
```

---

## Quick Start

### 1. Backend (FastAPI)

```powershell
cd backend
..\model\venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

*(Optionally set `LOCAL_CHECKPOINT_ROOT=..\model\hf_upload` to load local checkpoints instead of downloading from Hugging Face.)*

### 2. Frontend (React + Vite)

```powershell
cd frontend
npm install
npm run dev
```

### 3. Local Streamlit Demo

```powershell
cd model
.\venv\Scripts\python.exe -m streamlit run app.py
```

### 4. Automated Tests

```powershell
.\model\venv\Scripts\python.exe tests\regression_check.py --full
.\model\venv\Scripts\python.exe tests\verify_esm2.py
```

---

## API Reference

- `GET /health` — Health check (`{"status": "ok"}`)
- `GET /models` — Available datasets and model versions
- `POST /predict` — Single-pair inference (`{"dataset": "davis", "version": "baseline", "smiles": "...", "sequence": "..."}`)
- `POST /predict_batch` — Batch CSV upload (`file`, `dataset`, `version`; computes MSE & CI when `label` is present)

---

## Limitations

- Single-fold, single-seed checkpoints trained under a reduced epoch budget (`35–50` epochs).
- Cross-domain generalization (`Davis → PDBbind`, `CI = 0.477`) is no better than random ranking.
- Sequences are truncated/padded to `500` residues; research prototype only, not for clinical or drug-discovery decisions.

## Possible Future Work

- Evaluating pretrained compound encoders (such as a ChemBERTa-style model).
- Multi-seed training runs, additional datasets, and alternative protein-pooling strategies beyond mean pooling.

---

## Credits

- **Original Model & Paper:** [PerceiverCPI: A nested cross-attention network for compound-protein interaction prediction](https://academic.oup.com/bioinformatics/article/39/1/btac731/6842322) by Ngoc-Quang Nguyen, Gwanghoon Jang, Hajung Kim, and Jaewoo Kang (*Bioinformatics*, 2022).
- **Original Repository:** <https://github.com/dmis-lab/PerceiverCPI>
- **Original License:** [model/LICENSE.txt](model/LICENSE.txt) (MIT License, Copyright (c) 2022 Ngoc-Quang Nguyen et al.)

## License

- BindScope application, frontend, backend, analysis, and extension code: [LICENSE](LICENSE) (MIT License).
- Original model code under `model/`: [model/LICENSE.txt](model/LICENSE.txt) (MIT License).

## Team & Author

- **Team:** Team G1497, KMCE
- **Author:** [Md Asif](https://github.com/Asifmd45)
