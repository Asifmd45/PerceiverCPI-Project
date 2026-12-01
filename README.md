# BindScope

Predict compound-protein binding affinity from SMILES strings and amino-acid sequences.

BindScope combines a reproduction of the **Perceiver CPI** model (Nguyen et al., *Bioinformatics* 2022) with a full-stack web application for interactive compound-protein binding affinity prediction. It pairs a React + Vite frontend with a FastAPI inference service backed by trained checkpoints hosted on Hugging Face.

## Table of Contents

- [Live Demo](#live-demo)
- [Screenshots](#screenshots)
- [What It Does and Why It Matters](#what-it-does-and-why-it-matters)
- [Features](#features)
- [Results](#results)
- [Architecture](#architecture)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [API Reference](#api-reference)
- [Deployment](#deployment)
- [Training and Reproducing the Results](#training-and-reproducing-the-results)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Credits and Citation](#credits-and-citation)
- [License](#license)

---

## Live Demo

- **Web App:** <https://perceiver-cpi-project-one.vercel.app>
- **API Base URL:** <https://perceivercpi-api.onrender.com>
- **Interactive API Docs:** <https://perceivercpi-api.onrender.com/docs>

> **Note:** The backend runs on a Render free-tier instance and sleeps when idle. Cold-start wake-up can take up to ~60 seconds; the frontend pings `/health` on load with a status indicator until the server responds.

---

## Screenshots

| Predict | Results | About |
|---|---|---|
| ![Predict view](docs/screenshots/predict.png) | ![Results view](docs/screenshots/results.png) | ![About view](docs/screenshots/about.png) |

---

## What It Does and Why It Matters

Experimental measurement of compound-protein binding affinity across large chemical libraries is slow and costly, and physics-based molecular docking is computationally expensive at scale. Sequence- and graph-based deep learning models offer fast *in silico* scoring for virtual screening, allowing researchers to prioritize candidate compound-protein pairs before wet-lab assays. BindScope exposes reproduced Perceiver CPI checkpoints behind a clean REST API and browser interface so individual pairs can be scored and interpreted against each benchmark's native affinity scale.

---

## Features

- **Three benchmark datasets:** Supports **Davis**, **KIBA**, and **Metz** kinase binding-affinity models.
- **Single-pair prediction (Web UI & REST API):** Accepts a compound SMILES string and a raw or FASTA-formatted protein sequence, returning a scalar affinity prediction.
- **Built-in example pairs:** Four Davis kinase test pairs (ACVR1B, EPHB6, CASK, PDGFRB) with measured labels for quick inspection, plus client-side 2D structure preview via `smiles-drawer`.
- **Results tab:** Inline benchmark comparison charts and metrics table (our checkpoints vs. the original paper) with explicit variance notes.
- **Light / Dark / System theme:** Persisted client-side theme toggle with clinical teal palette and reduced-motion support.

---

## Results

Evaluation on **Novel Pair, Fold 0** (single-fold checkpoints, no ensembling) compared against the original paper's reported metrics (lower **MSE** is better; higher **CI** is better):

| Dataset | Ours MSE | Ours CI | Paper MSE | Paper CI | Notes |
|---|---:|---:|---:|---:|---|
| Davis | 0.437 | 0.612 | 0.463 | 0.638 | Within run-to-run noise ($\|\Delta\text{MSE}\| < 0.06$) |
| KIBA | 0.887 | 0.625 | 0.522 | 0.638 | Worse than predicting the training mean; low confidence |
| Metz | 0.788 | 0.668 | 0.658 | 0.675 | Trained under reduced budget |
| Davis -> PDBbind (cross-domain) | 4.623 | 0.477 | 4.612 | 0.532 | CI below 0.5 (ranking no better than random) |

Important context for these numbers:

- This is a **reduced-budget reproduction** (1 fold, ensemble size 1, 35-50 epochs) rather than the paper's full setup (5 folds, ensemble size 3, 150 epochs); it is **not** an exact reproduction.
- Differences under ~0.06 MSE are within expected run-to-run variance for this setup.
- The **KIBA** baseline MSE (0.887) is worse than always predicting the training mean.
- The cross-domain **Davis -> PDBbind** CI (0.477) is below 0.5, meaning pair ranking is no better than random.

---

## Architecture

### System Architecture

```mermaid
flowchart LR
    Browser["Browser (React + Vite on Vercel)"] -->|HTTPS JSON /health, /models, /predict| API["FastAPI Service (Docker on Render)"]
    API -->|Lazy download & cache| HF["Hugging Face Model Repo (asif45/perceivercpi-checkpoints)"]
```

### Model Overview

- **Compound encoder:** Combines **ECFP** (2048-bit Morgan fingerprints, radius 2) and a **D-MPNN** (Directed Message Passing Neural Network via `chemprop`) over the molecular graph.
- **Protein encoder:** Encodes amino-acid sequences (truncated/padded to length 500 using the `unirep` `TAPETokenizer`) with a **1D-CNN**.
- **Interaction head:** Models drug-target interactions via **nested cross-attention** before predicting the scalar binding affinity.

---

## Repository Structure

```text
.
├── .dockerignore                  # Excludes local data/venvs from Docker context
├── .gitignore                     # Ignores space_deploy/, node_modules/, dist/
├── README.md                      # Project documentation (this file)
├── backend/
│   ├── Dockerfile                 # Python 3.10-slim CPU image for Render
│   ├── README.md                  # Backend service notes
│   ├── main.py                    # FastAPI app (/health, /models, /predict)
│   ├── models.json                # Dataset/version -> checkpoint filename map
│   └── requirements.txt           # Pinned CPU inference dependencies
├── docs/
│   └── screenshots/               # UI screenshots for README
│       └── .gitkeep
├── frontend/
│   ├── .env.example               # Example VITE_API_URL configuration
│   ├── README.md                  # Frontend setup & Vercel deploy notes
│   ├── index.html                 # HTML entry point & title
│   ├── package.json               # React + Vite + smiles-drawer + fontsource
│   ├── public/
│   │   └── favicon.svg            # SVG hexagon mark
│   └── src/
│       ├── App.css                # Layout, theme, gauge, chart styles
│       ├── App.jsx                # Predict, Results, and About views
│       ├── config.js              # APP_NAME, TAGLINE, API_URL, repo URL
│       ├── datasets.json          # Per-dataset min/max ranges & descriptions
│       ├── examples.json          # Four Davis test pairs with measured labels
│       ├── main.jsx               # React root & bundled fonts
│       └── tokens.css             # CSS design tokens (light & dark)
├── model/
│   ├── FIXES_LOG.md               # Fixes for Python 3.10 / PyTorch 2.14+cpu / NumPy 2.x
│   ├── LICENSE.txt                # Original Perceiver CPI MIT License
│   ├── README.md                  # Original Perceiver CPI README
│   ├── app.py                     # Original local Streamlit inference app
│   ├── chemprop/                  # D-MPNN + Perceiver CPI model & training code
│   ├── data/                      # Dataset splits (Davis, KIBA, Metz, PDBbind)
│   ├── environment.yml            # Original Conda environment spec
│   ├── predict.py                 # Batch CLI inference script
│   └── train.py                   # Training CLI entrypoint
└── scripts/
    └── build_space.ps1            # Generates gitignored space_deploy/ bundle
```

---

## Getting Started

Commands below use **Windows PowerShell** from the repository root unless noted otherwise.

### 1. Backend (FastAPI)

Create a virtual environment, install CPU PyTorch and pinned dependencies, and start `uvicorn`:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.14.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

> If `model/venv` is already set up on your machine, you can run `..\model\venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000` from `backend/`. Checkpoints are downloaded automatically from `HF_MODEL_REPO` on first prediction (or set `LOCAL_CHECKPOINT_ROOT` to use local `<dataset>/model.pt` files).

### 2. Frontend (React + Vite)

```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev
```

For a production build:

```powershell
cd frontend
npm run build
```

### 3. Original Streamlit App (`model/app.py`)

```powershell
cd model
.\venv\Scripts\Activate.ps1
streamlit run app.py
```

### Environment Variables

| Variable | Service | Purpose | Default |
|---|---|---|---|
| `PORT` | Backend | Listening port in container (`Dockerfile` CMD) | `7860` |
| `HF_MODEL_REPO` | Backend | Hugging Face model repo ID for checkpoints | `asif45/perceivercpi-checkpoints` |
| `ALLOWED_ORIGINS` | Backend | Comma-separated CORS origins (no trailing slashes) or `*` | `*` |
| `LOCAL_CHECKPOINT_ROOT` | Backend | Optional local directory containing `<dataset>/model.pt` | `""` (empty) |
| `HF_CACHE_DIR` | Backend | Directory for cached Hugging Face downloads | `backend/.hf_cache` (`/tmp/hf_cache` in Docker) |
| `VITE_API_URL` | Frontend | Base URL of the FastAPI backend | `https://perceivercpi-api.onrender.com` |

---

## API Reference

There is **no** batch prediction endpoint; only single-pair inference is supported.

Validation or unknown-model errors return HTTP `400` with JSON `{"detail": "<message>"}`.

### `GET /health`

```bash
curl https://perceivercpi-api.onrender.com/health
```

Response (`200 OK`):

```json
{"status": "ok"}
```

### `GET /models`

```bash
curl https://perceivercpi-api.onrender.com/models
```

Response (`200 OK`):

```json
{"models": {"davis": ["baseline"], "kiba": ["baseline"], "metz": ["baseline"]}}
```

### `POST /predict`

```bash
curl -X POST https://perceivercpi-api.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{
    "dataset": "davis",
    "version": "baseline",
    "smiles": "CC(C)(C)C1=CC(=NO1)NC(=O)NC2=CC=C(C=C2)C3=CN4C5=C(C=C(C=C5)OCCN6CCOCC6)SC4=N3",
    "sequence": "MAESAGASSFFPLVVLLLAGSGGSGPRGVQALLCACTSCLQANYTCETDGACMVSIFNLDGMEHHVRTCIPKVELVPAGKPFYCLSSEDLRNTHCCYTDYCNRIDLRVPSGHLKEPEHPSMWGPVELVGIIAGPVFLLFLIIIIVFLVINYHQRVYHNRQRLDMEDPSCEMCLSKDKTLQDLVYDLSTSGSGSGLPLFVQRTVARTIVLQEIIGKGRFGEVWRGRWRGGDVAVKIFSSREERSWFREAEIYQTVMLRHENILGFIAADNKDNGTWTQLWLVSDYHEHGSLFDYLNRYTVTIEGMIKLALSAASGLAHLHMEIVGTQGKPGIAHRDLKSKNILVKKNGMCAIADLGLAVRHDAVTDTIDIAPNQRVGTKRYMAPEVLDETINMKHFDSFKCADIYALGLVYWEIARRCNSGGVHEEYQLPYYDLVPSDPSIEEMRKVVCDQKLRPNIPNWWQSYEALRVMGKMMRECWYANGAARLTALRIKKTLSQLSVQEDVKI"
  }'
```

Response (`200 OK`):

```json
{
  "prediction": 5.427529335021973,
  "dataset": "davis",
  "version": "baseline"
}
```

Error Response (`400 Bad Request`):

```json
{"detail": "Invalid SMILES string: 'NOT_A_SMILES'"}
```

---

## Deployment

- **Checkpoints (Hugging Face):** Trained `model.pt` files are hosted on Hugging Face (`asif45/perceivercpi-checkpoints`) and are **not** committed to git.
- **Backend (Render Docker):**
  - **Dockerfile Path:** `backend/Dockerfile`
  - **Docker Build Context:** `.` (repository root, so both `backend/` and `model/chemprop/` are available)
  - **Environment Variables:** Set `ALLOWED_ORIGINS` to your exact frontend origin(s) without trailing slashes (e.g., `https://your-app.vercel.app,http://localhost:5173`).
- **Frontend (Vercel):**
  - **Root Directory:** `frontend`
  - **Framework Preset:** `Vite`
  - **Environment Variable:** `VITE_API_URL=https://perceivercpi-api.onrender.com`
- **Free-tier caveats:** Render free tier sleeps after inactivity (cold start up to ~60s) and has ~512 MB RAM. To stay within memory limits, `backend/main.py` keeps at most **one** `(dataset, version)` model bundle in memory at a time and runs `gc.collect()` when switching datasets.

---

## Training and Reproducing the Results

To run the original 2022 PyTorch codebase on Python 3.10 / CPU PyTorch 2.14+ / NumPy 2.x / RDKit 2026.x, five compatibility fixes were applied in `model/` (documented in [model/FIXES_LOG.md](model/FIXES_LOG.md)): installing `typed-argument-parser` (`tap`) and `lifelines`, replacing 4 hardcoded `.cuda()` calls in `chemprop/models/model.py` and `chemprop/models/CAB.py` with `register_buffer` / `.to(device)`, and adding `weights_only=False` to 4 `torch.load` calls in `chemprop/utils.py`.

Training uses `model/train.py` (pattern from `model/README.md` and `model/FIXES_LOG.md`) with reduced-budget settings (`--ensemble_size 1 --num_folds 1` and 35-50 epochs):

```powershell
cd model
.\venv\Scripts\python.exe train.py `
  --data_path <train_csv> `
  --separate_val_path <val_csv> `
  --separate_test_path <test_csv> `
  --metric mse --dataset_type regression `
  --save_dir <output_dir> --target_columns label `
  --epochs <35_or_50> --ensemble_size 1 --num_folds 1 `
  --batch_size 50 --aggregation mean --dropout 0.1 --save_preds
```

`TODO: record exact per-dataset train/val/test CSV paths, epoch counts (Davis vs. KIBA vs. Metz), and batch sizes used for the uploaded checkpoints.`

Trained checkpoints live in `asif45/perceivercpi-checkpoints` on Hugging Face (not in git).

---

## Limitations

- **Reduced training budget:** Each checkpoint is a single fold and single model (`ensemble_size=1`, 35-50 epochs), not a 5-fold / 3-model ensemble.
- **Per-dataset scales:** Davis ($pK_d$), KIBA (KIBA score), and Metz ($pK_i$) use different affinity definitions and ranges; raw outputs are **not** comparable across datasets.
- **Low confidence on KIBA:** The KIBA checkpoint has test MSE 0.887, which is worse than predicting the training mean.
- **Research prototype only:** Not validated for clinical, diagnostic, or drug-discovery decision-making.

---

## Roadmap

The following items are **PLANNED** and **NOT implemented** in the current application:

- **ESM-2 protein encoder** (PLANNED, NOT implemented)
- **Pretrained compound encoder** to replace or augment D-MPNN (PLANNED, NOT implemented)
- **Model interpretability** / attention visualization (PLANNED, NOT implemented)
- **UI refinements** (PLANNED, NOT implemented)

---

## Credits and Citation

- **Original Model & Paper:** [PerceiverCPI: A nested cross-attention network for compound-protein interaction prediction](https://academic.oup.com/bioinformatics/article/39/1/btac731/6842322) by Ngoc-Quang Nguyen, Gwanghoon Jang, Hajung Kim, and Jaewoo Kang (*Bioinformatics*, 2022).
- **Original Repository:** <https://github.com/dmis-lab/PerceiverCPI>
- **Project Team:** Team G1497, KMCE — Author GitHub: <https://github.com/Asifmd45>

```bibtex
@article{10.1093/bioinformatics/btac731,
    author = {Nguyen, Ngoc-Quang and Jang, Gwanghoon and Kim, Hajung and Kang, Jaewoo},
    title = "{Perceiver CPI: A nested cross-attention network for compound-protein interaction prediction}",
    journal = {Bioinformatics},
    year = {2022},
    month = {11},
    issn = {1367-4803},
    doi = {10.1093/bioinformatics/btac731},
    url = {https://doi.org/10.1093/bioinformatics/btac731},
    note = {btac731},
    eprint = {https://academic.oup.com/bioinformatics/advance-article-pdf/doi/10.1093/bioinformatics/btac731/47214739/btac731.pdf},
}
```

---

## License

`TODO: choose a licence` for the repository root (`backend/`, `frontend/`, `scripts/`).

Note that `model/` includes [model/LICENSE.txt](model/LICENSE.txt) from the original Perceiver CPI repository (**MIT License**, Copyright (c) 2022 Ngoc-Quang Nguyen, Gwanghoon Jang, Hajung Kim, and Jaewoo Kang). Any distribution or reuse of this repository must comply with that MIT License (preserving copyright and permission notices) as well as any upstream `chemprop` and dataset terms.
