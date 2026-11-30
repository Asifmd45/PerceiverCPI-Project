---
title: PerceiverCPI API
emoji: 🧬
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# PerceiverCPI FastAPI Backend

Serves the PerceiverCPI baseline checkpoints (Davis, KIBA, Metz) for compound-protein interaction prediction.

## Endpoints

- `GET /health` — Health check (`{"status": "ok"}`)
- `GET /models` — Available datasets and model versions
- `POST /predict` — Single prediction (`{dataset, version, smiles, sequence}`)
- `POST /predict_batch` — Batch CSV prediction (`file`, `dataset`, `version`; computes MSE & CI if `label` column is present)

## Environment Variables

- `HF_MODEL_REPO` (default: `asif45/perceivercpi-checkpoints`)
- `LOCAL_CHECKPOINT_ROOT` (optional local directory containing `<dataset>/model.pt`)
- `ALLOWED_ORIGINS` (comma-separated CORS origins, default `*`)
