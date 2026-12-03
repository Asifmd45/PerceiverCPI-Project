# Deployment Guide

BindScope is split into three services:
1. **Model checkpoints** on **Hugging Face Hub**
2. **FastAPI inference backend** on **Render** (Docker)
3. **React + Vite frontend** on **Vercel**

---

## 1. Hugging Face Model Repository
- **Repo ID**: `TODO: update after rename` (currently `asif45/perceivercpi-checkpoints`)
- **Structure**:
  ```text
  davis/model.pt
  kiba/model.pt
  metz/model.pt
  ```
- **Model registry**: `backend/models.json` maps each dataset (`davis`, `kiba`, `metz`) and version (`baseline`) to its checkpoint path.

---

## 2. Backend on Render (Docker)
- **Dockerfile**: `backend/Dockerfile` (repo root build context)
- **Base image**: `python:3.10-slim` with `torch==2.14.0+cpu` and `backend/requirements.txt` (does **not** install `transformers` or ESM-2 weights).
- **Port**: `7860` (`uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}`)
- **Health check**: `GET /health` → `{"status": "ok"}`
- **Environment variables**:
  - `HF_MODEL_REPO`: Hugging Face model repo ID
  - `ALLOWED_ORIGINS`: Comma-separated allowed frontend origins (e.g. Vercel URL + `http://localhost:5173`)
  - `LOCAL_CHECKPOINT_ROOT` *(optional, local dev only)*: Local directory containing `<dataset>/model.pt`

### Free-Tier Caveats
- **512 MB RAM limit**: The baseline backend peaks near ~454 MB when loading checkpoints, leaving no headroom for live ESM-2 inference.
- **Cold starts**: Free Render instances sleep after inactivity; the frontend polls `/health` with backoff and displays a wake-up status until ready.

---

## 3. Frontend on Vercel
- **Root directory**: `frontend`
- **Build command**: `npm run build` (`vite build`, outputs to `frontend/dist`)
- **Environment variable**:
  - `VITE_API_URL`: Base URL of the Render FastAPI service (`TODO: update after rename`)
