# BindScope Frontend

React + Vite web application for compound-protein binding affinity prediction.

## Local Development

```bash
cd frontend
npm install
npm run dev
```

## Deploy on Vercel

1. Import this repository in Vercel.
2. Set **Root Directory** to `frontend`.
3. Set **Framework Preset** to `Vite`.
4. Add environment variable:
   - `VITE_API_URL` = `https://perceivercpi-api.onrender.com` (or your backend URL)
5. Deploy.
