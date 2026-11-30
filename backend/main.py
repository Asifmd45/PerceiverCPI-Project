import csv
import gc
import io
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import hf_hub_download
from lifelines.utils import concordance_index
from pydantic import BaseModel
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs
from sklearn.metrics import mean_squared_error
from tape import TAPETokenizer

RDLogger.DisableLog("rdApp.*")

# Reuse model/chemprop locally without duplicating it; in Docker /app/chemprop is on sys.path
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.abspath(os.path.join(BACKEND_DIR, "..", "model"))
if os.path.isdir(os.path.join(MODEL_DIR, "chemprop")) and MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from chemprop.data import MoleculeDatapoint, MoleculeDataset, empty_cache  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.features import set_explicit_h, set_reaction  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.utils import load_checkpoint, load_scalers  # noqa: E402  # pyright: ignore[reportMissingImports]

MODELS_JSON_PATH = os.path.join(BACKEND_DIR, "models.json")
HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "asif45/perceivercpi-checkpoints")
HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR", os.path.join(BACKEND_DIR, ".hf_cache"))
LOCAL_CHECKPOINT_ROOT = os.environ.get("LOCAL_CHECKPOINT_ROOT", "").strip()
MAX_BATCH_ROWS = int(os.environ.get("MAX_BATCH_ROWS", "200"))

SEQUENCE_LENGTH = 500
MORGAN_RADIUS = 2
MORGAN_BITS = 2048
VALID_AA_CHARS = set("ACDEFGHIKLMNPQRSTVWYX")

app = FastAPI(title="PerceiverCPI API", version="1.0.0")

raw_origins = os.environ.get("ALLOWED_ORIGINS", "*").strip()
allowed_origins = ["*"] if raw_origins == "*" else [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy in-memory cache keyed by (dataset, version)
_model_cache: Dict[Tuple[str, str], Tuple[Any, Any, TAPETokenizer, torch.device]] = {}


def load_registry() -> dict:
    with open(MODELS_JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_checkpoint_file(dataset: str, version: str) -> str:
    registry = load_registry()
    if dataset not in registry:
        raise HTTPException(status_code=400, detail=f"Unknown dataset: {dataset!r}. Available: {list(registry.keys())}")
    versions = registry[dataset]
    if version not in versions:
        raise HTTPException(status_code=400, detail=f"Unknown version {version!r} for {dataset!r}. Available: {list(versions.keys())}")

    filename = versions[version]["filename"]
    if LOCAL_CHECKPOINT_ROOT:
        local_path = os.path.join(LOCAL_CHECKPOINT_ROOT, filename)
        if not os.path.isfile(local_path):
            raise HTTPException(status_code=500, detail=f"Local checkpoint not found: {local_path}")
        return local_path

    os.makedirs(HF_CACHE_DIR, exist_ok=True)
    return hf_hub_download(repo_id=HF_MODEL_REPO, filename=filename, cache_dir=HF_CACHE_DIR)


def get_model_bundle(dataset: str, version: str):
    key = (dataset, version)
    if key not in _model_cache:
        if _model_cache:
            _model_cache.clear()
            gc.collect()
        ckpt_path = resolve_checkpoint_file(dataset, version)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        set_explicit_h(False)
        set_reaction(False, "reac_diff")
        model = load_checkpoint(ckpt_path, device=device)
        scaler, _, _, _ = load_scalers(ckpt_path)
        tokenizer = TAPETokenizer(vocab="unirep")
        model.eval()
        _model_cache[key] = (model, scaler, tokenizer, device)
    return _model_cache[key]


def validate_smiles(smiles: str) -> str:
    s = smiles.strip()
    if not s:
        raise HTTPException(status_code=400, detail="SMILES string must not be empty.")
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        raise HTTPException(status_code=400, detail=f"Invalid SMILES string: {s!r}")
    return s


def validate_sequence(sequence: str) -> str:
    seq = sequence.strip().upper()
    if not seq:
        raise HTTPException(status_code=400, detail="Protein sequence must not be empty.")
    invalid = sorted(set(seq) - VALID_AA_CHARS)
    if invalid:
        raise HTTPException(
            status_code=400,
            detail=f"Protein sequence contains non-standard amino-acid characters: {invalid}",
        )
    return seq


def smiles_to_morgan(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    fp_vec = AllChem.GetMorganFingerprintAsBitVect(mol, radius=MORGAN_RADIUS, nBits=MORGAN_BITS)  # type: ignore[attr-defined]
    fp_arr = np.zeros((1,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp_vec, fp_arr)
    return fp_arr


def sequence_to_tensor(sequence: str, tokenizer: TAPETokenizer) -> torch.Tensor:
    dummy = [0] * SEQUENCE_LENGTH
    encoded = list(tokenizer.encode(list(sequence))) + dummy
    while len(encoded) > SEQUENCE_LENGTH:
        encoded.pop(len(encoded) - 1)
    arr = np.zeros(SEQUENCE_LENGTH) + np.array(encoded)
    return torch.LongTensor(arr).unsqueeze(0)


def smiles_to_mol_batch(smiles: str):
    dp = MoleculeDatapoint(smiles=[smiles], sequences=[[""]], targets=[None])
    return MoleculeDataset([dp]).batch_graph()


def run_single_inference(smiles: str, sequence: str, model, scaler, tokenizer, device) -> float:
    empty_cache()
    morgan_fp = smiles_to_morgan(smiles)
    morgan_t = torch.FloatTensor(morgan_fp).unsqueeze(0).to(device)
    seq_t = sequence_to_tensor(sequence, tokenizer).to(device)
    mol_batch = smiles_to_mol_batch(smiles)
    with torch.no_grad():
        output = model(
            mol_batch,
            seq_t,
            morgan_t,
            features_batch=None,
            atom_descriptors_batch=None,
            atom_features_batch=None,
            bond_features_batch=None,
        )
    pred = output.data.cpu().numpy()
    if scaler is not None:
        pred = scaler.inverse_transform(pred)
    return float(pred[0][0])


class PredictRequest(BaseModel):
    dataset: str
    version: str = "baseline"
    smiles: str
    sequence: str


class PredictResponse(BaseModel):
    prediction: float
    dataset: str
    version: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/debug/memory")
def debug_memory():
    rss_mb: Optional[float] = None
    peak_rss_mb: Optional[float] = None

    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    rss_mb = round(kb / 1024.0, 2)
                    break
    except OSError:
        pass

    try:
        import resource  # type: ignore[import-not-found]
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_rss_mb = round(kb / 1024.0, 2)
    except Exception:
        pass

    return {"rss_mb": rss_mb, "peak_rss_mb": peak_rss_mb}


@app.get("/models")
def list_models():
    registry = load_registry()
    return {"models": {ds: list(versions.keys()) for ds, versions in registry.items()}}


@app.post("/predict", response_model=PredictResponse)
def predict_single(req: PredictRequest):
    smiles = validate_smiles(req.smiles)
    sequence = validate_sequence(req.sequence)
    model, scaler, tokenizer, device = get_model_bundle(req.dataset, req.version)
    pred = run_single_inference(smiles, sequence, model, scaler, tokenizer, device)
    return PredictResponse(prediction=pred, dataset=req.dataset, version=req.version)


@app.post("/predict_batch")
async def predict_batch(
    file: UploadFile = File(...),
    dataset: str = Form("davis"),
    version: str = Form("baseline"),
):
    raw_bytes = await file.read()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="CSV file must be UTF-8 encoded.") from exc

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or "smiles" not in reader.fieldnames or "sequence" not in reader.fieldnames:
        raise HTTPException(status_code=400, detail="CSV must contain 'smiles' and 'sequence' columns.")

    rows = list(reader)
    if not rows:
        raise HTTPException(status_code=400, detail="CSV contains no data rows.")
    if len(rows) > MAX_BATCH_ROWS:
        raise HTTPException(
            status_code=400,
            detail=f"Batch size {len(rows)} exceeds maximum allowed rows ({MAX_BATCH_ROWS}).",
        )

    model, scaler, tokenizer, device = get_model_bundle(dataset, version)

    has_label = "label" in reader.fieldnames
    preds: List[float] = []
    labels: List[float] = []

    for idx, row in enumerate(rows):
        try:
            smiles = validate_smiles(row.get("smiles") or "")
            sequence = validate_sequence(row.get("sequence") or "")
        except HTTPException as exc:
            raise HTTPException(status_code=400, detail=f"Row {idx}: {exc.detail}") from exc

        pred = run_single_inference(smiles, sequence, model, scaler, tokenizer, device)
        preds.append(pred)

        label_raw = row.get("label")
        if has_label and label_raw is not None and label_raw != "":
            try:
                labels.append(float(label_raw))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Row {idx}: invalid numeric label {label_raw!r}") from exc

    if not preds:
        raise HTTPException(status_code=400, detail="CSV contains no data rows.")

    mse: Optional[float] = None
    ci: Optional[float] = None
    if has_label and len(labels) == len(preds):
        mse = float(mean_squared_error(labels, preds))
        try:
            ci = float(concordance_index(labels, preds))
        except ZeroDivisionError:
            ci = None

    return {
        "dataset": dataset,
        "version": version,
        "count": len(preds),
        "predictions": preds,
        "mse": mse,
        "ci": ci,
    }
