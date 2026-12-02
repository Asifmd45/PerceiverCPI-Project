"""Runtime loader for precomputed ESM-2 per-residue embeddings."""
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch

_CACHE_STORE: Dict[Tuple[str, int], Tuple[Dict[str, torch.Tensor], int]] = {}


def _resolve_cache_paths(cache_dir: str, model_name: str) -> Tuple[Path, Path]:
    safe = model_name.replace("/", "__")
    base = Path(cache_dir)
    if not base.is_absolute() and not base.exists():
        model_root = Path(__file__).resolve().parents[2]
        candidate = model_root / base
        if candidate.exists():
            base = candidate
    return base / f"{safe}.pt", base / f"{safe}.meta.json"


def load_esm2_cache(
    cache_dir: str, model_name: str, max_protein_len: int
) -> Tuple[Dict[str, torch.Tensor], int]:
    pt_path, meta_path = _resolve_cache_paths(cache_dir, model_name)
    key = (str(pt_path.resolve()), max_protein_len)
    if key in _CACHE_STORE:
        return _CACHE_STORE[key]

    if not pt_path.is_file():
        raise FileNotFoundError(
            f"ESM-2 cache file not found: {pt_path}. Run scripts/cache_esm2.py first."
        )
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("max_len") is not None and int(meta["max_len"]) != int(max_protein_len):
            raise ValueError(
                f"ESM-2 cache max_len={meta['max_len']} does not match max_protein_len={max_protein_len}"
            )

    cache = torch.load(pt_path, map_location="cpu", weights_only=True)
    if not cache:
        raise ValueError(f"ESM-2 cache is empty: {pt_path}")
    dim = int(next(iter(cache.values())).shape[-1])
    _CACHE_STORE[key] = (cache, dim)
    return cache, dim


def batch_esm2_embeddings(
    protein_sequence_batch: List[List[str]],
    cache: Dict[str, torch.Tensor],
    max_protein_len: int,
) -> Tuple[torch.FloatTensor, torch.BoolTensor]:
    embs = []
    for t in protein_sequence_batch:
        seq = t[0]
        sha = hashlib.sha1(seq.encode("utf-8")).hexdigest()
        if sha not in cache:
            raise KeyError(
                f"Protein sequence missing from ESM-2 cache (sha1={sha}, len={len(seq)}). "
                "Re-run scripts/cache_esm2.py on this dataset."
            )
        emb = cache[sha][:max_protein_len]
        embs.append(emb)

    batch_size = len(embs)
    max_len = max(e.shape[0] for e in embs)
    dim = embs[0].shape[1]

    padded = torch.zeros((batch_size, max_len, dim), dtype=torch.float32)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    for i, e in enumerate(embs):
        length = e.shape[0]
        padded[i, :length, :] = e.float()
        mask[i, :length] = True
    return padded, mask
