"""Offline ESM-2 per-residue embedding cache builder and verifier."""
import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer


def resolve_hf_id(model_name: str) -> str:
    return model_name if "/" in model_name else f"facebook/{model_name}"


def cache_paths(cache_dir: Path, model_name: str) -> tuple[Path, Path]:
    safe = model_name.replace("/", "__")
    return cache_dir / f"{safe}.pt", cache_dir / f"{safe}.meta.json"


def seq_key(seq: str) -> str:
    return hashlib.sha1(seq.encode("utf-8")).hexdigest()


def collect_unique_sequences(csv_paths: list[Path]) -> list[str]:
    seen = set()
    seqs = []
    for p in csv_paths:
        with open(p, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                s = row["sequence"]
                if s not in seen:
                    seen.add(s)
                    seqs.append(s)
    return seqs


def encode_batch(model, tokenizer, batch_seqs: list[str], max_len: int, device: torch.device, use_fp16: bool):
    truncated = [s[:max_len] for s in batch_seqs]
    enc = tokenizer(
        truncated,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_len + 2,
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        if use_fp16:
            with torch.cuda.amp.autocast(dtype=torch.float16):
                out = model(input_ids=input_ids, attention_mask=attention_mask)
        else:
            out = model(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state  # (B, L_tok, D)

    cls_id = tokenizer.cls_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    results = []
    for i in range(len(batch_seqs)):
        ids_i = input_ids[i]
        mask_i = attention_mask[i].bool()
        valid = mask_i
        if cls_id is not None:
            valid = valid & (ids_i != cls_id)
        if eos_id is not None:
            valid = valid & (ids_i != eos_id)
        if pad_id is not None:
            valid = valid & (ids_i != pad_id)
        emb = hidden[i][valid][:max_len].to(dtype=torch.float16, device="cpu").contiguous()
        results.append(emb)
    return results


def main():
    parser = argparse.ArgumentParser(description="Precompute and cache frozen ESM-2 embeddings.")
    parser.add_argument("--csvs", nargs="+", required=True, help="One or more CSV files with a 'sequence' column.")
    parser.add_argument("--esm2_model", default="esm2_t12_35M_UR50D", help="ESM-2 model name.")
    parser.add_argument("--esm2_cache_dir", default="esm2_cache", help="Output cache directory.")
    parser.add_argument("--max_protein_len", type=int, default=500, help="Max residues per protein.")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for ESM-2 forward passes.")
    parser.add_argument("--verify", action="store_true", help="Run integrity and 3-sequence reproducibility checks.")
    args = parser.parse_args()

    t0 = time.time()
    csv_paths = [Path(p) for p in args.csvs]
    unique_seqs = collect_unique_sequences(csv_paths)
    print(f"Unique sequences across {len(csv_paths)} CSV(s): {len(unique_seqs)}")

    cache_dir = Path(args.esm2_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    pt_path, meta_path = cache_paths(cache_dir, args.esm2_model)

    existing: dict[str, torch.Tensor] = {}
    if pt_path.is_file():
        existing = torch.load(pt_path, map_location="cpu", weights_only=True)
        print(f"Loaded existing cache entries: {len(existing)}")

    missing = [s for s in unique_seqs if seq_key(s) not in existing]
    print(f"Missing sequences to encode: {len(missing)}")

    hf_id = resolve_hf_id(args.esm2_model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"

    tokenizer = None
    model = None
    if missing or args.verify:
        print(f"Loading {hf_id} on {device} (fp16={use_fp16})...")
        tokenizer = AutoTokenizer.from_pretrained(hf_id)
        model = AutoModel.from_pretrained(hf_id).to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False

    if missing:
        # Sort by truncated length to minimize padding overhead
        missing_sorted = sorted(missing, key=lambda s: min(len(s), args.max_protein_len))
        for start in range(0, len(missing_sorted), args.batch_size):
            batch_seqs = missing_sorted[start : start + args.batch_size]
            embs = encode_batch(model, tokenizer, batch_seqs, args.max_protein_len, device, use_fp16)
            for s, emb in zip(batch_seqs, embs):
                existing[seq_key(s)] = emb
            if (start // args.batch_size) % 10 == 0 or start + len(batch_seqs) == len(missing_sorted):
                print(f"  Encoded {min(start + len(batch_seqs), len(missing_sorted))}/{len(missing_sorted)}")

        torch.save(existing, pt_path)

    sample_emb = next(iter(existing.values()))
    dim = int(sample_emb.shape[-1])
    revision = None
    if model is not None and hasattr(model.config, "_commit_hash"):
        revision = model.config._commit_hash
    elif meta_path.is_file():
        revision = json.loads(meta_path.read_text(encoding="utf-8")).get("revision")

    meta = {
        "model": args.esm2_model,
        "hf_id": hf_id,
        "revision": revision,
        "dim": dim,
        "max_len": args.max_protein_len,
        "count": len(existing),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    elapsed = time.time() - t0
    size_mb = pt_path.stat().st_size / (1024 * 1024)
    print(f"Saved cache: {pt_path} ({size_mb:.2f} MB), dim={dim}, count={len(existing)}, elapsed={elapsed:.1f}s")

    if args.verify:
        bad_nan = sum(1 for v in existing.values() if torch.isnan(v).any() or torch.isinf(v).any())
        bad_shape = sum(
            1 for v in existing.values()
            if v.ndim != 2 or v.shape[0] < 1 or v.shape[0] > args.max_protein_len or v.shape[1] != dim
        )
        missing_after = sum(1 for s in unique_seqs if seq_key(s) not in existing)
        print(f"[CHECK] NaN/Inf tensors: {bad_nan}, bad shapes: {bad_shape}, missing CSV seqs: {missing_after}")
        assert bad_nan == 0 and bad_shape == 0 and missing_after == 0

        rng = random.Random(0)
        sample_seqs = rng.sample(unique_seqs, min(3, len(unique_seqs)))
        recomputed = encode_batch(model, tokenizer, sample_seqs, args.max_protein_len, device, use_fp16)
        max_diff = max(
            float((recomp.float() - existing[seq_key(s)].float()).abs().max())
            for s, recomp in zip(sample_seqs, recomputed)
        )
        print(f"[CHECK] Recomputed {len(sample_seqs)} random sequences: max_diff={max_diff:.3e}")
        assert max_diff < 1e-3


if __name__ == "__main__":
    main()
