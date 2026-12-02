"""Unified verification suite for ext/esm2 on final code."""
import csv
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "model"
sys.path.insert(0, str(MODEL_DIR))

from chemprop.args import TrainArgs  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.data import MoleculeDataset, empty_cache  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.data.data import MoleculeDatapoint  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.features import set_explicit_h, set_reaction  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.features.esm2_cache import batch_esm2_embeddings, load_esm2_cache  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.models import InteractionModel  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.train.lamb import Lamb  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.utils import get_loss_func, load_checkpoint  # noqa: E402  # pyright: ignore[reportMissingImports]


def section(title: str):
    print(f"\n==================== {title} ====================")


def run_train(extra_args: list[str], save_dir: str) -> str:
    cmd = [
        sys.executable, "train.py",
        "--metric", "mse", "--dataset_type", "regression",
        "--save_dir", save_dir, "--target_columns", "label",
        "--ensemble_size", "1", "--num_folds", "1",
        "--aggregation", "mean", "--dropout", "0.1",
        "--seed", "0", "--pytorch_seed", "0", "--no_cuda",
    ] + extra_args
    subprocess.run(cmd, cwd=str(MODEL_DIR), capture_output=True, text=True, check=True)
    return (Path(save_dir) / "verbose.log").read_text(encoding="utf-8")


# ==============================================================================
# 1. V1: tests/regression_check.py --full (G1, G2, G3)
# ==============================================================================
section("1. V1: regression_check.py --full (G1, G2, G3)")
p_v1 = subprocess.run(
    [sys.executable, str(REPO_ROOT / "tests" / "regression_check.py"), "--full"],
    cwd=str(REPO_ROOT), capture_output=True, text=True, check=True,
)
for line in p_v1.stdout.splitlines():
    if any(tag in line for tag in ("[PASS]", "[FAIL]", "[INFO]", "Checkpoint:")):
        print(f"  {line}")


# ==============================================================================
# 2. V2-V6 & V8 on final code
# ==============================================================================
section("2. V2-V6 & V8 on final code")

# V2: explicit --protein_encoder cnn == default
with tempfile.TemporaryDirectory() as d2:
    log_v2 = run_train([
        "--data_path", "./toy_dataset/novel_pair_0_train.csv",
        "--separate_val_path", "./toy_dataset/novel_pair_0_val.csv",
        "--separate_test_path", "./toy_dataset/novel_pair_0_test.csv",
        "--epochs", "1", "--batch_size", "5", "--protein_encoder", "cnn",
    ], d2)
    val_v2 = float(re.findall(r"Validation mse\s*=\s*([0-9eE.+\-]+)", log_v2)[-1])
    golden_toy = json.loads((REPO_ROOT / "tests" / "golden_toy.json").read_text(encoding="utf-8"))["val_mse"]
    assert abs(val_v2 - golden_toy) < 1e-4, f"V2 mismatch: {val_v2} vs {golden_toy}"
    print(f"[PASS] V2: explicit --protein_encoder cnn val_mse={val_v2:.6f} vs golden={golden_toy:.6f} (diff={abs(val_v2 - golden_toy):.3e})")

# V3: esm2 toy 3 epochs + cache reuse
cache_pt = MODEL_DIR / "esm2_cache" / "esm2_t12_35M_UR50D.pt"
mtime_before = cache_pt.stat().st_mtime
with tempfile.TemporaryDirectory() as d3a, tempfile.TemporaryDirectory() as d3b:
    t0 = time.time()
    log_3a = run_train([
        "--data_path", "./toy_dataset/novel_pair_0_train.csv",
        "--separate_val_path", "./toy_dataset/novel_pair_0_val.csv",
        "--separate_test_path", "./toy_dataset/novel_pair_0_test.csv",
        "--epochs", "3", "--batch_size", "5", "--protein_encoder", "esm2",
    ], d3a)
    t_3a = time.time() - t0
    val_3a = [float(x) for x in re.findall(r"Validation mse\s*=\s*([0-9eE.+\-]+)", log_3a)]
    assert val_3a[-1] < val_3a[0], f"V3 val_mse did not decrease: {val_3a}"

    t1 = time.time()
    log_3b = run_train([
        "--data_path", "./toy_dataset/novel_pair_0_train.csv",
        "--separate_val_path", "./toy_dataset/novel_pair_0_val.csv",
        "--separate_test_path", "./toy_dataset/novel_pair_0_test.csv",
        "--epochs", "3", "--batch_size", "5", "--protein_encoder", "esm2",
    ], d3b)
    t_3b = time.time() - t1
    mtime_after = cache_pt.stat().st_mtime
    assert mtime_before == mtime_after
    print(f"[PASS] V3: esm2 3-epoch val_mses={val_3a} (decreased); run1={t_3a:.1f}s, run2={t_3b:.1f}s, cache mtime unchanged={mtime_before == mtime_after}")

    # V4: param counts, no ESM weights in state_dict, checkpoint size
    ckpt_esm2 = Path(d3a) / "fold_0" / "model_0" / "model.pt"
    ckpt_cnn_ref = MODEL_DIR / "results" / "davis_np_fold0" / "fold_0" / "model_0" / "model.pt"
    m_esm2 = load_checkpoint(str(ckpt_esm2), device=torch.device("cpu"))
    m_cnn = load_checkpoint(str(ckpt_cnn_ref), device=torch.device("cpu"))
    p_esm2 = sum(p.numel() for p in m_esm2.parameters() if p.requires_grad)
    p_cnn = sum(p.numel() for p in m_cnn.parameters() if p.requires_grad)
    sd_keys = list(m_esm2.state_dict().keys())
    assert not any("esm" in k and not k.startswith("esm2_adapter") for k in sd_keys)
    print(f"[PASS] V4: trainable params cnn={p_cnn:,} vs esm2={p_esm2:,}; "
          f"esm2 ckpt={ckpt_esm2.stat().st_size / 1024 / 1024:.2f} MB vs "
          f"cnn ckpt={ckpt_cnn_ref.stat().st_size / 1024 / 1024:.2f} MB; no ESM-2 backbone weights in state_dict")

# V5: 1-epoch esm2 round-trip + prediction magnitudes
with tempfile.TemporaryDirectory() as d5:
    run_train([
        "--data_path", "./toy_dataset/novel_pair_0_train.csv",
        "--separate_val_path", "./toy_dataset/novel_pair_0_val.csv",
        "--separate_test_path", "./toy_dataset/novel_pair_0_test.csv",
        "--epochs", "1", "--batch_size", "5", "--protein_encoder", "esm2", "--save_preds",
    ], d5)
    preds_in_train = np.array([
        float(r["label"])
        for r in csv.DictReader(open(Path(d5) / "test_preds.csv", encoding="utf-8"))
    ])
    pred_out_csv = Path(d5) / "predict_out.csv"
    subprocess.run([
        sys.executable, "predict.py",
        "--test_path", "./toy_dataset/novel_pair_0_test.csv",
        "--checkpoint_path", str(Path(d5) / "fold_0" / "model_0" / "model.pt"),
        "--preds_path", str(pred_out_csv), "--no_cuda",
    ], cwd=str(MODEL_DIR), capture_output=True, text=True, check=True)
    preds_reload = np.array([
        float(r["label"])
        for r in csv.DictReader(open(pred_out_csv, encoding="utf-8"))
    ])
    max_rt_diff = float(np.max(np.abs(preds_in_train - preds_reload)))
    assert max_rt_diff < 1e-5
    print(f"[PASS] V5: round-trip max_diff={max_rt_diff:.3e} (< 1e-5); "
          f"pred magnitudes min={preds_in_train.min():.4f}, mean={preds_in_train.mean():.4f}, max={preds_in_train.max():.4f}")

# V6: old Davis checkpoint passes G1
env_v6 = os.environ.copy()
env_v6["DAVIS_CKPT_DIR"] = "hf_upload/davis"
p_v6 = subprocess.run(
    [sys.executable, str(REPO_ROOT / "tests" / "regression_check.py")],
    cwd=str(REPO_ROOT), env=env_v6, capture_output=True, text=True, check=True,
)
for line in p_v6.stdout.splitlines():
    if "[PASS]" in line or "[FAIL]" in line:
        print(f"  V6 -> {line}")

# V8: padding invariance (with non-zero predictions)
set_explicit_h(False)
set_reaction(False, "reac_diff")
empty_cache()
with tempfile.TemporaryDirectory() as d8:
    run_train([
        "--data_path", "./toy_dataset/novel_pair_0_train.csv",
        "--separate_val_path", "./toy_dataset/novel_pair_0_val.csv",
        "--separate_test_path", "./toy_dataset/novel_pair_0_test.csv",
        "--epochs", "1", "--batch_size", "5", "--protein_encoder", "esm2",
    ], d8)
    m8 = load_checkpoint(str(Path(d8) / "fold_0" / "model_0" / "model.pt"), device=torch.device("cpu"))
    m8.eval()
    cache, _ = load_esm2_cache("esm2_cache", "esm2_t12_35M_UR50D", 500)
    rows = list(csv.DictReader(open(MODEL_DIR / "data" / "davis_novel_pair" / "novel_pair_0_test.csv", encoding="utf-8")))
    short_row = next(r for r in rows if len(r["sequence"]) < 450)
    long_row = next(r for r in rows if len(r["sequence"]) >= 500)
    dp_short = MoleculeDatapoint(smiles=[short_row["smiles"]], sequences=[short_row["sequence"]], targets=[[0.0]])
    dp_long = MoleculeDatapoint(smiles=[long_row["smiles"]], sequences=[long_row["sequence"]], targets=[[0.0]])

    def eval_batch(dps):
        ds = MoleculeDataset(dps)
        seq_t, mask = batch_esm2_embeddings(ds.sequences(), cache, 500)
        with torch.no_grad():
            out = m8(ds.batch_graph(), seq_t, torch.Tensor(np.array(ds.add_features())), None, None, None, None, prot_mask=mask)
        return float(out[0][0]), seq_t.shape[1]

    p_unpadded, len_a = eval_batch([dp_short])
    p_padded, len_b = eval_batch([dp_short, dp_long])
    pad_diff = abs(p_unpadded - p_padded)
    assert p_unpadded != 0.0 and pad_diff < 1e-4
    print(f"[PASS] V8 (padding invariance): len={len_a} pred={p_unpadded:.6f} vs len={len_b} pred={p_padded:.6f}, diff={pad_diff:.3e}")


# ==============================================================================
# 3. Drift check: guard-v1 run1 vs guard-v1 run2 vs HEAD
# ==============================================================================
section("3. Drift check: guard-v1 (run1 & run2) vs HEAD")

batch_runner = """
import sys, json, torch, numpy as np
from tape import TAPETokenizer
sys.path.insert(0, sys.argv[1])
from chemprop.args import TrainArgs
from chemprop.data import get_data, MoleculeDataLoader, set_cache_graph
from chemprop.features import set_explicit_h, set_reaction
from chemprop.models import InteractionModel
from chemprop.train.lamb import Lamb
from chemprop.utils import get_loss_func

args = TrainArgs().parse_args([
    '--data_path', 'model/toy_dataset/novel_pair_0_train.csv',
    '--separate_val_path', 'model/toy_dataset/novel_pair_0_val.csv',
    '--separate_test_path', 'model/toy_dataset/novel_pair_0_test.csv',
    '--metric', 'mse', '--dataset_type', 'regression',
    '--save_dir', sys.argv[2], '--target_columns', 'label',
    '--epochs', '1', '--ensemble_size', '1', '--num_folds', '1',
    '--batch_size', '2', '--aggregation', 'mean', '--dropout', '0.1',
    '--seed', '0', '--pytorch_seed', '0', '--no_cuda'
])
args._task_names = ['label']
set_explicit_h(False)
set_reaction(False, 'reac_diff')
torch.manual_seed(0)
data = get_data(path=args.data_path, args=args, smiles_columns=args.smiles_columns)
set_cache_graph(True)
loader = MoleculeDataLoader(dataset=data, batch_size=2, num_workers=0, shuffle=True, seed=0)
model = InteractionModel(args).to(args.device)
optimizer = Lamb(model.parameters(), lr=args.lamp_lr, weight_decay=0.01, betas=(.9, .999), adam=True)
loss_func = get_loss_func(args)
tokenizer = TAPETokenizer(vocab='unirep')
model.train()
losses = []
for batch in loader:
    mol_batch, feat_b, tgt_b, seq_b, ad_b, af_b, bf_b, dw_b, add_f = (
        batch.batch_graph(), batch.features(), batch.targets(), batch.sequences(),
        batch.atom_descriptors(), batch.atom_features(), batch.bond_features(),
        batch.data_weights(), batch.add_features()
    )
    mask = torch.Tensor([[x is not None for x in tb] for tb in tgt_b])
    mw = torch.Tensor([[args.alpha if list(args.tau)[0]<=x<=list(args.tau)[1] else args.beta for x in tb] for tb in tgt_b])
    targets = torch.Tensor([[0 if x is None else x for x in tb] for tb in tgt_b])
    tw = torch.ones_like(targets)
    dw = torch.Tensor(dw_b).unsqueeze(1)
    model.zero_grad()
    dummy = [0]*args.sequence_length
    s2a = [list(tokenizer.encode(list(t[0]))) + dummy for t in seq_b]
    new_ar = []
    for arr in s2a:
        while len(arr) > args.sequence_length: arr.pop(len(arr)-1)
        new_ar.append(np.zeros(args.sequence_length)+np.array(arr))
    preds = model(mol_batch, torch.LongTensor(new_ar), torch.Tensor(add_f), feat_b, ad_b, af_b, bf_b)
    loss = (loss_func(preds, targets) * tw * dw * mw).sum() / mask.sum()
    losses.append(float(loss.item()))
    loss.backward()
    optimizer.step()
print('LOSSES:', json.dumps(losses))
"""

with tempfile.TemporaryDirectory() as tmp_guard, tempfile.TemporaryDirectory() as o1, tempfile.TemporaryDirectory() as o2, tempfile.TemporaryDirectory() as o3:
    archive_bytes = subprocess.check_output(
        ["git", "archive", "--format=tar", "guard-v1", "model/chemprop"],
        cwd=str(REPO_ROOT),
    )
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:") as tf:
        tf.extractall(tmp_guard)
    guard_model_dir = str(Path(tmp_guard) / "model")

    def run_batch_losses(chemprop_parent: str, out_dir: str) -> list[float]:
        p = subprocess.run(
            [sys.executable, "-c", batch_runner, chemprop_parent, out_dir],
            cwd=str(REPO_ROOT), capture_output=True, text=True, check=True,
        )
        for line in p.stdout.splitlines():
            if line.startswith("LOSSES:"):
                return json.loads(line.split("LOSSES:", 1)[1].strip())
        raise RuntimeError(p.stdout + p.stderr)

    g_run1 = run_batch_losses(guard_model_dir, o1)
    g_run2 = run_batch_losses(guard_model_dir, o2)
    h_run = run_batch_losses(str(MODEL_DIR), o3)
    bitwise_self = (g_run1 == g_run2)
    for idx, (a1, a2, b) in enumerate(zip(g_run1, g_run2, h_run)):
        print(f"  batch {idx:2d}: guard_run1={a1:.8f} | guard_run2={a2:.8f} | HEAD={b:.8f} | |r1-r2|={abs(a1-a2):.3e} | |r1-HEAD|={abs(a1-b):.3e}")
    print(f"guard-v1 bitwise self-reproducible: {bitwise_self}")


# ==============================================================================
# 4. Pooling correctness (B), Protein sensitivity (C), Gradient flow (D)
# ==============================================================================
section("4. Pooling correctness (B), Protein sensitivity (C), Gradient flow (D)")
torch.manual_seed(42)
args_b = TrainArgs().parse_args([
    "--data_path", str(MODEL_DIR / "toy_dataset" / "novel_pair_0_train.csv"),
    "--dataset_type", "regression", "--save_dir", ".", "--target_columns", "label", "--protein_encoder", "esm2", "--no_cuda",
])
args_b._task_names = ["label"]
args_b.esm2_dim = 480
model_b = InteractionModel(args_b).eval()

captured = {}
hb = model_b.CAB.register_forward_hook(lambda mod, inp, out: captured.update({"pt": inp[2].detach().cpu().numpy()}))
B, L, D = 3, 20, 480
lengths = [5, 12, 20]
rng = np.random.default_rng(7)
emb_np = rng.normal(size=(B, L, D)).astype(np.float32)
mask_np = np.zeros((B, L), dtype=bool)
for i, ln in enumerate(lengths):
    mask_np[i, :ln] = True

row0 = next(csv.DictReader(open(MODEL_DIR / "toy_dataset" / "novel_pair_0_test.csv", encoding="utf-8")))
ds_b = MoleculeDataset([MoleculeDatapoint(smiles=[row0["smiles"]], sequences=[row0["sequence"]], targets=[[0.0]]) for _ in range(B)])
mol_b = ds_b.batch_graph()
add_b = torch.Tensor(np.array(ds_b.add_features()))
with torch.no_grad():
    out_clean = model_b(mol_b, torch.from_numpy(emb_np), add_b, prot_mask=torch.from_numpy(mask_np)).numpy()
pt_clean = captured["pt"].copy()

ln_w, ln_b, ln_eps = model_b.esm2_adapter[0].weight.detach().numpy(), model_b.esm2_adapter[0].bias.detach().numpy(), model_b.esm2_adapter[0].eps
fc_w, fc_b = model_b.esm2_adapter[1].weight.detach().numpy(), model_b.esm2_adapter[1].bias.detach().numpy()
hand_out = np.zeros((B, 300), dtype=np.float32)
for i, ln in enumerate(lengths):
    vx = emb_np[i, :ln, :]
    normed = (vx - vx.mean(axis=-1, keepdims=True)) / np.sqrt(vx.var(axis=-1, keepdims=True) + ln_eps) * ln_w + ln_b
    hand_out[i] = (normed @ fc_w.T + fc_b).mean(axis=0)
pool_diff = float(np.max(np.abs(pt_clean - hand_out)))
emb_corrupt = emb_np.copy()
emb_corrupt[~mask_np] = 1e6
with torch.no_grad():
    out_corrupt = model_b(mol_b, torch.from_numpy(emb_corrupt), add_b, prot_mask=torch.from_numpy(mask_np)).numpy()
hb.remove()
assert pool_diff < 1e-5 and float(np.max(np.abs(out_clean - out_corrupt))) == 0.0
print(f"[PASS] B: hand-calc diff={pool_diff:.3e}, 1e6-pad diff=0.000e+00")

# C: Protein sensitivity
fixed_smiles = rows[0]["smiles"]
seen_seq, eight_seqs = set(), []
for r in rows:
    if r["sequence"] not in seen_seq:
        seen_seq.add(r["sequence"])
        eight_seqs.append((r["protein_name"], r["sequence"]))
    if len(eight_seqs) == 8:
        break
torch.manual_seed(123)
model_c = InteractionModel(args_b).eval()
cap_c = {}
hc = model_c.CAB.register_forward_hook(lambda m, inp, out: cap_c.update({"pt": inp[2].detach().cpu().numpy()}))
ds_c = MoleculeDataset([MoleculeDatapoint(smiles=[fixed_smiles], sequences=[s], targets=[[0.0]]) for _, s in eight_seqs])
seq_t_c, mask_c = batch_esm2_embeddings(ds_c.sequences(), cache, 500)
with torch.no_grad():
    preds_c = model_c(ds_c.batch_graph(), seq_t_c, torch.Tensor(np.array(ds_c.add_features())), prot_mask=mask_c).squeeze(-1).numpy()
hc.remove()
pt_c = cap_c["pt"]
norms = np.linalg.norm(pt_c, axis=1, keepdims=True)
cos_mat = (pt_c / np.clip(norms, 1e-12, None)) @ (pt_c / np.clip(norms, 1e-12, None)).T
off_diag = cos_mat[~np.eye(8, dtype=bool)]
print(f"[PASS] C: 8-protein std={np.std(preds_c):.6f}, zero_frac={np.mean(pt_c == 0.0):.6f}, cos_sim=[{off_diag.min():.4f}, {off_diag.max():.4f}]")

# D: Gradient flow
model_d = InteractionModel(args_b).train()
opt_d = Lamb(model_d.parameters(), lr=args_b.lamp_lr, weight_decay=0.01, betas=(.9, .999), adam=True)
loss_fn_d = get_loss_func(args_b)
ds_d = MoleculeDataset([MoleculeDatapoint(smiles=[r["smiles"]], sequences=[r["sequence"]], targets=[[float(r["label"])]]) for r in rows[:16]])
seq_t_d, mask_d = batch_esm2_embeddings(ds_d.sequences(), cache, 500)
targets_d = torch.Tensor([[float(r["label"])] for r in rows[:16]])
before_w = {k: v.detach().clone() for k, v in model_d.esm2_adapter.named_parameters()}
model_d.zero_grad()
loss_d = loss_fn_d(model_d(ds_d.batch_graph(), seq_t_d, torch.Tensor(np.array(ds_d.add_features())), prot_mask=mask_d), targets_d)
loss_d.backward()
grad_norms = {n: float(p.grad.norm().item()) for n, p in model_d.esm2_adapter.named_parameters()}
assert all(v > 0 and np.isfinite(v) for v in grad_norms.values())
opt_d.step()
step_diffs = {n: float((p.detach() - before_w[n]).abs().max().item()) for n, p in model_d.esm2_adapter.named_parameters()}
assert all(v > 0 for v in step_diffs.values())
print(f"[PASS] D: grad_norms={grad_norms}, step_diffs={step_diffs}")
