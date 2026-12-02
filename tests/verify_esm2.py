"""Extra validation suite (A2, B, C, D, E) for ext/esm2."""
import csv
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import torch
from tape import TAPETokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "model"
sys.path.insert(0, str(MODEL_DIR))

from chemprop.args import TrainArgs  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.data import MoleculeDataLoader, MoleculeDataset, empty_cache, get_data  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.data.data import MoleculeDatapoint  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.features import set_explicit_h, set_reaction  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.features.esm2_cache import batch_esm2_embeddings, load_esm2_cache  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.models import InteractionModel  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.train.lamb import Lamb  # noqa: E402  # pyright: ignore[reportMissingImports]
from chemprop.utils import get_loss_func, load_checkpoint  # noqa: E402  # pyright: ignore[reportMissingImports]


def section(title: str):
    print(f"\n==================== {title} ====================")


# ==============================================================================
# A(2): Per-batch training loss comparison: guard-v1 vs HEAD on toy_dataset
# ==============================================================================
section("A(2) Default-path per-batch loss: guard-v1 vs HEAD")

batch_runner = """
import sys, json, torch
from tape import TAPETokenizer
sys.path.insert(0, sys.argv[1])
from chemprop.args import TrainArgs
from chemprop.data import get_data, MoleculeDataLoader, set_cache_graph
from chemprop.features import set_explicit_h, set_reaction
from chemprop.models import InteractionModel
from chemprop.train.lamb import Lamb
from chemprop.utils import get_loss_func
import numpy as np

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

with tempfile.TemporaryDirectory() as tmp_guard, tempfile.TemporaryDirectory() as tmp_out1, tempfile.TemporaryDirectory() as tmp_out2:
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

    l_guard = run_batch_losses(guard_model_dir, tmp_out1)
    l_head = run_batch_losses(str(MODEL_DIR), tmp_out2)
    first_div = None
    for idx, (a, b) in enumerate(zip(l_guard, l_head)):
        diff = abs(a - b)
        if first_div is None and diff > 0:
            first_div = (idx, a, b, diff)
        print(f"  batch {idx:2d}: guard-v1={a:.8f} | HEAD={b:.8f} | diff={diff:.3e}")
    print(f"First divergence: {first_div}")


# ==============================================================================
# B: Pooling correctness (numpy hand-calc vs InteractionModel, and 1e6 pad test)
# ==============================================================================
section("B. Pooling correctness")
torch.manual_seed(42)
args_b = TrainArgs().parse_args([
    "--data_path", str(MODEL_DIR / "toy_dataset" / "novel_pair_0_train.csv"),
    "--dataset_type", "regression", "--save_dir", ".", "--target_columns", "label", "--protein_encoder", "esm2", "--no_cuda",
])
args_b._task_names = ["label"]
args_b.esm2_dim = 480
model_b = InteractionModel(args_b).eval()

captured = {}
def hook_cab(mod, inp, out):
    captured["protein_tensor"] = inp[2].detach().cpu().numpy()
h = model_b.CAB.register_forward_hook(hook_cab)

B, L, D = 3, 20, 480
lengths = [5, 12, 20]
rng = np.random.default_rng(7)
emb_np = rng.normal(size=(B, L, D)).astype(np.float32)
mask_np = np.zeros((B, L), dtype=bool)
for i, ln in enumerate(lengths):
    mask_np[i, :ln] = True

# Build dummy compound inputs
row0 = next(csv.DictReader(open(MODEL_DIR / "toy_dataset" / "novel_pair_0_test.csv", encoding="utf-8")))
dps_b = [MoleculeDatapoint(smiles=[row0["smiles"]], sequences=[row0["sequence"]], targets=[[0.0]]) for _ in range(B)]
ds_b = MoleculeDataset(dps_b)
mol_b = ds_b.batch_graph()
add_b = torch.Tensor(np.array(ds_b.add_features()))

with torch.no_grad():
    out_clean = model_b(mol_b, torch.from_numpy(emb_np), add_b, prot_mask=torch.from_numpy(mask_np)).numpy()
pt_clean = captured["protein_tensor"].copy()

# Hand calculation in numpy: LayerNorm(480) -> Linear(480, 300) -> masked mean over valid positions
ln_w = model_b.esm2_adapter[0].weight.detach().numpy()
ln_b = model_b.esm2_adapter[0].bias.detach().numpy()
ln_eps = model_b.esm2_adapter[0].eps
fc_w = model_b.esm2_adapter[1].weight.detach().numpy()
fc_b = model_b.esm2_adapter[1].bias.detach().numpy()

hand_out = np.zeros((B, 300), dtype=np.float32)
for i, ln in enumerate(lengths):
    valid_x = emb_np[i, :ln, :]  # (ln, 480)
    mean = valid_x.mean(axis=-1, keepdims=True)
    var = valid_x.var(axis=-1, keepdims=True)  # unbiased=False matches nn.LayerNorm
    normed = (valid_x - mean) / np.sqrt(var + ln_eps) * ln_w + ln_b
    proj = normed @ fc_w.T + fc_b  # (ln, 300)
    hand_out[i] = proj.mean(axis=0)

pool_diff = float(np.max(np.abs(pt_clean - hand_out)))
print(f"Max abs diff (module protein_tensor vs numpy hand-calc): {pool_diff:.3e}")
assert pool_diff < 1e-5

emb_corrupt = emb_np.copy()
emb_corrupt[~mask_np] = 1e6
with torch.no_grad():
    out_corrupt = model_b(mol_b, torch.from_numpy(emb_corrupt), add_b, prot_mask=torch.from_numpy(mask_np)).numpy()
pt_corrupt = captured["protein_tensor"].copy()
pad_corrupt_diff = float(np.max(np.abs(pt_clean - pt_corrupt)))
out_corrupt_diff = float(np.max(np.abs(out_clean - out_corrupt)))
print(f"Padded positions set to 1e6 -> protein_tensor diff={pad_corrupt_diff:.3e}, model output diff={out_corrupt_diff:.3e}")
assert pad_corrupt_diff == 0.0 and out_corrupt_diff == 0.0
h.remove()


# ==============================================================================
# C: Protein sensitivity (8 real Davis proteins + 1 fixed compound)
# ==============================================================================
section("C. Protein sensitivity (8 Davis proteins, 1 fixed compound)")
set_explicit_h(False)
set_reaction(False, "reac_diff")
empty_cache()

cache, _ = load_esm2_cache("esm2_cache", "esm2_t12_35M_UR50D", 500)
davis_rows = list(csv.DictReader(open(MODEL_DIR / "data" / "davis_novel_pair" / "novel_pair_0_test.csv", encoding="utf-8")))
fixed_smiles = davis_rows[0]["smiles"]
seen_seq = set()
eight_seqs = []
for r in davis_rows:
    if r["sequence"] not in seen_seq:
        seen_seq.add(r["sequence"])
        eight_seqs.append((r["protein_name"], r["sequence"]))
    if len(eight_seqs) == 8:
        break

torch.manual_seed(123)
model_c = InteractionModel(args_b).eval()
cap_c = {}
hc = model_c.CAB.register_forward_hook(lambda m, inp, out: cap_c.update({"pt": inp[2].detach().cpu().numpy()}))

dps_c = [MoleculeDatapoint(smiles=[fixed_smiles], sequences=[s], targets=[[0.0]]) for _, s in eight_seqs]
ds_c = MoleculeDataset(dps_c)
seq_t_c, mask_c = batch_esm2_embeddings(ds_c.sequences(), cache, 500)
with torch.no_grad():
    preds_c = model_c(ds_c.batch_graph(), seq_t_c, torch.Tensor(np.array(ds_c.add_features())), prot_mask=mask_c).squeeze(-1).numpy()
hc.remove()

for (pname, _), p in zip(eight_seqs, preds_c):
    print(f"  {pname:10s}: pred={p:.6f}")
print(f"Predictions std: {np.std(preds_c):.6f}")

pt_c = cap_c["pt"]  # (8, 300)
norms = np.linalg.norm(pt_c, axis=1, keepdims=True)
cos_mat = (pt_c / np.clip(norms, 1e-12, None)) @ (pt_c / np.clip(norms, 1e-12, None)).T
off_diag = cos_mat[~np.eye(8, dtype=bool)]
zero_frac = float(np.mean(pt_c == 0.0))
print(f"Pooled (8, 300) pairwise cosine sim (off-diag): min={off_diag.min():.4f}, mean={off_diag.mean():.4f}, max={off_diag.max():.4f}")
print(f"Fraction of exactly-zero entries in pooled (8, 300): {zero_frac:.6f}")


# ==============================================================================
# D: Gradient flow on a real Davis batch
# ==============================================================================
section("D. Gradient flow")
model_d = InteractionModel(args_b).train()
opt_d = Lamb(model_d.parameters(), lr=args_b.lamp_lr, weight_decay=0.01, betas=(.9, .999), adam=True)
loss_fn_d = get_loss_func(args_b)

dps_d = [MoleculeDatapoint(smiles=[r["smiles"]], sequences=[r["sequence"]], targets=[[float(r["label"])]]) for r in davis_rows[:16]]
ds_d = MoleculeDataset(dps_d)
seq_t_d, mask_d = batch_esm2_embeddings(ds_d.sequences(), cache, 500)
targets_d = torch.Tensor([[float(r["label"])] for r in davis_rows[:16]])

before_weights = {k: v.detach().clone() for k, v in model_d.esm2_adapter.named_parameters()}
model_d.zero_grad()
preds_d = model_d(ds_d.batch_graph(), seq_t_d, torch.Tensor(np.array(ds_d.add_features())), prot_mask=mask_d)
loss_d = loss_fn_d(preds_d, targets_d)
loss_d.backward()

for name, param in model_d.esm2_adapter.named_parameters():
    gnorm = float(param.grad.norm().item())
    is_finite = bool(torch.isfinite(param.grad).all().item())
    print(f"  adapter.{name:10s}: grad_norm={gnorm:.6e}, finite={is_finite}")
    assert gnorm > 0 and is_finite

opt_d.step()
for name, param in model_d.esm2_adapter.named_parameters():
    w_diff = float((param.detach() - before_weights[name]).abs().max().item())
    print(f"  adapter.{name:10s}: max_weight_change_after_step={w_diff:.6e}")
    assert w_diff > 0


# ==============================================================================
# E: Stronger overfit (32 pairs, 300 epochs) + round-trip check
# ==============================================================================
section("E. Stronger overfit (32 pairs, 300 epochs) + round-trip")
with tempfile.TemporaryDirectory() as d_e:
    sub_csv = Path(d_e) / "davis_32.csv"
    with open(MODEL_DIR / "data" / "davis_novel_pair" / "novel_pair_0_train.csv", encoding="utf-8") as fin, \
         open(sub_csv, "w", encoding="utf-8", newline="") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        for i, row in enumerate(reader):
            writer.writerow(row)
            if i == 32:
                break

    save_e = Path(d_e) / "run_300"
    subprocess.run([
        sys.executable, "train.py",
        "--data_path", str(sub_csv),
        "--separate_val_path", str(sub_csv),
        "--separate_test_path", str(sub_csv),
        "--metric", "mse", "--dataset_type", "regression",
        "--save_dir", str(save_e), "--target_columns", "label",
        "--epochs", "300", "--ensemble_size", "1", "--num_folds", "1",
        "--batch_size", "16", "--aggregation", "mean", "--dropout", "0.1",
        "--seed", "0", "--pytorch_seed", "0", "--protein_encoder", "esm2",
        "--save_preds", "--no_cuda",
    ], cwd=str(MODEL_DIR), capture_output=True, text=True, check=True)

    vlog = (save_e / "verbose.log").read_text(encoding="utf-8")
    import re
    mses = [float(x) for x in re.findall(r"Validation mse\s*=\s*([0-9eE.+\-]+)", vlog)]
    print(f"  Overfit MSE: epoch0={mses[0]:.4f}, epoch100={mses[100]:.4f}, epoch200={mses[200]:.4f}, final(epoch299)={mses[-1]:.4f}, min={min(mses):.4f}")
    assert min(mses) < 1.0, f"Training/eval MSE did not drop below 1.0: min={min(mses)}"

    in_train_preds = np.array([float(r["label"]) for r in csv.DictReader(open(save_e / "test_preds.csv", encoding="utf-8"))])
    pred_out = Path(d_e) / "predict_out.csv"
    subprocess.run([
        sys.executable, "predict.py",
        "--test_path", str(sub_csv),
        "--checkpoint_path", str(save_e / "fold_0" / "model_0" / "model.pt"),
        "--preds_path", str(pred_out),
        "--no_cuda",
    ], cwd=str(MODEL_DIR), capture_output=True, text=True, check=True)
    reload_preds = np.array([float(r["label"]) for r in csv.DictReader(open(pred_out, encoding="utf-8"))])

    abs_diff = np.abs(in_train_preds - reload_preds)
    rel_diff = abs_diff / np.clip(np.abs(in_train_preds), 1e-12, None)
    print(f"  Prediction magnitudes: min={in_train_preds.min():.4f}, mean={in_train_preds.mean():.4f}, max={in_train_preds.max():.4f}")
    print(f"  Round-trip max_abs_diff={abs_diff.max():.3e}, max_rel_diff={rel_diff.max():.3e}")
