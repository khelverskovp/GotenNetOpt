"""
train_gotennet_gnnopt.py
========================
Trains GotenNet from scratch on the GNNOpt dielectric dataset
(absorption_mp_data.pkl), replicating their exact data pipeline,
train/valid/test split, loss function, optimizer, and evaluation metrics.

Usage
-----
    python train_gotennet_gnnopt.py \
        --data_file ./data/absorption_mp_data.pkl \
        --idx_dir   model \
        --target    eps1         # eps1 = real dielectric (default), eps2 = imaginary

    # To generate NEW split indices instead of loading saved ones:
        --generate_split

Outputs
-------
    gotennet_gnnopt_last.pt        — final checkpoint (last epoch)
    gotennet_gnnopt_history.txt    — epoch, train_loss, valid_loss
"""

import argparse
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from ase import Atom
from ase.neighborlist import neighbor_list
from mendeleev import element
from scipy.interpolate import interp1d
from tqdm import tqdm

from gotenNet import GotenNet, GotenNetConfig


# ============================================================
# 1.  Periodic-table feature tables
# ============================================================

def build_feature_tables():
    """Pyykkö covalent radii [Å] and type encoding for Z=1..118."""
    type_encoding = {}
    cov_radii_pm = []
    for Z in range(1, 119):
        specie = Atom(Z)
        type_encoding[specie.symbol] = Z - 1
        r_pm = element(specie.symbol).covalent_radius_pyykko
        cov_radii_pm.append(float(r_pm) if r_pm is not None else 150.0)
    cov_radii_A = torch.tensor(cov_radii_pm, dtype=torch.float32) / 100.0
    return type_encoding, cov_radii_A


# 25-dim (7 periods + 18 groups)
_PERIOD = (
    [1]*2 + [2]*8 + [3]*8 + [4]*18 + [5]*18 +
    [6]*32 + [7]*32
)
_GROUP = (
    [1,18] +
    [1,2,13,14,15,16,17,18]*2 +
    [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18]*2 +
    # period 6: Cs-Ba (1,2), La-Lu lanthanides (group 3), Hf-Rn (4-18)
    [1,2] + [3]*15 + [4,5,6,7,8,9,10,11,12,13,14,15,16,17,18] +
    # period 7: Fr-Ra (1,2), Ac-Lr actinides (group 3), Rf-Og (4-18)
    [1,2] + [3]*15 + [4,5,6,7,8,9,10,11,12,13,14,15,16,17,18]
)

def _build_gp_table():
    n = min(len(_PERIOD), len(_GROUP), 118)
    table = torch.zeros(n, 25)
    for i in range(n):
        p, g = _PERIOD[i] - 1, _GROUP[i] - 1
        if 0 <= p < 7:  table[i, p]     = 1.0
        if 0 <= g < 18: table[i, 7 + g] = 1.0
    return table  # [118, 25]

_GP_TABLE = _build_gp_table()


# ============================================================
# 2.  Graph construction
# ============================================================

def build_graph(entry, type_encoding, cov_radii_A,
                scale_data, target_col, r_max=6.0):
    struct  = entry.structure
    symbols = list(struct.symbols)
    pos     = torch.from_numpy(struct.positions.copy()).float()
    lattice = torch.from_numpy(struct.cell.array.copy()).float()
    N       = pos.shape[0]

    edge_src, edge_dst, edge_shift = neighbor_list(
        "ijS", a=struct, cutoff=r_max, self_interaction=True
    )
    edge_shift_t = torch.tensor(edge_shift, dtype=torch.float32)
    edge_vec = (
        pos[torch.from_numpy(edge_dst)]
        - pos[torch.from_numpy(edge_src)]
        + torch.einsum('ni,ij->nj', edge_shift_t, lattice)
    )
    r = edge_vec.norm(dim=1).clamp(min=1e-8)
    u = edge_vec / r.unsqueeze(-1)

    edge_index = torch.stack([
        torch.from_numpy(edge_src).long(),
        torch.from_numpy(edge_dst).long(),
    ], dim=1)

    Z_idx     = [type_encoding[s] for s in symbols]
    node_feat = _GP_TABLE[Z_idx]      # [N, 25]
    cov_rad   = cov_radii_A[Z_idx]   # [N]

    target = torch.from_numpy(
        np.array(getattr(entry, target_col), dtype=np.float32) / scale_data
    )  # [251]

    return {
        "node_features":    node_feat,
        "cov_radius":       cov_rad,
        "node_coordinates": pos,
        "edge_index":       edge_index,
        "edge_lengths":     r,
        "edge_vectors":     u,
        "node_graph_index": torch.zeros(N, dtype=torch.long),
        "target":           target,
    }


# ============================================================
# 3.  Batching 
# ============================================================

def collate(samples):
    node_counts  = [s["node_features"].shape[0] for s in samples]
    node_offsets = np.cumsum([0] + node_counts[:-1])

    edge_index_list = [
        s["edge_index"] + int(off)
        for off, s in zip(node_offsets, samples)
    ]
    node_graph_index = torch.cat([
        torch.full((nc,), gi, dtype=torch.long)
        for gi, nc in enumerate(node_counts)
    ])

    return {
        "node_features":    torch.cat([s["node_features"]    for s in samples]),
        "cov_radius":       torch.cat([s["cov_radius"]       for s in samples]),
        "node_coordinates": torch.cat([s["node_coordinates"] for s in samples]),
        "edge_index":       torch.cat(edge_index_list),
        "edge_lengths":     torch.cat([s["edge_lengths"]     for s in samples]),
        "edge_vectors":     torch.cat([s["edge_vectors"]     for s in samples]),
        "node_graph_index": node_graph_index,
        "target":           torch.stack([s["target"]         for s in samples]),
    }


def dataloader(graphs, batch_size, shuffle=False):
    indices = list(range(len(graphs)))
    if shuffle:
        np.random.shuffle(indices)
    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start:start + batch_size]
        yield collate([graphs[i] for i in batch_idx])


# ============================================================
# 4.  Evaluation metrics
# ============================================================

def weighted_mean(energies, spectra):
    dx  = np.diff(energies, axis=1)
    mid = 0.5 * (spectra[:, :-1] + spectra[:, 1:])
    return (dx * mid).sum(axis=1) / (energies[:, -1] - energies[:, 0]).clip(1e-8)

def r2_score(y_true, y_pred):
    ss_res = ((y_true - y_pred) ** 2).sum()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()
    return float(1 - ss_res / (ss_tot + 1e-12))


# ============================================================
# 5.  One epoch helpers
# ============================================================

def run_epoch(model, graphs, batch_size, loss_fn, device, target,
              optimizer=None, desc=""):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    n_batches  = 0

    with torch.set_grad_enabled(training):
        for batch in tqdm(dataloader(graphs, batch_size, shuffle=training),
                          desc=desc, leave=False,
                          total=math.ceil(len(graphs) / batch_size)):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            pred = model(batch)
            loss = loss_fn(pred, batch["target"])

            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

    return total_loss / max(n_batches, 1)


def predict_all(model, graphs, scale_data, batch_size, device, target, desc=""):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in tqdm(dataloader(graphs, batch_size, shuffle=False),
                          desc=desc, leave=False,
                          total=math.ceil(len(graphs) / batch_size)):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            pred = model(batch)
            preds.append(pred.cpu().numpy() * scale_data)
            trues.append(batch["target"].cpu().numpy() * scale_data)
    return np.concatenate(preds), np.concatenate(trues)


# ============================================================
# 6.  Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_file",      default="data/absorption_mp_data.pkl")
    parser.add_argument("--idx_dir",        default="data")
    parser.add_argument("--run_time",       default="240406",
                        help="Timestamp used in GNNOpt split-index filenames")
    parser.add_argument("--generate_split", action="store_true",
                        help="Generate new random split instead of loading saved indices")
    parser.add_argument("--target",         default="eps1", choices=["eps1", "eps2"],
                        help="eps1 = real dielectric, eps2 = imaginary dielectric")
    parser.add_argument("--epochs",         type=int,   default=200)
    parser.add_argument("--lr",             type=float, default=0.0006)
    parser.add_argument("--lr_gamma",       type=float, default=0.98)
    parser.add_argument("--weight_decay",   type=float, default=0.015)
    parser.add_argument("--batch_size",     type=int,   default=8)
    parser.add_argument("--r_max",          type=float, default=6.0)
    parser.add_argument("--device",         default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed",           type=int,   default=12)
    parser.add_argument("--out_prefix",     default="gotennet_gnnopt")
    # GotenNet hyper-parameters
    parser.add_argument("--F",              type=int,   default=256)
    parser.add_argument("--num_layers",     type=int,   default=3)
    parser.add_argument("--num_heads",      type=int,   default=8)
    parser.add_argument("--dropout",        type=float, default=0.3)
    parser.add_argument("--num_rbfs",       type=int,   default=64)
    parser.add_argument("--readout_depth",  type=int,   default=1)
    parser.add_argument("--readout_hidden", type=int,   default=256)
    args = parser.parse_args()

    # Derived from target
    dielectric_col = "real_dielectric" if args.target == "eps1" else "imag_dielectric"
    interp_col     = f"{dielectric_col}_interp"

    # set seeds for reproducibility — match GNNOpt seed 12
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    device = torch.device(args.device)
    print(f"Device: {device}  |  Target: {args.target} ({dielectric_col})")

    # ------------------------------------------------------------------
    # A. Load & interpolate data
    # ------------------------------------------------------------------
    print(f"Loading {args.data_file} ...")
    with open(args.data_file, "rb") as f:
        df = pickle.load(f)
    print(f"  {len(df)} crystals loaded.")

    energy_min, energy_max, nstep = 0.0, 50.0, 251
    energies_grid = np.linspace(energy_min, energy_max, nstep)

    def interpolate_col(row, col):
        fn = interp1d(row["energies"], row[col], kind="linear",
                      fill_value=0, bounds_error=False)
        return fn(energies_grid)

    print("Interpolating spectra ...")
    df[interp_col] = df.apply(lambda r: interpolate_col(r, dielectric_col), axis=1)

    # Scale factor: median of per-sample max (GNNOpt Cell 11)
    tmp = np.array([df.iloc[i][dielectric_col] for i in range(len(df))])
    scale_data = float(np.median(np.max(tmp, axis=1)))
    print(f"  scale_data = {scale_data:.4f}")

    # ------------------------------------------------------------------
    # B. Feature tables & graphs
    # ------------------------------------------------------------------
    print("Building feature tables ...")
    type_encoding, cov_radii_A = build_feature_tables()

    print(f"Building graphs (r_max={args.r_max} Å) ...")
    graphs = []
    for i in tqdm(range(len(df))):
        graphs.append(build_graph(
            df.iloc[i], type_encoding, cov_radii_A,
            scale_data=scale_data, target_col=interp_col, r_max=args.r_max,
        ))

    # ------------------------------------------------------------------
    # C. Train / valid / test split
    # ------------------------------------------------------------------
    idx_dir = Path(args.idx_dir)
    rt      = args.run_time

    if args.generate_split:
        all_idx = np.random.permutation(len(df))
        n_test  = int(0.1 * len(df))
        n_valid = int(0.1 * len(df))
        idx_test  = all_idx[:n_test].tolist()
        idx_valid = all_idx[n_test:n_test + n_valid].tolist()
        idx_train = all_idx[n_test + n_valid:].tolist()
        print(f"Generated split — train: {len(idx_train)}, "
              f"valid: {len(idx_valid)}, test: {len(idx_test)}")
    else:
        def load_idx(name):
            p = idx_dir / f"idx_{name}_{rt}.txt"
            with open(p) as f:
                return [int(l.split("\n")[0]) for l in f.readlines()]
        idx_train = load_idx("train")
        idx_valid = load_idx("valid")
        idx_test  = load_idx("test")
        print(f"Loaded split — train: {len(idx_train)}, "
              f"valid: {len(idx_valid)}, test: {len(idx_test)}")

    graphs_train = [graphs[i] for i in idx_train]
    graphs_valid = [graphs[i] for i in idx_valid]
    graphs_test  = [graphs[i] for i in idx_test]

    # ------------------------------------------------------------------
    # D. Model
    # ------------------------------------------------------------------
    cfg = GotenNetConfig(
        F=args.F,
        num_layers=args.num_layers,
        num_rbfs=args.num_rbfs,
        cutoff=args.r_max,
        Lmax=2,
        dropout=args.dropout,
        num_heads=args.num_heads,
        readout_depth=args.readout_depth,
        readout_n_hidden=args.readout_hidden,
        plain_last=True,
    )
    model = GotenNet(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"GotenNet parameters: {total_params:,}")

    # ------------------------------------------------------------------
    # E. Optimizer & scheduler
    # ------------------------------------------------------------------
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.lr_gamma)
    loss_fn   = torch.nn.MSELoss()

    # ------------------------------------------------------------------
    # F. Training loop
    # ------------------------------------------------------------------
    last_ckpt_path = f"{args.out_prefix}_last.pt"
    history        = []

    print(f"\nTraining for {args.epochs} epochs ...")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss = run_epoch(
            model, graphs_train, args.batch_size, loss_fn, device, args.target,
            optimizer=optimizer, desc=f"Epoch {epoch:3d} train",
        )
        valid_loss = run_epoch(
            model, graphs_valid, args.batch_size, loss_fn, device, args.target,
            optimizer=None, desc=f"Epoch {epoch:3d} valid",
        )
        scheduler.step()

        elapsed = time.time() - t0
        lr_now  = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:3d}/{args.epochs}  "
              f"train={train_loss:.6f}  valid={valid_loss:.6f}  "
              f"lr={lr_now:.2e}  ({elapsed:.1f}s)")

        history.append({"epoch": epoch,
                        "train_loss": train_loss,
                        "valid_loss": valid_loss})

    # ------------------------------------------------------------------
    # G. Save checkpoint and history
    # ------------------------------------------------------------------
    torch.save({
        "state":      model.state_dict(),
        "history":    history,
        "epoch":      args.epochs,
        "cfg":        cfg,
        "args":       vars(args),
        "scale_data": scale_data,
        "idx_train":  idx_train,
        "idx_valid":  idx_valid,
        "idx_test":   idx_test,
    }, last_ckpt_path)
    print(f"\nFinal checkpoint (epoch {args.epochs}) saved to {last_ckpt_path}")

    hist_path = f"{args.out_prefix}_history.txt"
    np.savetxt(hist_path,
               [[d["epoch"], d["train_loss"], d["valid_loss"]] for d in history],
               header="epoch\ttrain_loss\tvalid_loss", fmt="%.8f", delimiter="\t")
    print(f"History saved to {hist_path}")

if __name__ == "__main__":
    main()