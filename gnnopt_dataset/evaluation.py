"""
eval_gotennet_gnnopt.py
=======================
Loads a saved GotenNet checkpoint and runs full evaluation:
metrics (R², MSE, relative-error density) and plots (parity,
error CDF, training-loss curve).

Also loads the GNNOpt baseline model and evaluates it on the same
split for a direct comparison. 

Usage
-----
    python eval_gotennet_gnnopt.py \
        --checkpoint      models/gotenNet_re_last.pt \ 
        --data_file       ./data/absorption_mp_data.pkl \
        --baseline_model  ./models/model_eps1_240406.torch \ # eps1 for real, eps2 for imaginary
        --target          eps1 

--target eps1  -> real dielectric      
--target eps2  -> imaginary dielectric

The GotenNet checkpoint must have been saved by train.py,
which embeds scale_data, split indices, target, and model config inside it.
If --target is not supplied it is read from the checkpoint.

Outputs
-------
    gotennet_gnnopt_parity_last.pdf    — parity plot (weighted mean)
    gotennet_gnnopt_error_cdf_last.pdf — relative-error CDF
    gotennet_gnnopt_loss.pdf           — training-loss curve
"""

import argparse
import math
import pickle

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch_geometric as tg
from ase import Atom
from ase.neighborlist import neighbor_list
from mendeleev import element
from scipy.interpolate import interp1d
from tqdm import tqdm

# GotenNet — adjust import paths to match your project layout
from gotenNet import GotenNet, GotenNetConfig

# GNNOpt utilities from https://github.com/nguyen-group/GNNOpt
from utils.utils_data import weighted_mean, r2_score
from utils.utils_model import Network, PeriodicNetwork

# ============================================================
# 1.  Periodic-table feature tables
# ============================================================

def build_feature_tables_gotennet():
    """Period/group one-hot + covalent radii for GotenNet (float32)."""
    type_encoding = {}
    cov_radii_pm  = []
    for Z in range(1, 119):
        specie = Atom(Z)
        type_encoding[specie.symbol] = Z - 1
        r_pm = element(specie.symbol).covalent_radius_pyykko
        cov_radii_pm.append(float(r_pm) if r_pm is not None else 150.0)
    cov_radii_A = torch.tensor(cov_radii_pm, dtype=torch.float32) / 100.0
    return type_encoding, cov_radii_A


_PERIOD = (
    [1]*2 + [2]*8 + [3]*8 + [4]*18 + [5]*18 +
    [6]*32 + [7]*32
)
_GROUP = (
    [1,18] +
    [1,2,13,14,15,16,17,18]*2 +
    [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18]*2 +
    [1,2] + [3]*15 + [4,5,6,7,8,9,10,11,12,13,14,15,16,17,18] +
    [1,2] + [3]*15 + [4,5,6,7,8,9,10,11,12,13,14,15,16,17,18]
)

def _build_gp_table():
    n = min(len(_PERIOD), len(_GROUP), 118)
    table = torch.zeros(n, 25)
    for i in range(n):
        p, g = _PERIOD[i] - 1, _GROUP[i] - 1
        if 0 <= p < 7:  table[i, p]     = 1.0
        if 0 <= g < 18: table[i, 7 + g] = 1.0
    return table

_GP_TABLE = _build_gp_table()


def build_feature_tables_baseline():
    """Replicates GNNOpt Cell 10 exactly. Returns type_encoding and
    the four feature matrices (float64)."""
    default_dtype = torch.float64
    type_encoding = {}
    specie_mass, specie_dipole, specie_radius = [], [], []
    for Z in range(1, 119):
        specie = Atom(Z)
        type_encoding[specie.symbol] = Z - 1
        specie_mass.append(specie.mass)
        d = element(specie.symbol).dipole_polarizability
        specie_dipole.append(float(d) if d is not None else 67.0)
        r = element(specie.symbol).covalent_radius_pyykko
        specie_radius.append(float(r) if r is not None else 150.0)

    type_onehot   = torch.eye(118, dtype=default_dtype)
    mass_onehot   = torch.diag(torch.tensor(specie_mass,   dtype=default_dtype))
    dipole_onehot = torch.diag(torch.tensor(specie_dipole, dtype=default_dtype))
    radius_onehot = torch.diag(torch.tensor(specie_radius, dtype=default_dtype))

    return type_encoding, type_onehot, mass_onehot, dipole_onehot, radius_onehot


# ============================================================
# 2.  Graph construction
# ============================================================

def build_graph_gotennet(entry, type_encoding, cov_radii_A,
                         scale_data, interp_col, r_max=6.0):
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
    node_feat = _GP_TABLE[Z_idx]
    cov_rad   = cov_radii_A[Z_idx]

    target = torch.from_numpy(
        np.array(getattr(entry, interp_col), dtype=np.float32) / scale_data
    )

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


def build_data_baseline(entry, type_encoding,
                        type_onehot, mass_onehot, dipole_onehot, radius_onehot,
                        scale_data, interp_col, r_max=6.0):
    """Replicates GNNOpt Cell 11 build_data() exactly, for either target."""
    default_dtype = torch.float64
    symbols   = list(entry.structure.symbols)
    positions = torch.from_numpy(entry.structure.positions.copy())
    lattice   = torch.from_numpy(entry.structure.cell.array.copy()).unsqueeze(0)

    edge_src, edge_dst, edge_shift = neighbor_list(
        "ijS", a=entry.structure, cutoff=r_max, self_interaction=True
    )
    edge_batch = positions.new_zeros(positions.shape[0], dtype=torch.long)[
        torch.from_numpy(edge_src)
    ]
    edge_vec = (
        positions[torch.from_numpy(edge_dst)]
        - positions[torch.from_numpy(edge_src)]
        + torch.einsum('ni,nij->nj',
                       torch.tensor(edge_shift, dtype=default_dtype),
                       lattice[edge_batch])
    )
    edge_len = np.around(edge_vec.norm(dim=1).numpy(), decimals=2)

    idx = [type_encoding[s] for s in symbols]
    return tg.data.Data(
        pos        = positions,
        lattice    = lattice,
        symbol     = symbols,
        x_mass     = mass_onehot[idx],
        x_dipole   = dipole_onehot[idx],
        x_radius   = radius_onehot[idx],
        z          = type_onehot[idx],
        edge_index = torch.stack([torch.LongTensor(edge_src),
                                   torch.LongTensor(edge_dst)], dim=0),
        edge_shift = torch.tensor(edge_shift, dtype=default_dtype),
        edge_vec   = edge_vec,
        edge_len   = edge_len,
        y          = torch.from_numpy(
                         getattr(entry, interp_col) / scale_data
                     ).unsqueeze(0),  # float64, shape [1, 251]
    )


# ============================================================
# 3.  Batching (GotenNet)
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
# 4.  Inference
# ============================================================

def predict_all_gotennet(model, graphs, scale_data, batch_size, device, target, desc=""):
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


def predict_all_baseline(model, pyg_data_list, scale_data, batch_size, device, desc=""):
    """Run inference with the GNNOpt PeriodicNetwork via PyG DataLoader."""
    model.eval()
    loader = tg.loader.DataLoader(pyg_data_list, batch_size=batch_size, shuffle=False)
    preds, trues = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, leave=False):
            batch = batch.to(device)
            # model weights are float32; cast all floating-point attributes to match
            batch.z        = batch.z.float()
            batch.x_mass   = batch.x_mass.float()
            batch.x_dipole = batch.x_dipole.float()
            batch.x_radius = batch.x_radius.float()
            batch.pos      = batch.pos.float()
            batch.edge_vec = batch.edge_vec.float()
            output = model(batch)
            preds.append(output.cpu().numpy() * scale_data)
            trues.append(batch.y.float().cpu().numpy() * scale_data)
    return np.concatenate(preds), np.concatenate(trues)


# ============================================================
# 5.  Metrics
# ============================================================

def compute_metrics(pred_tr, true_tr, pred_va, true_va,
                    pred_te, true_te, energies_grid):
    ex_tr = np.tile(energies_grid, (len(pred_tr), 1))
    ex_va = np.tile(energies_grid, (len(pred_va), 1))
    ex_te = np.tile(energies_grid, (len(pred_te), 1))

    wgt_tr = weighted_mean(ex_tr, true_tr);  wpr_tr = weighted_mean(ex_tr, pred_tr)
    wgt_va = weighted_mean(ex_va, true_va);  wpr_va = weighted_mean(ex_va, pred_va)
    wgt_te = weighted_mean(ex_te, true_te);  wpr_te = weighted_mean(ex_te, pred_te)

    r2_tr = r2_score(wgt_tr, wpr_tr)
    r2_va = r2_score(wgt_va, wpr_va)
    r2_te = r2_score(wgt_te, wpr_te)

    # Match GNNOpt
    error_te   = np.abs(wgt_te - wpr_te) / wgt_te
    density_10 = float(np.sum(error_te < 0.10) / len(error_te))

    mse_tr = float(np.mean((true_tr - pred_tr) ** 2))
    mse_va = float(np.mean((true_va - pred_va) ** 2))
    mse_te = float(np.mean((true_te - pred_te) ** 2))

    return dict(
        wgt_tr=wgt_tr, wpr_tr=wpr_tr,
        wgt_va=wgt_va, wpr_va=wpr_va,
        wgt_te=wgt_te, wpr_te=wpr_te,
        r2_tr=r2_tr, r2_va=r2_va, r2_te=r2_te,
        error_te=error_te, density_10=density_10,
        mse_tr=mse_tr, mse_va=mse_va, mse_te=mse_te,
    )


def print_metrics(label, m, epoch=None):
    header = f"  RESULTS — {label}" + (f"  (epoch {epoch})" if epoch else "")
    print("\n" + "=" * 60)
    print(header)
    print("=" * 60)
    print(f"  R²  — Train: {m['r2_tr']:.4f}  Valid: {m['r2_va']:.4f}  Test: {m['r2_te']:.4f}")
    print(f"  MSE — Train: {m['mse_tr']:.6f}  Valid: {m['mse_va']:.6f}  Test: {m['mse_te']:.6f}")
    print(f"  Relative-error density (Test) < 10%: {m['density_10']:.4f}")
    print("=" * 60)
    print(f"  True weighted mean — std: {m['wgt_te'].std():.4f}, "
          f"range: {m['wgt_te'].min():.4f}-{m['wgt_te'].max():.4f}")
    print(f"  Pred weighted mean — std: {m['wpr_te'].std():.4f}, "
          f"range: {m['wpr_te'].min():.4f}-{m['wpr_te'].max():.4f}")


# ============================================================
# 6.  Plots
# ============================================================

def plot_loss(history, out_path):
    steps      = [d["epoch"] for d in history]
    loss_train = [d["train_loss"] for d in history]
    loss_valid = [d["valid_loss"] for d in history]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(steps, loss_train, "o-", label="Train", color="C0", ms=3)
    ax.plot(steps, loss_valid, "o-", label="Valid", color="C3", ms=3)
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
    ax.legend(frameon=False)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Loss curve saved to {out_path}")


def plot_parity(m, out_path, target, title=""):
    label = r"$\overline{\epsilon_1}$" if target == "eps1" else r"$\overline{\epsilon_2}$"
    all_vals = [m["wgt_tr"], m["wpr_tr"], m["wgt_va"],
                m["wpr_va"], m["wgt_te"], m["wpr_te"]]
    lo = min(v.min() for v in all_vals) - 0.02
    hi = max(v.max() for v in all_vals) + 0.02
    fig, ax = plt.subplots(figsize=(4, 4))
    if title:
        ax.set_title(title, fontsize=10)
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.scatter(m["wgt_tr"], m["wpr_tr"], s=12, alpha=0.6, color="C0",
               label=f"Train R²={m['r2_tr']:.3f}")
    ax.scatter(m["wgt_va"], m["wpr_va"], s=12, alpha=0.6, color="C1", marker="s",
               label=f"Valid R²={m['r2_va']:.3f}")
    ax.scatter(m["wgt_te"], m["wpr_te"], s=12, alpha=0.6, color="C2", marker="v",
               label=f"Test  R²={m['r2_te']:.3f}")
    ax.set_xlabel(f"True {label}")
    ax.set_ylabel(f"Predicted {label}")
    ax.set_aspect("equal"); ax.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Parity plot saved to {out_path}")


def plot_error_cdf(m, out_path, title=""):
    fig, ax = plt.subplots(figsize=(4, 3))
    if title:
        ax.set_title(title, fontsize=10)
    sns.kdeplot(m["error_te"], fill=True, color="C2", cumulative=True,
                common_norm=True, ax=ax)
    ax.axvline(0.10, color="gray", ls="--")
    ax.axhline(m["density_10"], color="C3", ls="--",
               label=f"{m['density_10']:.1%} < 10% err")
    ax.set_xlim(0, 0.4); ax.set_ylim(0, 1)
    ax.set_xlabel("Relative Error", fontsize=14)
    ax.set_ylabel("Density", fontsize=14)
    ax.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Error CDF saved to {out_path}")


# ============================================================
# 7.  Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",     required=True,
                        help="Path to .pt checkpoint saved by train_gotennet_gnnopt.py")
    parser.add_argument("--data_file",      default="data/absorption_mp_data.pkl")
    parser.add_argument("--baseline_model", default=None,
                        help="Path to GNNOpt pre-trained .torch file. "
                             "Defaults to models/model_eps1_240406.torch or "
                             "models/model_eps2_240406.torch based on --target.")
    parser.add_argument("--target",         default=None, choices=["eps1", "eps2"],
                        help="eps1 = real dielectric, eps2 = imaginary. "
                             "If omitted, read from checkpoint.")
    parser.add_argument("--batch_size",     type=int, default=8)
    parser.add_argument("--device",         default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out_prefix",     default="gotennet_gnnopt")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Device: {device}")

    # ------------------------------------------------------------------
    # A. Load GotenNet checkpoint
    # ------------------------------------------------------------------
    print(f"\nLoading GotenNet checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    cfg        = ckpt["cfg"]
    saved_args = ckpt["args"]
    scale_data = ckpt["scale_data"]
    idx_train  = ckpt["idx_train"]
    idx_valid  = ckpt["idx_valid"]
    idx_test   = ckpt["idx_test"]
    history    = ckpt["history"]
    epoch      = ckpt["epoch"]
    r_max      = saved_args["r_max"]

    target = args.target or saved_args.get("target", "eps1")
    dielectric_col = "real_dielectric" if target == "eps1" else "imag_dielectric"
    interp_col     = f"{dielectric_col}_interp"

    # Resolve baseline model path
    baseline_path = args.baseline_model or f"models/model_{target}_240406.torch"

    print(f"  Target: {target} ({dielectric_col})")
    print(f"  Epoch {epoch}, r_max={r_max} Å, scale_data={scale_data:.4f}")
    print(f"  Split — train: {len(idx_train)}, valid: {len(idx_valid)}, test: {len(idx_test)}")

    gotennet = GotenNet(cfg).to(device)
    gotennet.load_state_dict(ckpt["state"])
    print(f"  GotenNet parameters: {sum(p.numel() for p in gotennet.parameters()):,}")

    # ------------------------------------------------------------------
    # B. Load data & interpolate
    # ------------------------------------------------------------------
    print(f"\nLoading {args.data_file} ...")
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

    # ------------------------------------------------------------------
    # C. Build GotenNet graphs
    # ------------------------------------------------------------------
    print("\nBuilding GotenNet feature tables ...")
    te_gotennet, cov_radii_A = build_feature_tables_gotennet()

    print(f"Building GotenNet graphs (r_max={r_max} Å) ...")
    graphs = []
    for i in tqdm(range(len(df))):
        graphs.append(build_graph_gotennet(
            df.iloc[i], te_gotennet, cov_radii_A,
            scale_data=scale_data, interp_col=interp_col, r_max=r_max,
        ))

    graphs_train = [graphs[i] for i in idx_train]
    graphs_valid = [graphs[i] for i in idx_valid]
    graphs_test  = [graphs[i] for i in idx_test]

    # ------------------------------------------------------------------
    # D. GotenNet predictions & metrics
    # ------------------------------------------------------------------
    print("\nRunning GotenNet predictions ...")
    pred_tr, true_tr = predict_all_gotennet(gotennet, graphs_train, scale_data,
                                            args.batch_size, device, target, "GotenNet train")
    pred_va, true_va = predict_all_gotennet(gotennet, graphs_valid, scale_data,
                                            args.batch_size, device, target, "GotenNet valid")
    pred_te, true_te = predict_all_gotennet(gotennet, graphs_test,  scale_data,
                                            args.batch_size, device, target, "GotenNet test")

    metrics_gotennet = compute_metrics(
        pred_tr, true_tr, pred_va, true_va, pred_te, true_te, energies_grid
    )
    print_metrics("GotenNet", metrics_gotennet, epoch=epoch)

    # ------------------------------------------------------------------
    # E. Build GNNOpt baseline graphs (PyG Data objects, float64)
    # ------------------------------------------------------------------
    print("\nBuilding GNNOpt baseline feature tables ...")
    te_baseline, type_onehot, mass_onehot, dipole_onehot, radius_onehot = \
        build_feature_tables_baseline()

    print(f"Building GNNOpt baseline graphs (r_max={r_max} Å) ...")
    pyg_data = []
    for i in tqdm(range(len(df))):
        pyg_data.append(build_data_baseline(
            df.iloc[i], te_baseline,
            type_onehot, mass_onehot, dipole_onehot, radius_onehot,
            scale_data=scale_data, interp_col=interp_col, r_max=r_max,
        ))

    pyg_train = [pyg_data[i] for i in idx_train]
    pyg_valid = [pyg_data[i] for i in idx_valid]
    pyg_test  = [pyg_data[i] for i in idx_test]

    # ------------------------------------------------------------------
    # F. Load GNNOpt baseline model
    # ------------------------------------------------------------------
    print(f"\nLoading GNNOpt baseline model: {baseline_path}")

    def avg_neighbors(data_list):
        counts = []
        for d in data_list:
            N = d.pos.shape[0]
            for i in range(N):
                counts.append(int((d.edge_index[0] == i).sum()))
        return float(np.mean(counts))

    print("  Computing average neighbor count for baseline model construction ...")
    num_neighbors = avg_neighbors(pyg_train)
    print(f"  avg neighbors (train): {num_neighbors:.2f}")

    out_dim = nstep  # 251
    em_dim  = 64

    baseline_model = PeriodicNetwork(
        in_dim           = 118,
        em_dim           = em_dim,
        irreps_in        = f"{em_dim}x0e",
        irreps_out       = f"{out_dim}x0e",
        irreps_node_attr = f"{em_dim}x0e",
        layers           = 2,
        mul              = 32,
        lmax             = 2,
        max_radius       = r_max,
        num_neighbors    = num_neighbors,
        reduce_output    = True,
    )
    baseline_ckpt = torch.load(baseline_path, map_location=device, weights_only=False)
    baseline_model.load_state_dict(baseline_ckpt["state"])
    baseline_model.pool = True
    # eps2 model applies relu on output; eps1 does not 
    baseline_model.use_output_relu = (target == "eps2")
    baseline_model.to(device)
    print(f"  GNNOpt baseline parameters: {sum(p.numel() for p in baseline_model.parameters()):,}")

    # ------------------------------------------------------------------
    # G. Baseline predictions & metrics
    # ------------------------------------------------------------------
    print("\nRunning GNNOpt baseline predictions ...")
    bpred_tr, btrue_tr = predict_all_baseline(baseline_model, pyg_train, scale_data,
                                              args.batch_size, device, "Baseline train")
    bpred_va, btrue_va = predict_all_baseline(baseline_model, pyg_valid, scale_data,
                                              args.batch_size, device, "Baseline valid")
    bpred_te, btrue_te = predict_all_baseline(baseline_model, pyg_test,  scale_data,
                                              args.batch_size, device, "Baseline test")

    metrics_baseline = compute_metrics(
        bpred_tr, btrue_tr, bpred_va, btrue_va, bpred_te, btrue_te, energies_grid
    )
    print_metrics("GNNOpt baseline", metrics_baseline)

    # ------------------------------------------------------------------
    # H. Side-by-side comparison summary
    # ------------------------------------------------------------------
    mg, mb = metrics_gotennet, metrics_baseline
    print("\n" + "=" * 60)
    print("  COMPARISON SUMMARY")
    print("=" * 60)
    print(f"  {'Metric':<35} {'GotenNet':>10} {'GNNOpt':>10}")
    print(f"  {'-'*55}")
    print(f"  {'R² (Test)':<35} {mg['r2_te']:>10.4f} {mb['r2_te']:>10.4f}")
    print(f"  {'R² (Valid)':<35} {mg['r2_va']:>10.4f} {mb['r2_va']:>10.4f}")
    print(f"  {'R² (Train)':<35} {mg['r2_tr']:>10.4f} {mb['r2_tr']:>10.4f}")
    print(f"  {'MSE (Test)':<35} {mg['mse_te']:>10.6f} {mb['mse_te']:>10.6f}")
    print(f"  {'MSE (Valid)':<35} {mg['mse_va']:>10.6f} {mb['mse_va']:>10.6f}")
    print(f"  {'MSE (Train)':<35} {mg['mse_tr']:>10.6f} {mb['mse_tr']:>10.6f}")
    print(f"  {'Rel. err. density <10% (Test)':<35} {mg['density_10']:>10.4f} {mb['density_10']:>10.4f}")
    print("=" * 60)

    # ------------------------------------------------------------------
    # I. Plots 
    # ------------------------------------------------------------------
    print("\nGenerating plots ...")
    title = f"GotenNet — Epoch {epoch} ({target})"

    plot_loss(history, f"{args.out_prefix}_loss.pdf")
    plot_parity(metrics_gotennet, f"{args.out_prefix}_parity_last.pdf", target, title=title)
    plot_error_cdf(metrics_gotennet, f"{args.out_prefix}_error_cdf_last.pdf", title=title)

    print("\nDone.")


if __name__ == "__main__":
    main()