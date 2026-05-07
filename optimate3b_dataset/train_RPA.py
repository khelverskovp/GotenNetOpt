# train_rpa_finetune.py
import os
import sys
import signal
import json
import pickle
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import pandas as pd
from torch.optim.lr_scheduler import ReduceLROnPlateau

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from data.dielectricGraphDataset import DielectricGraphDataset  # updated
from gotenNet import GotenNet                                    # updated
from config_RPA import FINETUNE_CFG, GotenNet_Model_CFG


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

def get_run_dir(exp_num):
    base = ensure_dir("runs")
    run_dir = ensure_dir(os.path.join(base, f"exp_{exp_num}"))
    ensure_dir(os.path.join(run_dir, "checkpoints"))
    ensure_dir(os.path.join(run_dir, "logs"))
    ensure_dir(os.path.join(run_dir, "saved_models"))
    return run_dir

# -----------------------
# Loss functions (only MAE is used in the paper, but others are implemented for experimentation)
# -----------------------
def sc_loss(pred, target, eps=1e-8):
    abs_diff = (pred - target).abs()
    abs_targ = target.abs()
    trapz_diff = ((abs_diff[:, :-1] + abs_diff[:, 1:]) / 2).sum(dim=-1)
    trapz_targ = ((abs_targ[:, :-1] + abs_targ[:, 1:]) / 2).sum(dim=-1)
    sc = 1.0 - trapz_diff / (trapz_targ + eps)
    return (1.0 - sc).mean()

def inverse_huber_loss(pred, target, percentile=0.2):
    r = (pred - target).abs()
    delta = torch.quantile(r, percentile).detach()
    loss = torch.where(r <= delta, r, (r**2 + delta**2) / (2 * delta))
    return loss.mean()

_LOSS_REGISTRY = {
    "mae":           lambda p, t, cfg: F.l1_loss(p, t),
    "mse":           lambda p, t, cfg: F.mse_loss(p, t),
    "sc":            lambda p, t, cfg: sc_loss(p, t),
    "inverse_huber": lambda p, t, cfg: inverse_huber_loss(
        p, t, percentile=cfg.get("loss_percentile", 0.2)
    ),
}

def get_loss_fn(cfg):
    key = cfg.get("loss_fn", "mae").lower()
    if key not in _LOSS_REGISTRY:
        raise ValueError(
            f"Unknown loss_fn '{key}'. Choose from: {list(_LOSS_REGISTRY)}"
        )
    return lambda pred, target: _LOSS_REGISTRY[key](pred, target, cfg)

# -----------------------
# Formula-based splits (reproducing the OptiMate3B splits ensuring all polymorphs of a formula are in the same split)
# -----------------------
def formula_split(raw_data, data_df, train_frac=0.8, val_frac=0.1, seed=0):
    unique_formulas = np.unique(data_df.formula.values)
    np.random.seed(seed)
    np.random.shuffle(unique_formulas)
    n = len(unique_formulas)
    train_form = set(unique_formulas[:int(n * train_frac)])
    val_form   = set(unique_formulas[int(n * train_frac):int(n * (train_frac + val_frac))])
    test_form  = set(unique_formulas[int(n * (train_frac + val_frac)):])

    mat_id_to_formula = dict(zip(data_df["mat_id"].values, data_df["formula"].values))

    train_idx, val_idx, test_idx = [], [], []
    for i, sample in enumerate(raw_data):
        mat_id = sample.mat_id if not isinstance(sample, dict) else sample["mat_id"]
        formula = mat_id_to_formula.get(mat_id)
        if formula is None:
            print(f"Warning: mat_id {mat_id} not found in data_df, skipping.")
            continue
        if formula in train_form:
            train_idx.append(i)
        elif formula in val_form:
            val_idx.append(i)
        elif formula in test_form:
            test_idx.append(i)

    return train_idx, val_idx, test_idx

# -----------------------
# Dataloader helpers 
# -----------------------
def collate_graphs(batch):
    """
    Merges a list of per-graph dicts into a single batched dict.
    Node indices in edge_index are offset so they remain globally unique.
    """
    node_offset = 0
    all_coords, all_node_features, all_cov_radius, all_graph_indices = [], [], [], []
    all_edge_index, all_edge_vectors, all_edge_lengths, all_labels = [], [], [], []

    for i, graph in enumerate(batch):
        num_nodes = graph["node_coordinates"].size(0)
        all_coords.append(graph["node_coordinates"])
        all_node_features.append(graph["node_features"])
        all_cov_radius.append(graph["cov_radius"])
        all_graph_indices.append(torch.full((num_nodes,), i, dtype=torch.long))
        all_edge_index.append(graph["edge_index"] + node_offset)
        all_edge_vectors.append(graph["edge_vectors"])
        all_edge_lengths.append(graph["edge_lengths"])
        all_labels.append(graph["label"].float().unsqueeze(0))  # [1, 4002]
        node_offset += num_nodes

    return {
        "num_nodes":        node_offset,
        "num_graphs":       len(batch),
        "node_coordinates": torch.cat(all_coords,         dim=0),  # [N_total, 3]
        "node_features":    torch.cat(all_node_features,  dim=0),  # [N_total, 25]
        "cov_radius":       torch.cat(all_cov_radius,     dim=0),  # [N_total]
        "edge_index":       torch.cat(all_edge_index,     dim=0),  # [E_total, 2]
        "edge_vectors":     torch.cat(all_edge_vectors,   dim=0),  # [E_total, 3]
        "edge_lengths":     torch.cat(all_edge_lengths,   dim=0),  # [E_total]
        "node_graph_index": torch.cat(all_graph_indices,  dim=0),  # [N_total]
        "labels":           torch.cat(all_labels,         dim=0),  # [B, 4002]
    }

def move_to_device(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}

# -----------------------
# Freeze / unfreeze helpers
# -----------------------
def freeze_encoder(model):
    for name, param in model.named_parameters():
        if "readout" not in name:
            param.requires_grad = False
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    total  = sum(p.numel() for p in model.parameters())
    print(f"  Encoder frozen: {frozen:,} / {total:,} params frozen.")

def unfreeze_all(model):
    for param in model.parameters():
        param.requires_grad = True
    print("  All parameters unfrozen — full fine-tune active.")

# -----------------------
# Train / Eval 
# -----------------------
def train(model, loader, optimizer, device, epoch, cfg, use_wandb, loss_fn):
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = move_to_device(batch, device)
        optimizer.zero_grad()
        out, eps_imag, eps_real = model(batch)
        loss = loss_fn(out, batch["labels"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg["gradient_clipping"])
        optimizer.step()
        total_loss += loss.item()
        if use_wandb and WANDB_AVAILABLE and wandb.run is not None:
            wandb.log({"batch_loss": loss.item(), "epoch": epoch})
    return total_loss / len(loader)

def evaluate(model, loader, device, loss_fn):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            batch = move_to_device(batch, device)
            out, eps_imag, eps_real = model(batch)
            total_loss += loss_fn(out, batch["labels"]).item()
    return total_loss / len(loader)

# -----------------------
# Checkpointing
# -----------------------
def rng_state_state_dict():
    return {
        "torch_cpu":  torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy":      np.random.get_state(),
        "python":     random.getstate(),
    }

def load_rng_state(state):
    if state is None:
        return
    if state.get("torch_cpu") is not None:
        torch.set_rng_state(state["torch_cpu"])
    if state.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("python") is not None:
        random.setstate(state["python"])

def save_checkpoint(run_dir, state, is_best=False, tag="last"):
    ckpt_path = os.path.join(run_dir, "checkpoints", f"{tag}.ckpt")
    torch.save(state, ckpt_path)
    if is_best:
        torch.save(state, os.path.join(run_dir, "checkpoints", "best.ckpt"))
    del state                    
    torch.cuda.empty_cache()    
    return ckpt_path

def try_load_checkpoint(run_dir, tag="last"):
    ckpt_path = os.path.join(run_dir, "checkpoints", f"{tag}.ckpt")
    if os.path.isfile(ckpt_path):
        return torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return None

# -----------------------
# Main
# -----------------------
def main():
    cfg = FINETUNE_CFG
    use_wandb = cfg.get("use_wandb", True) and WANDB_AVAILABLE

    exp_num = cfg["experiment_number"]
    run_dir = get_run_dir(exp_num)

    if use_wandb:
        wandb_id_path = os.path.join(run_dir, "wandb_run_id.txt")
        wandb_id = None
        if os.path.isfile(wandb_id_path):
            with open(wandb_id_path) as f:
                wandb_id = f.read().strip()
        wandb.init(
            project=cfg.get("wandb_project", "dielectric"),
            entity=cfg.get("wandb_entity", None),
            name=cfg.get("run_name", "rpa-finetune"),
            resume="allow",
            id=wandb_id,
            config=cfg,
        )
        if wandb_id is None and wandb.run is not None:
            with open(wandb_id_path, "w") as f:
                f.write(wandb.run.id)

    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    train_seed = int(cfg.get("train_seed", 0))
    split_seed = int(cfg.get("split_seed", cfg.get("seed", train_seed)))

    set_seed(train_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -----------------------
    # Dataset
    # -----------------------
    with open(cfg["dataset_path"], "rb") as f:
        raw_data = pickle.load(f)
    dataset = DielectricGraphDataset(raw_data)
    print(f"RPA dataset loaded: {len(dataset)} samples")

    data_df = pd.read_pickle(cfg["data_df_path"])
    data_df = data_df.reset_index()
    print(f"Loaded data_df: {len(data_df)} materials")

    # -----------------------
    # Splits
    # -----------------------
    splits_path = os.path.join(run_dir, "splits.pkl")
    splits = None

    if os.path.isfile(splits_path):
        with open(splits_path, "rb") as f:
            splits = pickle.load(f)
        if int(splits.get("split_seed", -1)) != split_seed:
            print(f"[INFO] Split seed mismatch — regenerating splits.")
            splits = None

    if splits is None:
        train_indices, val_indices, test_indices = formula_split(
            raw_data, data_df,
            train_frac=cfg["train_frac"],
            val_frac=cfg["val_frac"],
            seed=split_seed,
        )
        with open(splits_path, "wb") as f:
            pickle.dump({
                "train": train_indices, "val": val_indices,
                "test": test_indices, "split_seed": split_seed,
            }, f)
        print(f"Created RPA splits: train={len(train_indices)}, val={len(val_indices)}, test={len(test_indices)}")
    else:
        train_indices = splits["train"]
        val_indices   = splits["val"]
        test_indices  = splits["test"]
        print(f"Loaded existing RPA splits: train={len(train_indices)}, val={len(val_indices)}, test={len(test_indices)}")

    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=cfg["batch_size"],
                              shuffle=True,  collate_fn=collate_graphs, drop_last=True)
    val_loader   = DataLoader(Subset(dataset, val_indices),   batch_size=cfg["batch_size"],
                              shuffle=False, collate_fn=collate_graphs, drop_last=True)
    test_loader  = DataLoader(Subset(dataset, test_indices),  batch_size=cfg["batch_size"],
                              shuffle=False, collate_fn=collate_graphs, drop_last=False)

    # -----------------------
    # Model — load IPA weights
    # -----------------------
    model = GotenNet(GotenNet_Model_CFG).to(device)
    loss_fn = get_loss_fn(cfg)
    print(f"Loss function: {cfg.get('loss_fn', 'mae')}")

    rpa_ckpt = try_load_checkpoint(run_dir, tag="last")

    if rpa_ckpt is not None:
        model.load_state_dict(rpa_ckpt["model_state"])
        start_epoch       = rpa_ckpt["epoch"] + 1
        best_val_loss     = rpa_ckpt["best_val_loss"]
        patience_counter  = rpa_ckpt["patience_counter"]
        smoothed_val_loss = rpa_ckpt["smoothed_val_loss"]
        train_losses      = rpa_ckpt.get("train_losses", [])
        val_losses        = rpa_ckpt.get("val_losses", [])
        load_rng_state(rpa_ckpt.get("rng_state"))
        print(f"Resumed RPA fine-tune from epoch {rpa_ckpt['epoch']} "
              f"(best_val={best_val_loss:.6f}, patience={patience_counter})")
    else:
        source_path = cfg["source_checkpoint"]
        if not os.path.isfile(source_path):
            raise FileNotFoundError(
                f"IPA source checkpoint not found: {source_path}\n"
                "Set FINETUNE_CFG['source_checkpoint'] to the path of your best IPA .ckpt file."
            )
        ipa_ckpt  = torch.load(source_path, map_location="cpu", weights_only=False)
        ipa_state = ipa_ckpt.get("model_state", ipa_ckpt)
        missing, unexpected = model.load_state_dict(ipa_state, strict=True)
        if missing:
            print(f"  [WARN] Missing keys when loading IPA weights: {missing}")
        if unexpected:
            print(f"  [WARN] Unexpected keys when loading IPA weights: {unexpected}")
        print(f"IPA weights loaded from: {source_path}")

        start_epoch       = 1
        best_val_loss     = float("inf")
        patience_counter  = 0
        smoothed_val_loss = None
        train_losses, val_losses = [], []

    # -----------------------
    # Optimiser + scheduler
    # -----------------------
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.001)
    )
    if rpa_ckpt is not None and "optimizer_state" in rpa_ckpt:
        optimizer.load_state_dict(rpa_ckpt["optimizer_state"])

    plateau_scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=15,
        threshold=1e-6, threshold_mode="rel",
        cooldown=2, min_lr=cfg["min_lr"],
    )
    if rpa_ckpt is not None and "scheduler_state" in rpa_ckpt:
        plateau_scheduler.load_state_dict(rpa_ckpt["scheduler_state"])

    freeze_encoder_epochs = int(cfg.get("freeze_encoder_epochs", 0))
    if rpa_ckpt is None and freeze_encoder_epochs > 0:
        freeze_encoder(model)

    # -----------------------
    # Paths & signal handler
    # -----------------------
    loss_log_path     = os.path.join(run_dir, "logs", "train_val_losses.pkl")
    test_results_path = os.path.join(run_dir, "logs", "test_results.pkl")
    best_model_path   = os.path.join(run_dir, "saved_models", "best_model_state_dict.pt")

    def _build_state(epoch):
        return {
            "epoch":             epoch,
            "model_state":       model.state_dict(),
            "optimizer_state":   optimizer.state_dict(),
            "scheduler_state":   plateau_scheduler.state_dict(),
            "best_val_loss":     best_val_loss,
            "patience_counter":  patience_counter,
            "smoothed_val_loss": smoothed_val_loss,
            "train_losses":      train_losses,
            "val_losses":        val_losses,
            "rng_state":         rng_state_state_dict(),
            "config":            cfg,
            "splits":            {"train": train_indices, "val": val_indices, "test": test_indices},
            "ipa_source":        cfg["source_checkpoint"],
        }

    def _snapshot_and_exit(signum, frame):
        state = _build_state(max(start_epoch - 1, 1))
        path = save_checkpoint(run_dir, state, is_best=False, tag="emergency")
        print(f"\nSignal {signum} — emergency checkpoint saved to {path}. Exiting.")
        sys.exit(0)

    signal.signal(signal.SIGTERM, _snapshot_and_exit)
    signal.signal(signal.SIGINT,  _snapshot_and_exit)

    # -----------------------
    # Training loop
    # -----------------------
    max_epochs   = cfg["max_epochs"]
    alpha        = cfg.get("alpha", 0.9)
    patience     = cfg["patience"]
    spike_factor = cfg.get("spike_factor", 2.0)

    print("=" * 60)
    print(f" Fine-tuning on RPA | device={device} | "
          f"train={len(train_indices)} val={len(val_indices)} test={len(test_indices)}")
    print(f" freeze_encoder_epochs={freeze_encoder_epochs} | lr={cfg['lr']:.1e}")
    print(f" loss_fn={cfg.get('loss_fn', 'mae')}")
    print("=" * 60)

    for epoch in range(start_epoch, max_epochs + 1):

        if freeze_encoder_epochs > 0 and epoch == freeze_encoder_epochs + 1:
            unfreeze_all(model)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.001)
            )
            plateau_scheduler = ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=5,
                threshold=1e-6, threshold_mode="rel",
                cooldown=2, min_lr=cfg["min_lr"],
            )
            print(f"  Epoch {epoch}: encoder unfrozen, optimiser reset.")

        train_loss = train(model, train_loader, optimizer, device, epoch, cfg, use_wandb, loss_fn)
        val_loss   = evaluate(model, val_loader, device, loss_fn)

        if smoothed_val_loss is None:
            smoothed_val_loss = val_loss
        else:
            if val_loss > spike_factor * smoothed_val_loss:
                print(f"  ⚠️  Val spike ignored: {val_loss:.6f} (>{spike_factor}× smoothed {smoothed_val_loss:.6f})")
                effective = smoothed_val_loss
            else:
                effective = val_loss
            smoothed_val_loss = alpha * smoothed_val_loss + (1 - alpha) * effective

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        frozen_note = " [encoder frozen]" if (epoch <= freeze_encoder_epochs) else ""
        print(
            f"Epoch {epoch:03d}{frozen_note} | train={train_loss:.6f} | "
            f"val={val_loss:.6f} | smoothed={smoothed_val_loss:.6f} | "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        if use_wandb and WANDB_AVAILABLE and wandb.run is not None:
            wandb.log({
                "epoch": epoch, "train_loss": train_loss,
                "val_loss": val_loss, "smoothed_val_loss": smoothed_val_loss,
                "lr": optimizer.param_groups[0]["lr"],
                "encoder_frozen": int(epoch <= freeze_encoder_epochs),
            })

        plateau_scheduler.step(smoothed_val_loss)
        state   = _build_state(epoch)
        is_best = smoothed_val_loss < best_val_loss

        if is_best:
            best_val_loss    = smoothed_val_loss
            patience_counter = 0
            save_checkpoint(run_dir, state, is_best=True, tag="last")
            torch.save(model.state_dict(), best_model_path)
            print(f"  ✓ New best RPA model (val={best_val_loss:.6f})")
        else:
            patience_counter += 1
            save_checkpoint(run_dir, state, is_best=False, tag="last")
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch} (patience={patience}).")
                break

    with open(loss_log_path, "wb") as f:
        pickle.dump({"train": train_losses, "val": val_losses}, f)

    # -----------------------
    # Test evaluation
    # -----------------------
    best_ckpt = try_load_checkpoint(run_dir, tag="best") or try_load_checkpoint(run_dir, tag="last")
    if best_ckpt is not None:
        model.load_state_dict(best_ckpt["model_state"])
        print("Loaded best checkpoint for test evaluation.")

    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = move_to_device(batch, device)
            out, eps_imag, eps_real = model(batch)
            all_preds.append(out.cpu())
            all_targets.append(batch["labels"].cpu())

    preds   = torch.cat(all_preds,   dim=0).numpy()
    targets = torch.cat(all_targets, dim=0).numpy()
    test_mse = float(np.mean((preds - targets) ** 2))
    test_mae = float(np.mean(np.abs(preds - targets)))
    print(f"\nTest MSE: {test_mse:.6f} | Test MAE: {test_mae:.6f}")

    with open(test_results_path, "wb") as f:
        pickle.dump({"predictions": preds, "targets": targets,
                     "test_mse": test_mse, "test_mae": test_mae}, f)

    if use_wandb and WANDB_AVAILABLE and wandb.run is not None:
        wandb.log({"test_mse": test_mse, "test_mae": test_mae})
        wandb.finish()

    print(f"\nDone. Results saved to {run_dir}")


if __name__ == "__main__":
    main()