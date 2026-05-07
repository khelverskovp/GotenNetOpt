"""
gnnoptDataset.py
----------------
Dataset class for the GNNOpt (PeriodicNetwork) baseline.
"""

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from ase import Atom
from mendeleev import element as mendeleev_element


# ---------------------------------------------------------------------------
# Module-level atom-property tables (built once per process)
# ---------------------------------------------------------------------------
def _build_atom_tables() -> dict:
    """Return dict of [118]-indexed tensors for atomic properties."""
    mass_list, dipole_list, radius_list = [], [], []

    for Z in range(1, 119):
        sym = Atom(Z).symbol
        el  = mendeleev_element(sym)

        mass_list.append(float(Atom(Z).mass))

        dp = el.dipole_polarizability
        dipole_list.append(float(dp) if dp is not None else 67.0)

        cr = el.covalent_radius_pyykko
        radius_list.append(float(cr) if cr is not None else 150.0)

    # type_onehot : [118, 118]  – identity matrix, one row per element
    # x_mass      : [118, 118]  – diagonal, row Z contains mass of element Z
    # x_dipole    : [118, 118]  – diagonal, row Z contains dipole pol. of element Z
    # x_radius    : [118, 118]  – diagonal, row Z contains cov. radius of element Z
    return {
        "type_onehot":   torch.eye(118, dtype=torch.float64),
        "mass_onehot":   torch.diag(torch.tensor(mass_list,   dtype=torch.float64)),
        "dipole_onehot": torch.diag(torch.tensor(dipole_list, dtype=torch.float64)),
        "radius_onehot": torch.diag(torch.tensor(radius_list, dtype=torch.float64)),
    }


_ATOM_TABLES: dict | None = None   # lazy singleton


def _get_atom_tables() -> dict:
    global _ATOM_TABLES
    if _ATOM_TABLES is None:
        print("[GNNOptDataset] Building atom-property tables (runs once per process)…")
        _ATOM_TABLES = _build_atom_tables()
        print("[GNNOptDataset] Atom tables ready.")
    return _ATOM_TABLES


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class GNNOptDataset(Dataset):
    """
    Wraps pre-computed crystal graph data (same pickle format as
    DielectricGraphDataset) and builds the node features expected by
    PeriodicNetwork:
        z_onehot  : float64 [N, 118]  – one-hot atom type
        x_mass    : float64 [N, 118]  – diagonal mass row for each atom
        x_dipole  : float64 [N, 118]  – diagonal dipole row for each atom
        x_radius  : float64 [N, 118]  – diagonal cov-radius row for each atom
        edge_vec  : float64 [E, 3]    – raw (unnormalised) bond vectors (Å)
        edge_index: int64   [E, 2]    – COO edge list (same convention as base dataset)
        label     : float32 [2·L]     – concatenated [epsI_avg | epsR_avg]

    The atom tables are shared across all instances (module-level singleton).
    """

    def __init__(self, raw_data, transform=None):
        """
        Args:
            raw_data  : same pickle list/object used by DielectricGraphDataset
            transform : optional callable applied to the output dict
        """
        self.data      = raw_data
        self.transform = transform
        self._tables   = _get_atom_tables()   

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        sample = self.data[idx]

        # ── unpack raw sample ─────────────────────────────────────────
        if isinstance(sample, dict):
            z             = sample["z"]               # [N]   int64 atomic numbers
            edge_index    = sample["edge_index"].T    # [E, 2]
            edge_vec_norm = sample["edge_vec_norm"]   # [E, 3] unit vectors
            edge_lengths  = sample["edge_lengths"]    # [E]
            y             = sample["y"]               # [2·L]
        else:                                         # PyG Data / namedtuple
            z             = sample.z
            edge_index    = sample.edge_index.T
            edge_vec_norm = sample.edge_vec_norm
            edge_lengths  = sample.edge_lengths
            y             = sample.y

        # ── atom indices into the 118-row look-up tables ──────────────
        atom_idx = z - 1   # Z=1 → row 0, …, Z=118 → row 117

        # ── GNNOpt node features (float64, matching original notebook) ─
        z_onehot = self._tables["type_onehot"][atom_idx]    # [N, 118]
        x_mass   = self._tables["mass_onehot"][atom_idx]    # [N, 118]
        x_dipole = self._tables["dipole_onehot"][atom_idx]  # [N, 118]
        x_radius = self._tables["radius_onehot"][atom_idx]  # [N, 118]

        # ── reconstruct raw bond vectors ──────────────────────────────
        # edge_vec_norm is already float32; cast to float64 for e3nn
        edge_vec = (edge_vec_norm * edge_lengths.unsqueeze(-1)).double()  # [E, 3]

        out = {
            "z_onehot":         z_onehot,           # [N, 118] float64
            "x_mass":           x_mass,              # [N, 118] float64
            "x_dipole":         x_dipole,            # [N, 118] float64
            "x_radius":         x_radius,            # [N, 118] float64
            "edge_index":       edge_index,          # [E, 2]   int64
            "edge_vec":         edge_vec,            # [E, 3]   float64
            "edge_lengths":     edge_lengths.double(),  # [E]   float64
            "label":            y,                   # [2·L]  float32
        }

        if self.transform is not None:
            out = self.transform(out)

        return out