"""
data/xfoil_dataset.py
---------------------
Low-fidelity dataset built from XFoil panel-method outputs.

Expected directory layout
--------------------------
xfoil_dataset/
    geometry/           <- *.dat  (Selig format, one file per airfoil)
    polars/             <- *_cp.txt  (XFoil CPWR output, two-column x/c  Cp)
    conditions.json     <- list[{name, AoA, Ma, Re}]

XFoil Cp file (output of the "CPWR" command)
--------------------------------------------
# x/c    Cp
0.000000  0.812345
0.005000 -1.234560
...

The class follows the same interface as NeuralOperator's dataset classes:
``__len__`` / ``__getitem__`` return (features, target, x_coords).

Normalisation statistics (cp_mean, cp_std) are exposed as attributes so that
the ADflow high-fidelity dataset can reuse them to stay in the same space.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .geometry import load_dat, resample, build_input_features

log = logging.getLogger(__name__)


class XFoilDataset(Dataset):
    """
    PyTorch Dataset wrapping XFoil Cp outputs.

    Parameters
    ----------
    root      : path to the dataset root directory
    n_points  : number of surface points per sample (uniform arc-length)
    normalise : whether to z-score normalise Cp with dataset statistics
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self,
                 root:      str,
                 n_points:  int  = 200,
                 normalise: bool = True):
        self.root      = Path(root)
        self.n_points  = n_points
        self.normalise = normalise

        conditions = self._load_conditions()
        self.samples: list = []
        self._load_all(conditions)

        if len(self.samples) == 0:
            raise RuntimeError(
                f"XFoilDataset: no samples loaded from {root}.\n"
                "Check that geometry/ and polars/ directories exist and are populated."
            )

        if normalise:
            all_cp = np.concatenate([s["cp"] for s in self.samples])
            self.cp_mean = float(all_cp.mean())
            self.cp_std  = float(all_cp.std()) + 1e-8
        else:
            self.cp_mean = 0.0
            self.cp_std  = 1.0

        log.info(
            "[XFoil LF] Loaded %d samples | Cp mean=%.4f  std=%.4f",
            len(self.samples), self.cp_mean, self.cp_std,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_conditions(self) -> list:
        """Read conditions.json and return the list of dicts."""
        cond_path = self.root / "conditions.json"
        if not cond_path.exists():
            raise FileNotFoundError(
                f"conditions.json not found in {self.root}.\n"
                "Each entry must have keys: name, AoA, Ma, Re"
            )
        with open(cond_path) as fh:
            return json.load(fh)

    def _load_one(self, entry: dict) -> Optional[dict]:
        """
        Parse a single sample.  Returns None (and logs a warning) if any
        required file is missing or malformed.
        """
        name = entry["name"]
        aoa  = float(entry["AoA"])
        ma   = float(entry["Ma"])
        re   = float(entry.get("Re", 1e6))

        geom_path = self.root / "geometry" / f"{name}.dat"
        cp_path   = self.root / "polars"   / f"{name}_cp.txt"

        if not geom_path.exists():
            log.warning("XFoil: geometry file missing – %s", geom_path)
            return None
        if not cp_path.exists():
            log.warning("XFoil: Cp file missing – %s", cp_path)
            return None

        try:
            # ── Geometry ──────────────────────────────────────────────
            coords_raw = load_dat(str(geom_path))
            coords     = resample(coords_raw, self.n_points)          # (n, 2)
            feat       = build_input_features(coords, aoa, ma, re)    # (6, n)

            # ── Cp distribution ───────────────────────────────────────
            # XFoil CPWR format: two columns, possibly with a header line
            raw = np.loadtxt(str(cp_path), comments="#", usecols=(0, 1))
            # raw[:, 0] = x/c,  raw[:, 1] = Cp
            # Resample from XFoil's (possibly irregular) grid to n_points
            t_raw = np.linspace(0.0, 1.0, len(raw))
            t_new = np.linspace(0.0, 1.0, self.n_points)
            cp = np.interp(t_new, t_raw, raw[:, 1]).astype(np.float32)  # (n,)

        except Exception as exc:
            log.warning("XFoil: skipped %s (%s)", name, exc)
            return None

        return {
            "feat": feat,           # (6, n)  float32
            "cp":   cp,             # (n,)    float32  unnormalised
            "x":    coords[:, 0],   # (n,)    float32  x/c
            "name": name,
            "AoA":  aoa,
            "Ma":   ma,
            "Re":   re,
        }

    def _load_all(self, conditions: list) -> None:
        for entry in conditions:
            sample = self._load_one(entry)
            if sample is not None:
                self.samples.append(sample)

    # ------------------------------------------------------------------
    # Public statistics interface
    # ------------------------------------------------------------------

    @property
    def stats(self) -> Dict[str, float]:
        """Return normalisation statistics for reuse in the HF dataset."""
        return {"cp_mean": self.cp_mean, "cp_std": self.cp_std}

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        feat  : (6, n_points)  input channels
        cp_n  : (1, n_points)  normalised Cp (target)
        x     : (n_points,)    x/c coordinate (needed for physics loss)
        """
        s    = self.samples[idx]
        feat = torch.tensor(s["feat"], dtype=torch.float32)
        cp   = torch.tensor(s["cp"],   dtype=torch.float32)
        cp_n = ((cp - self.cp_mean) / self.cp_std).unsqueeze(0)   # (1, n)
        x    = torch.tensor(s["x"],    dtype=torch.float32)
        return feat, cp_n, x
