"""
data/adflow_dataset.py
----------------------
High-fidelity dataset built from ADflow RANS-SA outputs.

Expected directory layout
--------------------------
adflow_dataset/
    geometry/           <- *.dat  (same Selig format as XFoil dataset)
    solutions/          <- *_cp.npy  shape (N_pts, 2)  cols: [x/c, Cp]
    conditions.json     <- list[{name, AoA, Ma, Re}]

How to create the *.npy solution files from ADflow
---------------------------------------------------
ADflow writes surface data to CGNS files.  Use the helper script
``scripts/extract_adflow_cp.py`` (provided separately) which reads the CGNS
output with ``baseclasses.pySurf`` and saves:

    np.save(f"{name}_cp.npy", np.stack([x_surf, cp_surf], axis=1))

where ``x_surf`` and ``cp_surf`` are the node-based coordinates and Cp values
on the structured surface mesh, ordered from the trailing edge.

Normalisation
-------------
The ADflow dataset deliberately reuses the Cp statistics from the XFoil dataset
so that both datasets live in the same normalised space.  Pass the ``lf_stats``
dict returned by ``XFoilDataset.stats``.

    hf_ds = ADflowDataset(hf_root, lf_stats=lf_ds.stats)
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


class ADflowDataset(Dataset):
    """
    PyTorch Dataset wrapping ADflow RANS Cp outputs.

    Parameters
    ----------
    root      : path to the dataset root directory
    n_points  : number of surface points per sample
    lf_stats  : dict with keys ``cp_mean`` and ``cp_std`` from the
                low-fidelity dataset; if None, computed from this dataset
    normalise : whether to apply z-score normalisation
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self,
                 root:       str,
                 n_points:   int  = 200,
                 lf_stats:   Optional[Dict[str, float]] = None,
                 normalise:  bool = True):
        self.root      = Path(root)
        self.n_points  = n_points
        self.normalise = normalise

        conditions = self._load_conditions()
        self.samples: list = []
        self._load_all(conditions)

        if len(self.samples) == 0:
            raise RuntimeError(
                f"ADflowDataset: no samples loaded from {root}.\n"
                "Check that geometry/ and solutions/ directories exist."
            )

        # Normalisation statistics – prefer the LF statistics for consistency
        if lf_stats is not None:
            self.cp_mean = lf_stats["cp_mean"]
            self.cp_std  = lf_stats["cp_std"]
        elif normalise:
            all_cp = np.concatenate([s["cp"] for s in self.samples])
            self.cp_mean = float(all_cp.mean())
            self.cp_std  = float(all_cp.std()) + 1e-8
        else:
            self.cp_mean = 0.0
            self.cp_std  = 1.0

        log.info(
            "[ADflow HF] Loaded %d samples | Cp mean=%.4f  std=%.4f",
            len(self.samples), self.cp_mean, self.cp_std,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_conditions(self) -> list:
        cond_path = self.root / "conditions.json"
        if not cond_path.exists():
            raise FileNotFoundError(
                f"conditions.json not found in {self.root}."
            )
        with open(cond_path) as fh:
            return json.load(fh)

    def _load_one(self, entry: dict) -> Optional[dict]:
        """
        Parse a single ADflow sample.

        The *.npy file stores an (M, 2) array where column 0 is x/c and
        column 1 is the surface Cp value on ADflow's structured mesh nodes.
        We resample it to ``n_points`` using arc-length interpolation so it
        aligns with the geometry.
        """
        name = entry["name"]
        aoa  = float(entry["AoA"])
        ma   = float(entry["Ma"])
        re   = float(entry.get("Re", 1e6))

        geom_path = self.root / "geometry"  / f"{name}.dat"
        sol_path  = self.root / "solutions" / f"{name}_cp.npy"

        if not geom_path.exists():
            log.warning("ADflow: geometry file missing – %s", geom_path)
            return None
        if not sol_path.exists():
            log.warning("ADflow: solution file missing – %s", sol_path)
            return None

        try:
            # ── Geometry ──────────────────────────────────────────────
            coords_raw = load_dat(str(geom_path))
            coords     = resample(coords_raw, self.n_points)
            feat       = build_input_features(coords, aoa, ma, re)   # (6, n)

            # ── Cp from ADflow CGNS surface extraction ─────────────────
            # Shape: (M_adflow, 2)  with cols [x/c, Cp]
            sol    = np.load(str(sol_path))                          # (M, 2)
            t_raw  = np.linspace(0.0, 1.0, len(sol))
            t_new  = np.linspace(0.0, 1.0, self.n_points)
            cp     = np.interp(t_new, t_raw, sol[:, 1]).astype(np.float32)

        except Exception as exc:
            log.warning("ADflow: skipped %s (%s)", name, exc)
            return None

        return {
            "feat": feat,
            "cp":   cp,
            "x":    coords[:, 0],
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
    # Public statistics interface (mirrors XFoilDataset)
    # ------------------------------------------------------------------

    @property
    def stats(self) -> Dict[str, float]:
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
        feat  : (6, n_points)   input channels
        cp_n  : (1, n_points)   normalised Cp (target)
        x     : (n_points,)     x/c coordinate
        """
        s    = self.samples[idx]
        feat = torch.tensor(s["feat"], dtype=torch.float32)
        cp   = torch.tensor(s["cp"],   dtype=torch.float32)
        cp_n = ((cp - self.cp_mean) / self.cp_std).unsqueeze(0)
        x    = torch.tensor(s["x"],    dtype=torch.float32)
        return feat, cp_n, x
