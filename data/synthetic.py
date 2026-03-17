"""
data/synthetic.py
-----------------
Synthetic dataset generator for pipeline testing (no CFD software required).

Mimics the on-disk layout expected by XFoilDataset and ADflowDataset so the
full training pipeline can be exercised without running XFoil or ADflow.

Cp model
--------
A physically motivated but approximate analytical formula is used:
    Cp(s) ≈ 1 − [u(s)/U∞]²
where u(s) is estimated from the thin-airfoil velocity distribution.  Noise is
added to simulate measurement/discretisation error at each fidelity level.

Usage
-----
    from data.synthetic import generate_datasets
    generate_datasets(lf_root="xfoil_dataset", hf_root="adflow_dataset",
                      n_lf=500, n_hf=30, n_pts=200)
"""

import json
from pathlib import Path

import numpy as np

from .geometry import naca4, save_dat


# ─────────────────────────────────────────────────────────────────────────────
# Physics approximation
# ─────────────────────────────────────────────────────────────────────────────

def _approx_cp(coords: np.ndarray,
               aoa_deg: float,
               mach: float,
               noise_std: float,
               rng: np.random.Generator) -> np.ndarray:
    """
    Analytical Cp approximation (rough but topology-correct for testing).

    Prandtl-Glauert compressibility correction is applied:
        Cp_comp = Cp_inc / sqrt(1 - Ma²)
    """
    x, y = coords[:, 0], coords[:, 1]
    aoa  = np.radians(aoa_deg)

    # Thin-airfoil model: velocity perturbation from camber + thickness
    # Upper/lower surface distinguished by the sign of y
    side = np.sign(y + 1e-9)
    u_over_U = 1.0 + side * (2 * aoa * (1 - x) + 4 * np.abs(y))
    cp_inc = 1.0 - u_over_U ** 2

    # Prandtl-Glauert correction (subsonic only)
    beta = max(np.sqrt(max(1.0 - mach ** 2, 0.01)), 0.1)
    cp   = cp_inc / beta

    noise = rng.normal(0.0, noise_std, size=len(cp))
    return (cp + noise).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def generate_datasets(lf_root:   str = "xfoil_dataset",
                      hf_root:   str = "adflow_dataset",
                      n_lf:      int = 500,
                      n_hf:      int = 30,
                      n_pts:     int = 200,
                      seed:      int = 0) -> None:
    """
    Generate synthetic XFoil (LF) and ADflow (HF) datasets.

    The LF dataset has more samples and higher noise; the HF dataset has
    fewer samples and lower noise, reflecting real-world data ratios.

    Parameters
    ----------
    lf_root   : output directory for the XFoil-format dataset
    hf_root   : output directory for the ADflow-format dataset
    n_lf      : number of low-fidelity samples
    n_hf      : number of high-fidelity samples
    n_pts     : surface points per airfoil
    seed      : random seed for reproducibility
    """
    rng = np.random.default_rng(seed)

    specs = [
        (lf_root, n_lf, "polars",    "_cp.txt", 0.08, True),
        (hf_root, n_hf, "solutions", "_cp.npy", 0.02, False),
    ]

    for root, n, sol_dir_name, sol_ext, noise, is_lf in specs:
        root_path = Path(root)
        (root_path / "geometry").mkdir(parents=True, exist_ok=True)
        (root_path / sol_dir_name).mkdir(parents=True, exist_ok=True)

        conditions = []
        for i in range(n):
            # Random NACA 4-digit parameters
            m   = rng.uniform(0.00, 0.08)
            p   = rng.uniform(0.20, 0.60) if m > 1e-3 else 0.40
            t   = rng.uniform(0.08, 0.18)
            aoa = rng.uniform(-2.0, 10.0)
            ma  = rng.uniform(0.10, 0.50)
            re  = rng.uniform(1e6, 5e6)
            name = f"naca_{int(m*100):02d}{int(p*10):01d}{int(t*100):02d}_{i:04d}"

            # ── Geometry ──────────────────────────────────────────────
            raw_coords = naca4(m, p, t, n_pts)                  # (2n-1, 2)
            geom_path  = root_path / "geometry" / f"{name}.dat"
            save_dat(str(geom_path), raw_coords, name)

            # ── Cp ────────────────────────────────────────────────────
            cp = _approx_cp(raw_coords, aoa, ma, noise, rng)

            if is_lf:
                # XFoil format: two-column ASCII
                sol_path = root_path / sol_dir_name / f"{name}{sol_ext}"
                x_out = np.linspace(0.0, 1.0, n_pts)
                t_g   = np.linspace(0.0, 1.0, len(raw_coords))
                cp_out = np.interp(np.linspace(0.0, 1.0, n_pts), t_g, cp)
                with open(sol_path, "w") as fh:
                    fh.write("# x/c    Cp\n")
                    for xi, ci in zip(x_out, cp_out):
                        fh.write(f"  {xi:.6f}  {ci:.6f}\n")
            else:
                # ADflow format: (n_pts, 2) npy array [x/c, Cp]
                sol_path = root_path / sol_dir_name / f"{name}{sol_ext}"
                x_sol  = np.linspace(0.0, 1.0, n_pts)
                t_g    = np.linspace(0.0, 1.0, len(raw_coords))
                cp_sol = np.interp(np.linspace(0.0, 1.0, n_pts), t_g, cp)
                np.save(str(sol_path),
                        np.stack([x_sol, cp_sol], axis=1))

            conditions.append({
                "name": name,
                "AoA":  float(aoa),
                "Ma":   float(ma),
                "Re":   float(re),
            })

        with open(root_path / "conditions.json", "w") as fh:
            json.dump(conditions, fh, indent=2)

        label = "XFoil LF" if is_lf else "ADflow HF"
        print(f"  [{label}] Generated {n} samples → {root}/")
