"""
data/geometry.py
----------------
Airfoil geometry utilities: parsing, resampling, curvature.

These functions are shared by both the XFoil and ADflow dataset modules and
have no dependency on PyTorch, so they can be unit-tested cheaply with NumPy.

Supported geometry formats
---------------------------
* Selig .dat  (name line + x y rows, possibly two-column or whitespace-delimited)
* Raw (N,2) numpy array  (already loaded, e.g. from a CGNS surface extraction)
"""

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# File I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_dat(path: str) -> np.ndarray:
    """
    Load a Selig-format .dat file.

    Returns
    -------
    coords : ndarray, shape (N, 2), dtype float32
        [x, y] with x normalised to [0, 1].

    Raises
    ------
    ValueError if the file contains fewer than 4 valid coordinate rows.
    """
    coords = []
    with open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line or line[0].isalpha():
                continue          # skip name / header lines
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                coords.append([float(parts[0]), float(parts[1])])
            except ValueError:
                continue

    if len(coords) < 4:
        raise ValueError(f"Too few coordinates in {path}: {len(coords)} rows")

    coords = np.array(coords, dtype=np.float32)
    # Normalise chord so x ∈ [0, 1]
    x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
    coords[:, 0] = (coords[:, 0] - x_min) / (x_max - x_min + 1e-12)
    return coords


def save_dat(path: str, coords: np.ndarray, name: str = "airfoil") -> None:
    """Save (N,2) coordinates to Selig .dat format."""
    with open(path, "w") as fh:
        fh.write(f"{name}\n")
        for row in coords:
            fh.write(f"  {row[0]:.6f}  {row[1]:.6f}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Geometric operations
# ─────────────────────────────────────────────────────────────────────────────

def resample(coords: np.ndarray, n: int = 200) -> np.ndarray:
    """
    Resample airfoil coordinates to ``n`` points with uniform arc-length
    parameterisation.

    Parameters
    ----------
    coords : (M, 2) float32
    n      : target number of points

    Returns
    -------
    resampled : (n, 2) float32
    """
    # Build arc-length parameter t ∈ [0, 1]
    diffs = np.diff(coords, axis=0)                     # (M-1, 2)
    seg_len = np.sqrt((diffs ** 2).sum(axis=1))         # (M-1,)
    arc = np.concatenate([[0.0], np.cumsum(seg_len)])   # (M,)
    arc = arc / arc[-1]                                 # normalise to [0, 1]

    t_new = np.linspace(0.0, 1.0, n)
    x = np.interp(t_new, arc, coords[:, 0]).astype(np.float32)
    y = np.interp(t_new, arc, coords[:, 1]).astype(np.float32)
    return np.stack([x, y], axis=1)                     # (n, 2)


def curvature(coords: np.ndarray) -> np.ndarray:
    """
    Compute the signed curvature κ of the airfoil contour.

    Uses central finite differences:
        κ = (x' y'' − y' x'') / (x'² + y'²)^(3/2)

    Parameters
    ----------
    coords : (n, 2) float32

    Returns
    -------
    kappa : (n,) float32
    """
    dx  = np.gradient(coords[:, 0])
    dy  = np.gradient(coords[:, 1])
    d2x = np.gradient(dx)
    d2y = np.gradient(dy)
    num = dx * d2y - dy * d2x
    den = (dx ** 2 + dy ** 2) ** 1.5 + 1e-12
    return (num / den).astype(np.float32)


def build_input_features(coords: np.ndarray,
                          aoa_deg: float,
                          mach:    float,
                          reynolds: float) -> np.ndarray:
    """
    Assemble the 6-channel input feature array for a single sample.

    Channels
    --------
    0  x/c   (chord-normalised x)
    1  y/c   (chord-normalised y)
    2  κ     (signed curvature)
    3  AoA*  (angle of attack, normalised by 20°)
    4  Ma    (Mach number, already O(1))
    5  Re*   (Reynolds number, normalised by 6×10⁶)

    Parameters
    ----------
    coords   : (n, 2) float32  – resampled & normalised
    aoa_deg  : float           – angle of attack in degrees
    mach     : float           – freestream Mach number
    reynolds : float           – freestream Reynolds number

    Returns
    -------
    feat : (6, n) float32
    """
    n = coords.shape[0]
    kap = curvature(coords)
    return np.stack([
        coords[:, 0],
        coords[:, 1],
        kap,
        np.full(n, aoa_deg / 20.0,    dtype=np.float32),
        np.full(n, mach,               dtype=np.float32),
        np.full(n, reynolds / 6.0e6,   dtype=np.float32),
    ], axis=0)                                          # (6, n)


# ─────────────────────────────────────────────────────────────────────────────
# NACA 4-digit generator (used by the synthetic data generator)
# ─────────────────────────────────────────────────────────────────────────────

def naca4(m: float, p: float, t: float, n: int = 400) -> np.ndarray:
    """
    Generate (2n-1, 2) coordinates for a NACA 4-digit airfoil.

    Wrap order: upper surface (TE→LE) followed by lower surface (LE→TE).
    This matches the standard Selig convention used by XFoil.

    Parameters
    ----------
    m : max camber (fraction of chord)
    p : max camber location (fraction of chord)
    t : max thickness (fraction of chord)
    n : number of points on each surface

    Returns
    -------
    coords : (2n-1, 2) float32
    """
    x = np.linspace(0.0, 1.0, n)

    # Thickness distribution (NACA formula)
    yt = 5 * t * (0.2969 * np.sqrt(x)
                  - 0.1260 * x
                  - 0.3516 * x ** 2
                  + 0.2843 * x ** 3
                  - 0.1015 * x ** 4)

    if p < 1e-6 or m < 1e-6:
        yc  = np.zeros_like(x)
        dyc = np.zeros_like(x)
    else:
        yc  = np.where(x < p,
                       m / p ** 2 * (2 * p * x - x ** 2),
                       m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x ** 2))
        dyc = np.where(x < p,
                       2 * m / p ** 2 * (p - x),
                       2 * m / (1 - p) ** 2 * (p - x))

    theta = np.arctan(dyc)
    xu = (x  - yt * np.sin(theta)).astype(np.float32)
    yu = (yc + yt * np.cos(theta)).astype(np.float32)
    xl = (x  + yt * np.sin(theta)).astype(np.float32)
    yl = (yc - yt * np.cos(theta)).astype(np.float32)

    xs = np.concatenate([xu[::-1], xl[1:]])
    ys = np.concatenate([yu[::-1], yl[1:]])
    return np.stack([xs, ys], axis=1)
