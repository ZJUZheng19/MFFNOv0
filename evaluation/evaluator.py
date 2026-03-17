"""
evaluation/evaluator.py
-----------------------
Visualisation utilities for MF-FNO results.

Functions
---------
plot_cp_comparison  – side-by-side Cp curves with uncertainty bands
plot_training_history – stage-separated loss curves
plot_error_distribution – histogram of per-sample relative L2 errors
"""

import os
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

plt.rcParams.update({
    "font.family":      "serif",
    "font.serif":       ["Times New Roman", "DejaVu Serif"],
    "font.size":        11,
    "axes.labelsize":   12,
    "axes.titlesize":   12,
    "legend.fontsize":  10,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
})


# ─────────────────────────────────────────────────────────────────────────────

def plot_cp_comparison(result: dict,
                       n_show:   int = 4,
                       tag:      str = "",
                       plot_dir: str = "plots") -> None:
    """
    Plot Cp prediction vs. ground truth for ``n_show`` samples.

    Shows uncertainty bands when ``result["std"]`` is non-zero (MC-Dropout UQ).

    Parameters
    ----------
    result   : dict from ``MF_FNO_Trainer.evaluate()``
    n_show   : number of airfoil samples to display
    tag      : filename suffix
    plot_dir : output directory
    """
    pred = result["pred"].squeeze(1).numpy()    # (N, L)
    true = result["true"].squeeze(1).numpy()
    x    = result["x"].numpy()                  # (N, L)
    std  = result["std"].squeeze(1).numpy()
    label = result.get("label", "")

    n_show = min(n_show, len(pred))
    fig, axes = plt.subplots(1, n_show, figsize=(4.5 * n_show, 3.8), sharey=False)
    if n_show == 1:
        axes = [axes]

    for k, ax in enumerate(axes):
        ax.plot(x[k], true[k], "k-",  lw=1.5, label="Ground truth")
        ax.plot(x[k], pred[k], "r--", lw=1.5, label="MF-FNO")
        if std[k].max() > 1e-6:
            ax.fill_between(x[k],
                            pred[k] - 2 * std[k],
                            pred[k] + 2 * std[k],
                            color="red", alpha=0.15, label=r"$\pm 2\sigma$")
        ax.invert_yaxis()           # Cp convention: negative up
        ax.set_xlabel("x/c")
        ax.set_ylabel("Cp")
        ax.set_title(f"Sample {k+1}")
        ax.legend(fontsize=9)
        ax.grid(True, ls="--", alpha=0.4)

    fig.suptitle(f"Cp Prediction – {label}", y=1.02)
    plt.tight_layout()

    fname = Path(plot_dir) / f"cp_comparison_{tag}.pdf"
    plt.savefig(fname)
    print(f"  Saved: {fname}")
    plt.close(fig)


def plot_training_history(history:  dict,
                          plot_dir: str = "plots") -> None:
    """
    Plot training loss curves, colour-coded by stage.

    Parameters
    ----------
    history  : dict from ``MF_FNO_Trainer.history``
    plot_dir : output directory
    """
    stages     = np.array(history["stage"])
    epochs     = np.array(history["epoch"])
    train_loss = np.array(history["train_loss"])

    fig, ax = plt.subplots(figsize=(7, 4))
    colours = {1: "#2196F3", 2: "#4CAF50", 3: "#FF5722"}
    labels  = {1: "Stage 1 (LF pre-train)",
               2: "Stage 2 (HF fine-tune)",
               3: "Stage 3 (E2E fine-tune)"}

    for s in [1, 2, 3]:
        mask = stages == s
        if not mask.any():
            continue
        # Use a global index for x-axis so stages appear in order
        idx = np.where(mask)[0]
        ax.semilogy(idx, train_loss[mask],
                    color=colours[s], lw=1.5, label=labels[s])
        ax.axvspan(idx[0], idx[-1], color=colours[s], alpha=0.05)

    ax.set_xlabel("Training iteration (across all stages)")
    ax.set_ylabel("Training loss (log scale)")
    ax.set_title("MF-FNO Training History")
    ax.legend()
    ax.grid(True, which="both", ls="--", alpha=0.4)
    plt.tight_layout()

    fname = Path(plot_dir) / "training_history.pdf"
    plt.savefig(fname)
    print(f"  Saved: {fname}")
    plt.close(fig)


def plot_error_distribution(results: list,
                             plot_dir: str = "plots") -> None:
    """
    Histogram of per-sample relative L2 errors for multiple result dicts.

    Parameters
    ----------
    results  : list of dicts from ``MF_FNO_Trainer.evaluate()``
    plot_dir : output directory
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    colours = ["#2196F3", "#FF5722", "#4CAF50"]

    for i, res in enumerate(results):
        pred = res["pred"].squeeze(1).numpy()   # (N, L)
        true = res["true"].squeeze(1).numpy()
        denom = np.linalg.norm(true, axis=-1) + 1e-8
        errors = np.linalg.norm(pred - true, axis=-1) / denom  # (N,)
        ax.hist(errors, bins=20, alpha=0.6,
                color=colours[i % len(colours)],
                label=f"{res.get('label', i)}  (mean={errors.mean():.3f})")

    ax.set_xlabel("Relative L2 error")
    ax.set_ylabel("Count")
    ax.set_title("Per-sample Error Distribution")
    ax.legend()
    ax.grid(True, ls="--", alpha=0.4)
    plt.tight_layout()

    fname = Path(plot_dir) / "error_distribution.pdf"
    plt.savefig(fname)
    print(f"  Saved: {fname}")
    plt.close(fig)
