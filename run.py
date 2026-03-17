"""
run.py
------
Main entry point for the NeuralOperator-based MF-FNO airfoil experiment.

Usage
-----
    # Full 3-stage training on synthetic data (no CFD software needed):
    python run.py

    # Select stages to run:
    python run.py --stages 1 2

    # Point to real data directories:
    python run.py --lf-root /path/to/xfoil_dataset --hf-root /path/to/adflow_dataset

NeuralOperator install (required)
----------------------------------
    pip install neuraloperator

The ``neuralop`` package provides FNO, TFNO, FNOBlocks, and ChannelMLP.
All FNO operator arithmetic lives inside NeuralOperator; this project only
adds the multi-fidelity wiring (CorrelationNet) and the training curriculum.
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, ".")

from config     import Config, cfg
from data       import XFoilDataset, ADflowDataset, generate_datasets
from models     import MF_FNO
from training   import MF_FNO_Trainer
from evaluation import (plot_cp_comparison,
                         plot_training_history,
                         plot_error_distribution)

# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s [%(levelname)s] %(message)s",
    datefmt = "%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(cfg.paths.log_file, mode="w"),
    ],
)
log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="NeuralOperator MF-FNO airfoil")
    p.add_argument("--stages",   nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--n-lf",     type=int, default=500)
    p.add_argument("--n-hf",     type=int, default=30)
    p.add_argument("--lf-root",  type=str, default=cfg.paths.lf_root)
    p.add_argument("--hf-root",  type=str, default=cfg.paths.hf_root)
    return p.parse_args()


def main():
    args = parse_args()
    cfg.paths.lf_root = args.lf_root
    cfg.paths.hf_root = args.hf_root

    log.info("=" * 60)
    log.info("  NeuralOperator MF-FNO  |  Airfoil Cp Prediction")
    log.info("  Backend: neuralop (FNO + TFNO + FNOBlocks + ChannelMLP)")
    log.info("  Device : %s", "cuda" if torch.cuda.is_available() else "cpu")
    log.info("=" * 60)

    # ── Data ──────────────────────────────────────────────────────────
    if not Path(cfg.paths.lf_root).exists():
        log.info("Dataset not found – generating synthetic data …")
        generate_datasets(
            lf_root=cfg.paths.lf_root, hf_root=cfg.paths.hf_root,
            n_lf=args.n_lf, n_hf=args.n_hf, n_pts=cfg.data.n_points,
        )

    lf_ds = XFoilDataset(cfg.paths.lf_root,
                          n_points=cfg.data.n_points, normalise=cfg.data.normalise)
    hf_ds = ADflowDataset(cfg.paths.hf_root,
                           n_points=cfg.data.n_points, lf_stats=lf_ds.stats,
                           normalise=cfg.data.normalise)

    n_hf  = len(hf_ds)
    n_val = max(1, int(cfg.data.val_frac_hf * n_hf))
    hf_train, hf_val = torch.utils.data.random_split(
        hf_ds, [n_hf - n_val, n_val],
        generator=torch.Generator().manual_seed(cfg.data.seed))
    log.info("HF split → train=%d, val=%d", len(hf_train), len(hf_val))

    # ── Model ─────────────────────────────────────────────────────────
    model = MF_FNO(cfg=cfg.model)
    breakdown = model.param_breakdown()
    log.info("Parameter breakdown:")
    for k, v in breakdown.items():
        log.info("  %-20s %8d", k, v)
    log.info("  %-20s %8d", "TOTAL (trainable)", model.trainable_params())

    # ── Training ──────────────────────────────────────────────────────
    trainer = MF_FNO_Trainer(model=model, cfg=cfg)
    trainer._cp_mean = lf_ds.cp_mean  # ← 新增
    trainer._cp_std = lf_ds.cp_std  # ← 新增

    if 1 in args.stages:
        trainer.train_stage1(lf_ds)
    if 2 in args.stages:
        trainer.train_stage2(hf_train)
    if 3 in args.stages:
        trainer.train_stage3(hf_train)

    # ── Evaluation ────────────────────────────────────────────────────
    log.info("─" * 60)
    lf_result       = trainer.evaluate(lf_ds,    label="LF (XFoil)",    use_uq=False)
    hf_train_result = trainer.evaluate(hf_train, label="HF Train (ADflow)")
    hf_val_result   = trainer.evaluate(hf_val,   label="HF Val   (ADflow)")

    # ── Plots ─────────────────────────────────────────────────────────
    pd, n = cfg.paths.plot_dir, cfg.eval.n_plot
    plot_cp_comparison(hf_val_result,   n_show=n, tag="hf_val",   plot_dir=pd)
    plot_cp_comparison(hf_train_result, n_show=n, tag="hf_train", plot_dir=pd)
    plot_cp_comparison(lf_result,       n_show=n, tag="lf",       plot_dir=pd)
    plot_training_history(trainer.history, plot_dir=pd)
    plot_error_distribution([lf_result, hf_train_result, hf_val_result], plot_dir=pd)

    trainer.save_final()
    log.info("Done. Outputs in %s/ and %s/", cfg.paths.save_dir, cfg.paths.plot_dir)


if __name__ == "__main__":
    main()
