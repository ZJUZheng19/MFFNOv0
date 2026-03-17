"""
training/loss.py
----------------
Physics-informed composite loss function.

Total loss
----------
    L = L_data + λ_CL · L_CL + λ_Kutta · L_Kutta + λ_smooth · L_smooth

L_data   : relative L2 error on Cp (normalised MSE)
L_CL     : error on integrated lift coefficient  CL = -∮ Cp n_y ds
L_Kutta  : trailing-edge pressure continuity (Kutta condition)
L_smooth : curvature smoothness regularisation on predicted Cp

Design notes
------------
* The data loss uses *relative* L2 (||ŷ−y||₂ / ||y||₂) rather than raw MSE,
  which is scale-invariant and matches the evaluation metric commonly used in
  the FNO literature.
* The physics terms are soft constraints: they add gradient signal but the
  model is never forced to satisfy them exactly.
* λ weights can be set to 0 to deactivate individual terms (e.g. set
  λ_smooth=0 to allow sharper shock capturing).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsInformedLoss(nn.Module):
    """
    Composite loss for airfoil Cp prediction.

    Parameters
    ----------
    lam_cl     : weight for lift coefficient constraint
    lam_kutta  : weight for Kutta condition at trailing edge
    lam_smooth : weight for curvature smoothness regularisation
    """

    def __init__(self,
                 lam_cl:     float = 0.10,
                 lam_kutta:  float = 0.05,
                 lam_smooth: float = 0.01):
        super().__init__()
        self.lam_cl     = lam_cl
        self.lam_kutta  = lam_kutta
        self.lam_smooth = lam_smooth

    # ══════════════════════════════════════════════════════════════════
    # Individual loss terms
    # ══════════════════════════════════════════════════════════════════

    @staticmethod
    def _rel_l2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Relative L2 loss: mean over the batch of ||ŷ−y||₂ / (||y||₂ + ε).
        """
        diff = pred - target
        denom = target.norm(dim=-1, keepdim=True) + 1e-8
        return (diff.norm(dim=-1, keepdim=True) / denom).mean()

    @staticmethod
    def _integrate_cl(cp: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Approximate lift coefficient via trapezoidal integration.

        Assumes Selig wrap-around order (upper: TE→LE, lower: LE→TE).

        CL ≈ ∫ Cp_lower dx − ∫ Cp_upper dx

        Parameters
        ----------
        cp : (B, 1, L)
        x  : (B, L)

        Returns
        -------
        CL : (B,)
        """
        cp = cp.squeeze(1)          # (B, L)
        n  = cp.shape[-1]
        h  = n // 2

        cp_u, x_u = cp[:, :h], x[:, :h]   # upper  (TE→LE, x decreasing)
        cp_l, x_l = cp[:, h:], x[:, h:]   # lower  (LE→TE, x increasing)

        def trap(f, xv):
            dx = xv[:, 1:] - xv[:, :-1]   # (B, L-1)
            return ((f[:, :-1] + f[:, 1:]) * 0.5 * dx).sum(dim=-1)

        return trap(cp_l, x_l) - trap(cp_u, x_u)   # (B,)

    @staticmethod
    def _kutta_loss(cp: torch.Tensor) -> torch.Tensor:
        """
        Kutta condition: pressure must be continuous at the trailing edge.

        The trailing edge corresponds to the first and last points in the
        Selig wrap-around ordering (both should coincide at x/c = 1).

        L_Kutta = mean( (Cp_TE_first − Cp_TE_last)² )
        """
        cp = cp.squeeze(1)              # (B, L)
        return F.mse_loss(cp[:, 0], cp[:, -1])

    @staticmethod
    def _smooth_loss(cp: torch.Tensor) -> torch.Tensor:
        """
        Curvature smoothness regularisation.

        Penalises large second-order differences in predicted Cp (discourages
        spurious oscillations away from shocks).

        L_smooth = mean( ||Δ²Cp||₂² )  where Δ² is the second difference.
        """
        cp  = cp.squeeze(1)             # (B, L)
        d2  = cp[:, 2:] - 2 * cp[:, 1:-1] + cp[:, :-2]
        return (d2 ** 2).mean()

    # ══════════════════════════════════════════════════════════════════
    # Forward
    # ══════════════════════════════════════════════════════════════════

    def forward(self,
                pred:   torch.Tensor,
                target: torch.Tensor,
                x:      torch.Tensor,
                cl_target: torch.Tensor = None
                ) -> dict:
        """
        Compute composite loss.

        Parameters
        ----------
        pred      : (B, 1, L)  predicted Cp (normalised)
        target    : (B, 1, L)  ground-truth Cp (normalised)
        x         : (B, L)     x/c coordinates
        cl_target : (B,)       ground-truth CL (optional; if None, L_CL = 0)

        Returns
        -------
        dict with keys: total, data, cl, kutta, smooth
        """
        l_data   = self._rel_l2(pred, target)
        l_kutta  = self._kutta_loss(pred)
        l_smooth = self._smooth_loss(pred)

        if cl_target is not None:
            cl_pred = self._integrate_cl(pred, x)
            l_cl = F.mse_loss(cl_pred, cl_target)
        else:
            # Soft self-consistency: CL from pred should integrate reasonably
            cl_pred = self._integrate_cl(pred, x)
            l_cl = (cl_pred ** 2).mean() * 0.0   # disabled; zero gradient

        total = (l_data
                 + self.lam_cl     * l_cl
                 + self.lam_kutta  * l_kutta
                 + self.lam_smooth * l_smooth)

        return {
            "total":  total,
            "data":   l_data,
            "cl":     l_cl,
            "kutta":  l_kutta,
            "smooth": l_smooth,
        }
