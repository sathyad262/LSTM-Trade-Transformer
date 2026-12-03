"""
Directional Volatility-Adjusted (DVA) Loss & Multi-Task Objective.

Implements:
  L_Huber(e) = 0.5 * e^2 if |e| <= delta else delta * (|e| - 0.5 * delta)
  L_dir      = mean(max(0, -y_pred * sign(y_true)))
  lambda_t   = lambda_base + normalized_volatility * (lambda_max - lambda_base)
               (uses normalized crypto ATR / realized volatility proxy, NOT mislabelled VIX)
  L_DVA      = L_Huber + lambda_t * L_dir

  L_total    = alpha * L_price + beta * L_regime + gamma * L_volatility + eta * L_risk
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


class DirectionalVolatilityAdjustedLoss(nn.Module):
    """Huber magnitude loss + dynamically volatility-scaled directional penalty."""

    def __init__(
        self,
        delta: float = 1.0,
        lambda_base: float = 0.1,
        lambda_max: float = 1.5,
    ):
        super().__init__()
        self.delta = delta
        self.lambda_base = lambda_base
        self.lambda_max = lambda_max
        self.huber = nn.HuberLoss(delta=delta, reduction="none")

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        normalized_volatility: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        y_pred = y_pred.view(-1)
        y_true = y_true.view(-1)

        loss_huber = self.huber(y_pred, y_true)
        dir_penalty = torch.relu(-(y_pred * torch.sign(y_true)))

        if normalized_volatility is not None:
            vol_norm = torch.clamp(normalized_volatility.view(-1), 0.0, 1.0)
            lam_t = self.lambda_base + vol_norm * (self.lambda_max - self.lambda_base)
        else:
            lam_t = torch.full_like(dir_penalty, 0.5 * (self.lambda_base + self.lambda_max))

        return (loss_huber + lam_t * dir_penalty).mean()


class MultiTaskDVALoss(nn.Module):
    """
    Combined multi-task objective:
      L_total = alpha * L_price(DVA) + beta * L_regime(CE) + gamma * L_volatility(CE + Huber) + eta * L_risk(SmoothL1)
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.45,
        gamma: float = 0.30,
        eta: float = 0.25,
        huber_delta: float = 1.0,
        lambda_base: float = 0.1,
        lambda_max: float = 1.5,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.eta = eta

        self.price_loss = DirectionalVolatilityAdjustedLoss(
            delta=huber_delta, lambda_base=lambda_base, lambda_max=lambda_max
        )
        self.regime_ce = nn.CrossEntropyLoss()
        self.vol_ce = nn.CrossEntropyLoss()
        self.vol_reg = nn.HuberLoss(delta=0.05)
        self.risk_loss = nn.SmoothL1Loss()

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        l_price = self.price_loss(
            outputs["price_return"],
            targets["y_return"],
            targets.get("vol_proxy"),
        )
        l_regime = self.regime_ce(outputs["regime_logits"], targets["y_regime"])
        l_vol_cls = self.vol_ce(outputs["vol_logits"], targets["y_vol_class"])
        l_vol_cont = self.vol_reg(outputs["vol_cont"], targets["y_vol_cont"])
        l_vol = l_vol_cls + 5.0 * l_vol_cont
        l_risk = self.risk_loss(outputs["risk_score"], targets["y_risk"])

        total = (
            self.alpha * l_price
            + self.beta * l_regime
            + self.gamma * l_vol
            + self.eta * l_risk
        )
        parts = {
            "total": float(total.detach().item()),
            "price": float(l_price.detach().item()),
            "regime": float(l_regime.detach().item()),
            "volatility": float(l_vol.detach().item()),
            "risk": float(l_risk.detach().item()),
        }
        return total, parts
