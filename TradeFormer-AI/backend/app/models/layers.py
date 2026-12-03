"""Shared neural layers: Sinusoidal Positional Encoding, Bidirectional Cross-Attention, and Multi-Task Heads."""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Standard non-learnable sinusoidal positional encoding for temporal sequence awareness."""

    def __init__(self, d_model: int, max_len: int = 2048, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerStreamBlock(nn.Module):
    """Lightweight Transformer Encoder block with Multi-Head Self-Attention, FFN, residuals & LayerNorm."""

    def __init__(self, d_model: int = 32, num_heads: int = 4, dropout: float = 0.2, causal: bool = True):
        super().__init__()
        self.causal = causal
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_mask = None
        if self.causal:
            seq_len = x.size(1)
            attn_mask = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=x.dtype),
                diagonal=1,
            )
        attn_out, _ = self.self_attn(x, x, x, attn_mask=attn_mask, need_weights=False)
        x = self.norm1(x + self.drop1(attn_out))
        x = self.norm2(x + self.ffn(x))
        return x


class BidirectionalCrossAttentionFusion(nn.Module):
    """
    Bidirectional Cross-Attention between Transformer (global) and Recurrent (local) representations:
      - T -> R: Q = Recurrent, K = Transformer, V = Transformer
      - R -> T: Q = Transformer, K = Recurrent, V = Recurrent
    Followed by concatenation, linear projection, GELU, and LayerNorm.
    """

    def __init__(self, d_model: int = 32, num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.cross_t2r = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_t2r = nn.LayerNorm(d_model)

        self.cross_r2t = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_r2t = nn.LayerNorm(d_model)

        self.fusion_proj = nn.Linear(d_model * 2, d_model)
        self.fusion_act = nn.GELU()
        self.fusion_norm = nn.LayerNorm(d_model)
        self.fusion_drop = nn.Dropout(dropout)

    def forward(self, trans_feat: torch.Tensor, recur_feat: torch.Tensor) -> torch.Tensor:
        # Transformer-to-Recurrent: Q=recur, K=trans, V=trans
        t2r_out, _ = self.cross_t2r(query=recur_feat, key=trans_feat, value=trans_feat, need_weights=False)
        t2r = self.norm_t2r(recur_feat + t2r_out)

        # Recurrent-to-Transformer: Q=trans, K=recur, V=recur
        r2t_out, _ = self.cross_r2t(query=trans_feat, key=recur_feat, value=recur_feat, need_weights=False)
        r2t = self.norm_r2t(trans_feat + r2t_out)

        concat = torch.cat([t2r, r2t], dim=-1)
        fused = self.fusion_act(self.fusion_proj(concat))
        return self.fusion_drop(self.fusion_norm(fused))


class TriStreamCrossAttentionFusion(nn.Module):
    """
    Genuine three-stream attention fusion across Transformer, LSTM, and GRU streams:
      - Each stream attends to the concatenation of the other two streams along the sequence dimension
      - Gated residual fusion projects all 3 enriched streams into d_model
    """

    def __init__(self, d_model: int = 32, num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.attn_t = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm_t = nn.LayerNorm(d_model)

        self.attn_l = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm_l = nn.LayerNorm(d_model)

        self.attn_g = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm_g = nn.LayerNorm(d_model)

        self.gate = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.norm_out = nn.LayerNorm(d_model)

    def forward(
        self, trans_feat: torch.Tensor, lstm_feat: torch.Tensor, gru_feat: torch.Tensor
    ) -> torch.Tensor:
        kv_for_t = torch.cat([lstm_feat, gru_feat], dim=1)
        t_ctx, _ = self.attn_t(query=trans_feat, key=kv_for_t, value=kv_for_t, need_weights=False)
        t_enr = self.norm_t(trans_feat + t_ctx)

        kv_for_l = torch.cat([trans_feat, gru_feat], dim=1)
        l_ctx, _ = self.attn_l(query=lstm_feat, key=kv_for_l, value=kv_for_l, need_weights=False)
        l_enr = self.norm_l(lstm_feat + l_ctx)

        kv_for_g = torch.cat([trans_feat, lstm_feat], dim=1)
        g_ctx, _ = self.attn_g(query=gru_feat, key=kv_for_g, value=kv_for_g, need_weights=False)
        g_enr = self.norm_g(gru_feat + g_ctx)

        combined = torch.cat([t_enr, l_enr, g_enr], dim=-1)
        return self.norm_out(self.gate(combined))


class MultiTaskPredictionHeads(nn.Module):
    """
    Four prediction heads fed from the fused temporal representation:
      1. price_return: next-candle scaled log-return regression
      2. regime_logits: 3-class (Bearish, Sideways, Bullish) logits
      3. vol_logits & vol_cont: 3-class (Low, Medium, High) + continuous realized volatility
      4. risk_score: sigmoid risk estimate in [0, 1] (multiplied by 100 at inference)
    """

    def __init__(self, d_model: int = 32, dropout: float = 0.2):
        super().__init__()
        self.shared_norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

        self.price_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.regime_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )
        self.vol_class_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )
        self.vol_cont_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
            nn.Softplus(),
        )
        self.risk_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, fused_seq: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Combine last timestep representation with global average pooling for stability
        last_step = fused_seq[:, -1, :]
        mean_pool = fused_seq.mean(dim=1)
        h = self.drop(self.shared_norm(0.7 * last_step + 0.3 * mean_pool))

        return {
            "price_return": self.price_head(h).squeeze(-1),
            "regime_logits": self.regime_head(h),
            "vol_logits": self.vol_class_head(h),
            "vol_cont": self.vol_cont_head(h).squeeze(-1),
            "risk_score": self.risk_head(h).squeeze(-1),
        }
