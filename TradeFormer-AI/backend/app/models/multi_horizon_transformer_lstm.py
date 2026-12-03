"""
Dedicated Multi-Horizon Hybrid Transformer-LSTM Architecture for 1-minute candles.

Predicts three cumulative log-return horizons jointly from a 60-candle 1-minute sequence:
  - Head 1: 5-minute cumulative log return  (r_5  = ln(C[t+5]  / C[t]))
  - Head 2: 15-minute cumulative log return (r_15 = ln(C[t+15] / C[t]))
  - Head 3: 30-minute cumulative log return (r_30 = ln(C[t+30] / C[t]))

Output tensor shape: [batch_size, 3]
"""

from __future__ import annotations

import torch
import torch.nn as nn

from app.models.layers import (
    BidirectionalCrossAttentionFusion,
    SinusoidalPositionalEncoding,
    TransformerStreamBlock,
)


class MultiHorizonTransformerLSTM(nn.Module):
    """
    Parallel 2-Layer Transformer Encoder + Bidirectional LSTM fused via Bidirectional Cross-Attention,
    feeding three independent regression heads (5m, 15m, 30m).
    """

    def __init__(
        self,
        input_dim: int = 16,
        d_model: int = 32,
        num_heads: int = 4,
        num_encoder_layers: int = 2,
        lstm_hidden_size: int = 16,
        lstm_layers: int = 2,
        dropout: float = 0.2,
        causal: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_encoder_layers = num_encoder_layers
        self.lstm_hidden_size = lstm_hidden_size
        self.lstm_layers = lstm_layers
        self.dropout = dropout

        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model=d_model, max_len=512, dropout=dropout)

        # Global Stream: 2-layer Transformer Encoder
        self.transformer_layers = nn.ModuleList(
            [
                TransformerStreamBlock(
                    d_model=d_model, num_heads=num_heads, dropout=dropout, causal=causal
                )
                for _ in range(num_encoder_layers)
            ]
        )

        # Local Stream: Bidirectional LSTM (16 hidden per direction -> 32)
        self.lstm_stream = nn.LSTM(
            input_size=d_model,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.lstm_proj = (
            nn.Linear(lstm_hidden_size * 2, d_model)
            if lstm_hidden_size * 2 != d_model
            else nn.Identity()
        )
        self.norm_lstm = nn.LayerNorm(d_model)

        # Bidirectional Cross-Attention Fusion (T->L and L->T -> concat -> Linear -> LayerNorm)
        self.cross_fusion = BidirectionalCrossAttentionFusion(
            d_model=d_model, num_heads=num_heads, dropout=dropout
        )

        # Shared Feature Representation
        self.shared_repr = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Three Independent Regression Heads (5m, 15m, 30m)
        self.head_5m = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.head_15m = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.head_30m = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_pe = self.pos_enc(self.input_proj(x))

        # Parallel Transformer Encoder stream
        t_feat = x_pe
        for layer in self.transformer_layers:
            t_feat = layer(t_feat)

        # Parallel Bidirectional LSTM stream
        l_out, _ = self.lstm_stream(x_pe)
        l_feat = self.norm_lstm(x_pe + self.lstm_proj(l_out))

        # Bidirectional Cross-Attention Fusion
        fused = self.cross_fusion(t_feat, l_feat)

        # Temporal pooling into shared representation
        pooled = 0.7 * fused[:, -1, :] + 0.3 * fused.mean(dim=1)
        shared = self.shared_repr(pooled)

        out_5m = self.head_5m(shared)
        out_15m = self.head_15m(shared)
        out_30m = self.head_30m(shared)

        return torch.cat([out_5m, out_15m, out_30m], dim=-1)  # [batch_size, 3]


class WeightedMultiHorizonHuberLoss(nn.Module):
    """
    L_total = w5 * Huber(y5, pred5) + w15 * Huber(y15, pred15) + w30 * Huber(y30, pred30)
    """

    def __init__(
        self,
        w5: float = 1.0 / 3.0,
        w15: float = 1.0 / 3.0,
        w30: float = 1.0 / 3.0,
        delta: float = 1.0,
    ):
        super().__init__()
        self.w5 = w5
        self.w15 = w15
        self.w30 = w30
        self.huber = nn.HuberLoss(delta=delta, reduction="mean")

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if preds.ndim != 2 or preds.size(1) != 3:
            raise ValueError(f"Expected predictions shape [B, 3], got {tuple(preds.shape)}")
        if targets.ndim != 2 or targets.size(1) != 3:
            raise ValueError(f"Expected targets shape [B, 3], got {tuple(targets.shape)}")

        l5 = self.huber(preds[:, 0], targets[:, 0])
        l15 = self.huber(preds[:, 1], targets[:, 1])
        l30 = self.huber(preds[:, 2], targets[:, 2])
        return self.w5 * l5 + self.w15 * l15 + self.w30 * l30
