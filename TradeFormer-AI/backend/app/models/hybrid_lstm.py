"""MODEL D: Parallel Hybrid Transformer-LSTM with Bidirectional Cross-Attention Fusion."""

from __future__ import annotations

from typing import Dict
import torch
import torch.nn as nn

from app.models.layers import (
    BidirectionalCrossAttentionFusion,
    MultiTaskPredictionHeads,
    SinusoidalPositionalEncoding,
    TransformerStreamBlock,
)


class HybridTransformerLSTM(nn.Module):
    """
    Primary proposed architecture:
      Input -> Linear Projection -> Sinusoidal Positional Encoding
            -> Parallel [Transformer Encoder Stream || Bidirectional LSTM Stream]
            -> Bidirectional Cross-Attention Fusion (T->L and L->T)
            -> Multi-Task Prediction Heads (Price, Regime, Volatility, Risk)
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 32,
        num_heads: int = 4,
        hidden_size: int = 16,
        num_layers: int = 2,
        dropout: float = 0.2,
        causal: bool = True,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model=d_model, dropout=dropout)

        # Global Transformer Stream
        self.transformer_stream = TransformerStreamBlock(
            d_model=d_model, num_heads=num_heads, dropout=dropout, causal=causal
        )

        # Local Bidirectional LSTM Stream (hidden_size=16 per direction -> 32)
        self.lstm_stream = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.lstm_proj = nn.Linear(hidden_size * 2, d_model) if hidden_size * 2 != d_model else nn.Identity()
        self.norm_lstm = nn.LayerNorm(d_model)

        # Bidirectional Cross-Attention Fusion
        self.cross_fusion = BidirectionalCrossAttentionFusion(
            d_model=d_model, num_heads=num_heads, dropout=dropout
        )

        # Multi-Task Prediction Heads
        self.heads = MultiTaskPredictionHeads(d_model=d_model, dropout=dropout)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_pe = self.pos_enc(self.input_proj(x))

        # Parallel execution of global and local streams
        trans_feat = self.transformer_stream(x_pe)
        lstm_out, _ = self.lstm_stream(x_pe)
        lstm_feat = self.norm_lstm(x_pe + self.lstm_proj(lstm_out))

        # Bidirectional Cross-Attention feature fusion
        fused = self.cross_fusion(trans_feat, lstm_feat)
        return self.heads(fused)
