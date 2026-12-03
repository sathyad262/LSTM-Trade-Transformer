"""MODEL E: Parallel Hybrid Transformer-GRU with Bidirectional Cross-Attention Fusion."""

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


class HybridTransformerGRU(nn.Module):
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

        # Local Bidirectional GRU Stream (hidden_size=16 per direction -> 32)
        self.gru_stream = nn.GRU(
            input_size=d_model,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.gru_proj = nn.Linear(hidden_size * 2, d_model) if hidden_size * 2 != d_model else nn.Identity()
        self.norm_gru = nn.LayerNorm(d_model)

        # Bidirectional Cross-Attention Fusion
        self.cross_fusion = BidirectionalCrossAttentionFusion(
            d_model=d_model, num_heads=num_heads, dropout=dropout
        )

        self.heads = MultiTaskPredictionHeads(d_model=d_model, dropout=dropout)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_pe = self.pos_enc(self.input_proj(x))

        trans_feat = self.transformer_stream(x_pe)
        gru_out, _ = self.gru_stream(x_pe)
        gru_feat = self.norm_gru(x_pe + self.gru_proj(gru_out))

        fused = self.cross_fusion(trans_feat, gru_feat)
        return self.heads(fused)
