"""MODEL C: Standalone Transformer Encoder Baseline."""

from __future__ import annotations

from typing import Dict
import torch
import torch.nn as nn

from app.models.layers import MultiTaskPredictionHeads, SinusoidalPositionalEncoding, TransformerStreamBlock


class StandaloneTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int = 32,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
        causal: bool = True,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model=d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerStreamBlock(d_model=d_model, num_heads=num_heads, dropout=dropout, causal=causal) for _ in range(num_layers)]
        )
        self.heads = MultiTaskPredictionHeads(d_model=d_model, dropout=dropout)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.pos_enc(self.input_proj(x))
        for block in self.blocks:
            h = block(h)
        return self.heads(h)
