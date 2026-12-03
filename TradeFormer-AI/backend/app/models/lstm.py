"""MODEL A: Standalone Bidirectional LSTM Baseline."""

from __future__ import annotations

from typing import Dict
import torch
import torch.nn as nn

from app.models.layers import MultiTaskPredictionHeads


class StandaloneLSTM(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int = 32,
        hidden_size: int = 16,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_proj = nn.Linear(hidden_size * 2, d_model) if hidden_size * 2 != d_model else nn.Identity()
        self.norm = nn.LayerNorm(d_model)
        self.heads = MultiTaskPredictionHeads(d_model=d_model, dropout=dropout)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        proj = self.input_proj(x)
        seq_out, _ = self.lstm(proj)
        seq_out = self.norm(proj + self.out_proj(seq_out))
        return self.heads(seq_out)
