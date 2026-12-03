"""Model registry and factory for all 6 TradeFormer AI architectures."""

from __future__ import annotations

from typing import Any, Dict, List
import torch.nn as nn

from app.models.gru import StandaloneGRU
from app.models.hybrid_gru import HybridTransformerGRU
from app.models.hybrid_lstm import HybridTransformerLSTM
from app.models.hybrid_three_stream import HybridThreeStream
from app.models.lstm import StandaloneLSTM
from app.models.transformer import StandaloneTransformer


MODEL_CATALOG: Dict[str, Dict[str, Any]] = {
    "lstm": {
        "key": "lstm",
        "code": "Model A",
        "name": "Standalone LSTM",
        "category": "Baseline",
        "description": "2-layer Bidirectional LSTM baseline with residual projection and multi-task heads.",
        "streams": ["BiLSTM"],
        "fusion": "None",
        "optional": False,
    },
    "gru": {
        "key": "gru",
        "code": "Model B",
        "name": "Standalone GRU",
        "category": "Baseline",
        "description": "2-layer Bidirectional GRU baseline capturing compact local transitions.",
        "streams": ["BiGRU"],
        "fusion": "None",
        "optional": False,
    },
    "transformer": {
        "key": "transformer",
        "code": "Model C",
        "name": "Standalone Transformer",
        "category": "Baseline",
        "description": "2-layer Causal Transformer Encoder with sinusoidal positional encoding.",
        "streams": ["Transformer Encoder"],
        "fusion": "None",
        "optional": False,
    },
    "hybrid_lstm": {
        "key": "hybrid_lstm",
        "code": "Model D",
        "name": "Hybrid Transformer-LSTM",
        "category": "Proposed Hybrid",
        "description": "Parallel Transformer Encoder & BiLSTM fused via Bidirectional Cross-Attention (T<->L).",
        "streams": ["Transformer Encoder", "BiLSTM"],
        "fusion": "Bidirectional Cross-Attention",
        "optional": False,
    },
    "hybrid_gru": {
        "key": "hybrid_gru",
        "code": "Model E",
        "name": "Hybrid Transformer-GRU",
        "category": "Proposed Hybrid",
        "description": "Parallel Transformer Encoder & BiGRU fused via Bidirectional Cross-Attention (T<->G).",
        "streams": ["Transformer Encoder", "BiGRU"],
        "fusion": "Bidirectional Cross-Attention",
        "optional": False,
    },
    "hybrid_three_stream": {
        "key": "hybrid_three_stream",
        "code": "Model F",
        "name": "Three-Stream Hybrid (Trans-LSTM-GRU)",
        "category": "Experimental Hybrid",
        "description": "Parallel Transformer + BiLSTM + BiGRU integrated through tri-modal cross-attention fusion.",
        "streams": ["Transformer Encoder", "BiLSTM", "BiGRU"],
        "fusion": "Tri-Modal Cross-Attention",
        "optional": True,
    },
}


def create_model(
    model_key: str,
    input_dim: int,
    d_model: int = 32,
    num_heads: int = 4,
    hidden_size: int = 16,
    dropout: float = 0.2,
) -> nn.Module:
    key = model_key.lower()
    if key == "lstm":
        return StandaloneLSTM(input_dim=input_dim, d_model=d_model, hidden_size=hidden_size, dropout=dropout)
    if key == "gru":
        return StandaloneGRU(input_dim=input_dim, d_model=d_model, hidden_size=hidden_size, dropout=dropout)
    if key == "transformer":
        return StandaloneTransformer(input_dim=input_dim, d_model=d_model, num_heads=num_heads, dropout=dropout)
    if key == "hybrid_lstm":
        return HybridTransformerLSTM(
            input_dim=input_dim, d_model=d_model, num_heads=num_heads, hidden_size=hidden_size, dropout=dropout
        )
    if key == "hybrid_gru":
        return HybridTransformerGRU(
            input_dim=input_dim, d_model=d_model, num_heads=num_heads, hidden_size=hidden_size, dropout=dropout
        )
    if key == "hybrid_three_stream":
        return HybridThreeStream(
            input_dim=input_dim, d_model=d_model, num_heads=num_heads, hidden_size=hidden_size, dropout=dropout
        )
    raise ValueError(f"Unknown model_key '{model_key}'. Supported: {list(MODEL_CATALOG.keys())}")


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def list_model_specs(sample_input_dim: int = 16) -> List[Dict[str, Any]]:
    specs = []
    for key, info in MODEL_CATALOG.items():
        m = create_model(key, input_dim=sample_input_dim)
        specs.append({**info, "parameter_count": count_parameters(m)})
    return specs
