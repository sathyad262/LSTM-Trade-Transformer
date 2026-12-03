"""Unit tests for all 6 models, Bidirectional Cross-Attention, DVA Loss, training, and walk-forward."""

import pandas as pd
import pytest
import torch

from app.data.binance_client import BinanceDataClient
from app.losses.dva_loss import DirectionalVolatilityAdjustedLoss, MultiTaskDVALoss
from app.models.factory import MODEL_CATALOG, create_model
from app.models.layers import BidirectionalCrossAttentionFusion, TriStreamCrossAttentionFusion
from app.training.trainer import TrainingConfig, train_and_evaluate_model
from app.training.walk_forward import run_expanding_walk_forward


@pytest.mark.parametrize("model_key", list(MODEL_CATALOG.keys()))
def test_all_six_models_forward_and_backward_shapes(model_key):
    batch, seq_len, input_dim = 8, 30, 14
    model = create_model(model_key=model_key, input_dim=input_dim, d_model=32, num_heads=4, hidden_size=16)
    x = torch.randn(batch, seq_len, input_dim)
    out = model(x)

    assert out["price_return"].shape == (batch,)
    assert out["regime_logits"].shape == (batch, 3)
    assert out["vol_logits"].shape == (batch, 3)
    assert out["vol_cont"].shape == (batch,)
    assert out["risk_score"].shape == (batch,)
    assert (out["risk_score"] >= 0.0).all() and (out["risk_score"] <= 1.0).all()

    loss_fn = MultiTaskDVALoss()
    targets = {
        "y_return": torch.randn(batch),
        "y_regime": torch.randint(0, 3, (batch,)),
        "y_vol_class": torch.randint(0, 3, (batch,)),
        "y_vol_cont": torch.rand(batch) * 0.03,
        "y_risk": torch.rand(batch),
        "vol_proxy": torch.rand(batch),
    }
    loss, parts = loss_fn(out, targets)
    assert torch.isfinite(loss)
    assert parts["total"] > 0
    loss.backward()


def test_cross_attention_dimension_and_gradient_flow():
    fusion = BidirectionalCrossAttentionFusion(d_model=32, num_heads=4, dropout=0.1)
    t_feat = torch.randn(4, 24, 32, requires_grad=True)
    r_feat = torch.randn(4, 24, 32, requires_grad=True)
    fused = fusion(t_feat, r_feat)
    assert fused.shape == (4, 24, 32)
    fused.sum().backward()
    assert t_feat.grad is not None and r_feat.grad is not None

    tri = TriStreamCrossAttentionFusion(d_model=32, num_heads=4, dropout=0.1)
    a, b, c = [torch.randn(4, 24, 32, requires_grad=True) for _ in range(3)]
    out_tri = tri(a, b, c)
    assert out_tri.shape == (4, 24, 32)
    out_tri.sum().backward()
    assert a.grad is not None and b.grad is not None and c.grad is not None


def test_dva_loss_penalizes_wrong_direction_more_under_high_volatility():
    dva = DirectionalVolatilityAdjustedLoss(delta=1.0, lambda_base=0.1, lambda_max=1.5)
    y_true = torch.tensor([0.5, -0.5])
    y_right = torch.tensor([0.5, -0.5])
    y_wrong = torch.tensor([-0.5, 0.5])

    loss_right = dva(y_right, y_true, torch.tensor([0.9, 0.9]))
    loss_wrong_low_vol = dva(y_wrong, y_true, torch.tensor([0.1, 0.1]))
    loss_wrong_high_vol = dva(y_wrong, y_true, torch.tensor([0.95, 0.95]))

    assert loss_right < loss_wrong_low_vol < loss_wrong_high_vol


def test_end_to_end_training_and_walk_forward():
    raw = pd.DataFrame(BinanceDataClient._generate_labelled_sample_data("BTCUSDT", "1h", count=520))
    cfg = TrainingConfig(
        symbol="BTCUSDT",
        timeframe="1h",
        model_key="hybrid_lstm",
        epochs=4,
        patience=3,
        batch_size=32,
        lookback=24,
        use_pacf_lookback=True,
    )
    res = train_and_evaluate_model(raw, cfg)
    assert res["epochs_trained"] >= 1
    assert "mda" in res["metrics"]["test"]
    assert "regime_accuracy" in res["metrics"]["test"]

    wf = run_expanding_walk_forward(raw, cfg, n_folds=2, fold_epochs=3)
    assert wf["n_folds"] == 2
    assert "mean_mda" in wf["aggregate"]
