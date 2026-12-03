"""
End-to-end pipeline extracted from Proyecto_IA_III_Final (1).ipynb.

Implements:
  1. Multi-asset Yahoo Finance data extraction (BTC-USD + macro + crypto context)
  2. Technical indicators (SMA-200, EMA-9/200, VWAP, RSI-14, MACD, MFI-60, WaveTrend)
  3. Feature selection via XGBoost importance
  4. PACF-based context window autotuning (Box-Jenkins on squared log-returns)
  5. Baseline (LSTM, GRU, Transformer) & Parallel Hybrid LSTM/GRU-Transformer models
  6. Volatility-Adjusted Directional (DVA) & Dynamic VIX-Weighted Loss functions
  7. Chronological 70/15/15 benchmark (default) or Sliding Walk-Forward evaluation
"""

import argparse
import copy
import math
import os
import random
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import xgboost as xgb
import yfinance as yf
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from statsmodels.tsa.stattools import pacf
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# =====================================================================
# Feature Scaling Groups (from Cell 14)
# =====================================================================
MACRO_TICKERS = ["ETH-USD", "^GSPC", "^IXIC", "DX-Y.NYB", "^TNX", "^VIX", "GC=F", "CL=F"]

COLS_LOG_RETURN = [
    "Target_BTC", "Context_ETH", "Commodity_Gold",
    "Macro_SP500", "Macro_NASDAQ", "Macro_DXY",
    "SMA_200", "EMA_9", "EMA_200", "VWAP",
]
COLS_VOLUME = ["BTC_Volume"]
COLS_PCT_ROBUST = ["Commodity_Oil"]
COLS_DIFF_STD = ["Macro_US10Y"]
COLS_DIFF_ROBUST = ["Sentiment_VIX", "MACD_Line", "MACD_Hist"]
COLS_DIFF_MINMAX = ["RSI_14", "MFI_60", "WT1", "WT2"]

TIMEFRAME_PERIODS = {
    "1d": ("Daily", "max"),
    "1h": ("Hourly", "730d"),
    "15m": ("15_Min", "60d"),
}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =====================================================================
# Technical Indicators (pure pandas/numpy equivalents of pandas_ta)
# =====================================================================
def compute_sma(series: pd.Series, length: int) -> pd.Series:
    return series.rolling(window=length, min_periods=length).mean()


def compute_ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False, min_periods=length).mean()


def compute_vwap(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
    typical_price = (high + low + close) / 3.0
    tpv = typical_price * volume
    dates = pd.to_datetime(close.index).normalize()
    cum_tpv = tpv.groupby(dates).cumsum()
    cum_vol = volume.groupby(dates).cumsum().replace(0, np.nan)
    return (cum_tpv / cum_vol).fillna(typical_price)


def compute_rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = compute_ema(close, fast)
    ema_slow = compute_ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    macd_hist = macd_line - signal_line
    return macd_line, macd_hist


def compute_mfi(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, length: int = 60) -> pd.Series:
    tp = (high + low + close) / 3.0
    raw_mf = tp * volume
    tp_diff = tp.diff()
    pos_mf = raw_mf.where(tp_diff > 0, 0.0).rolling(window=length, min_periods=length).sum()
    neg_mf = raw_mf.where(tp_diff < 0, 0.0).rolling(window=length, min_periods=length).sum()
    mfr = pos_mf / neg_mf.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + mfr))


# =====================================================================
# 1. Data Extraction & Feature Engineering (Cell 7)
# =====================================================================
def fetch_dataset(interval: str, period: str, cache_dir: str = "data_cache", refresh: bool = False) -> pd.DataFrame:
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"btc_{interval}.csv")
    if os.path.exists(cache_path) and not refresh:
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        print(f"\n[Data] Loaded cached dataset from {cache_path} -> shape: {df.shape} ({df.index.min()} to {df.index.max()})")
        return df

    print(f"\n[Data] Downloading BTC-USD + {len(MACRO_TICKERS)} macro assets (interval={interval}, period={period})...")
    df_btc = yf.download("BTC-USD", period=period, interval=interval, progress=False, auto_adjust=False)
    if df_btc.empty:
        raise RuntimeError(f"Failed to download BTC-USD data (interval={interval}, period={period}). Check network connectivity.")
    if isinstance(df_btc.columns, pd.MultiIndex):
        df_btc.columns = df_btc.columns.get_level_values(0)
    df_btc = df_btc[["Open", "High", "Low", "Close", "Volume"]].copy()

    raw_macro = yf.download(MACRO_TICKERS, period=period, interval=interval, progress=False, auto_adjust=False)
    if raw_macro.empty:
        raise RuntimeError(f"Failed to download macro tickers (interval={interval}, period={period}). Check network connectivity.")
    if isinstance(raw_macro.columns, pd.MultiIndex):
        df_macro = raw_macro["Close"].copy()
    else:
        df_macro = raw_macro.copy()
    df_macro = df_macro.ffill()

    # Align timezone awareness before joining
    if df_btc.index.tz is not None and df_macro.index.tz is None:
        df_macro.index = df_macro.index.tz_localize(df_btc.index.tz)
    elif df_btc.index.tz is None and df_macro.index.tz is not None:
        df_macro.index = df_macro.index.tz_localize(None)

    df = df_btc.join(df_macro, how="left")
    df.ffill(inplace=True)
    df.rename(
        columns={
            "Close": "Target_BTC",
            "Volume": "BTC_Volume",
            "ETH-USD": "Context_ETH",
            "^GSPC": "Macro_SP500",
            "^IXIC": "Macro_NASDAQ",
            "DX-Y.NYB": "Macro_DXY",
            "^TNX": "Macro_US10Y",
            "^VIX": "Sentiment_VIX",
            "GC=F": "Commodity_Gold",
            "CL=F": "Commodity_Oil",
        },
        inplace=True,
    )

    # Technical indicators
    df["SMA_200"] = compute_sma(df["Target_BTC"], 200)
    df["EMA_9"] = compute_ema(df["Target_BTC"], 9)
    df["EMA_200"] = compute_ema(df["Target_BTC"], 200)
    df["VWAP"] = compute_vwap(df["High"], df["Low"], df["Target_BTC"], df["BTC_Volume"])
    df["RSI_14"] = compute_rsi(df["Target_BTC"], 14)
    df["MACD_Line"], df["MACD_Hist"] = compute_macd(df["Target_BTC"], 12, 26, 9)
    df["MFI_60"] = compute_mfi(df["High"], df["Low"], df["Target_BTC"], df["BTC_Volume"], 60)

    hlc3 = (df["High"] + df["Low"] + df["Target_BTC"]) / 3.0
    esa = compute_ema(hlc3, 9)
    d = compute_ema((hlc3 - esa).abs(), 9)
    ci = (hlc3 - esa) / (0.015 * d.replace(0, np.nan))
    df["WT1"] = compute_ema(ci, 12)
    df["WT2"] = compute_sma(df["WT1"], 3)

    df.drop(columns=["Open", "High", "Low"], inplace=True)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    ordered_cols = ["Target_BTC"] + [c for c in df.columns if c != "Target_BTC"]
    df = df[ordered_cols]
    df.to_csv(cache_path)
    print(f"  -> Final shape: {df.shape} ({df.index.min()} to {df.index.max()}), cached to {cache_path}")
    return df


# =====================================================================
# 2. XGBoost Feature Selection (Cell 21)
# =====================================================================
def select_features_xgboost(df_daily: pd.DataFrame, output_dir: str) -> list[str]:
    print("\n[Feature Selection] Running XGBoost feature importance on Daily BTC...")
    df_xgb = df_daily.copy()
    cols_pct_feat = [c for c in (COLS_LOG_RETURN + COLS_VOLUME + COLS_PCT_ROBUST) if c != "Target_BTC" and c in df_xgb.columns]
    cols_diff_all = [c for c in (COLS_DIFF_STD + COLS_DIFF_ROBUST + COLS_DIFF_MINMAX) if c in df_xgb.columns]

    df_xgb["Target_Return"] = np.log(df_xgb["Target_BTC"]).diff().shift(-1)
    for col in cols_pct_feat:
        df_xgb[col] = df_xgb[col].pct_change()
    for col in cols_diff_all:
        df_xgb[col] = df_xgb[col].diff()

    df_xgb.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_xgb.dropna(inplace=True)

    feature_cols = cols_pct_feat + cols_diff_all
    X_xgb = df_xgb[feature_cols]
    y_xgb = df_xgb["Target_Return"]

    model = xgb.XGBRegressor(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(X_xgb, y_xgb)

    importance_df = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=False)

    threshold = importance_df["Importance"].median()
    top_features = importance_df[importance_df["Importance"] >= threshold]["Feature"].tolist()
    if "Sentiment_VIX" in df_daily.columns and "Sentiment_VIX" not in top_features:
        top_features.append("Sentiment_VIX")

    print(f"  -> Selected {len(top_features)} features (median threshold={threshold:.4f}):")
    print(f"     {top_features}")

    # Save feature importance chart
    plt.figure(figsize=(10, 7))
    importance_df.sort_values("Importance").plot(x="Feature", y="Importance", kind="barh", legend=False, color="#1976D2")
    plt.axvline(threshold, color="red", linestyle="--", label=f"Median ({threshold:.4f})")
    plt.title("XGBoost Feature Importance (BTC Daily Log-Returns)")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "feature_importance.png"), dpi=150)
    plt.close()

    return top_features


# =====================================================================
# 3. PACF Context Window Autotuning (Cell 55)
# =====================================================================
def compute_pacf_seq_len(df: pd.DataFrame, label: str, max_seq: int = 60, min_seq: int = 14) -> int:
    prices = df["Target_BTC"].dropna()
    log_ret = np.log(prices / prices.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
    volatility = log_ret ** 2
    threshold = 1.96 / np.sqrt(len(volatility))
    nlags = min(max_seq, len(volatility) // 4)
    pacf_vals = pacf(volatility, nlags=nlags)
    sig_lags = np.where(np.abs(pacf_vals[1:]) > threshold)[0] + 1
    opt_seq = int(sig_lags[-1]) if len(sig_lags) > 0 else 30
    opt_seq = max(min_seq, min(opt_seq, max_seq))
    print(f"  [PACF {label}] Optimal context length (seq_len) = {opt_seq} (95% CI threshold={threshold:.4f})")
    return opt_seq


# =====================================================================
# 4. Data Preparation & Sequences (Cell 15)
# =====================================================================
def prepare_stationarized_data(df_source: pd.DataFrame, selected_features: list[str], label: str) -> dict:
    cols_to_keep = list(dict.fromkeys([c for c in selected_features if c in df_source.columns] + ["Target_BTC"]))
    dataset = df_source[cols_to_keep].copy()

    dataset["Target_Log_Return"] = np.log(dataset["Target_BTC"] / dataset["Target_BTC"].shift(1))
    dataset["Absolute_BTC"] = dataset["Target_BTC"]

    for col in COLS_LOG_RETURN + COLS_VOLUME:
        if col in dataset.columns:
            dataset[col] = np.log(dataset[col] / dataset[col].shift(1))
    for col in COLS_PCT_ROBUST:
        if col in dataset.columns:
            dataset[col] = dataset[col].pct_change()
    for col in COLS_DIFF_STD + COLS_DIFF_ROBUST + COLS_DIFF_MINMAX:
        if col in dataset.columns:
            dataset[col] = dataset[col].diff()

    dataset.replace([np.inf, -np.inf], np.nan, inplace=True)
    dataset.dropna(inplace=True)

    exclude = {"Target_BTC", "Target_Log_Return", "Absolute_BTC"}
    feature_cols = [c for c in dataset.columns if c not in exclude]

    print(f"  [Prep {label}] Cleaned rows={len(dataset)}, features={len(feature_cols)}")
    return {
        "dates": dataset.index,
        "features_raw": dataset[feature_cols].values.astype(np.float64),
        "target_raw": dataset["Target_Log_Return"].values.astype(np.float64),
        "precios_absolutos": dataset["Absolute_BTC"].values.astype(np.float64),
        "feature_cols": feature_cols,
    }


def create_sequences(features: np.ndarray, target: np.ndarray, seq_length: int, pred_length: int):
    X, y = [], []
    for i in range(len(features) - seq_length - pred_length + 1):
        X.append(features[i : i + seq_length])
        y.append(target[i + seq_length : i + seq_length + pred_length])
    return (
        torch.tensor(np.array(X), dtype=torch.float32),
        torch.tensor(np.array(y), dtype=torch.float32),
    )


def fit_and_transform_splits(train_F, train_T, other_splits, feature_cols):
    idx_std = [i for i, c in enumerate(feature_cols) if c in COLS_LOG_RETURN + COLS_VOLUME + COLS_DIFF_STD]
    idx_rob = [i for i, c in enumerate(feature_cols) if c in COLS_PCT_ROBUST + COLS_DIFF_ROBUST]
    idx_mm = [i for i in range(len(feature_cols)) if i not in idx_std + idx_rob]

    sc_std = StandardScaler()
    sc_rob = RobustScaler()
    sc_mm = MinMaxScaler(feature_range=(-1, 1))
    scaler_t = StandardScaler()

    train_F_sc = np.zeros_like(train_F)
    if idx_std:
        train_F_sc[:, idx_std] = sc_std.fit_transform(train_F[:, idx_std])
    if idx_rob:
        train_F_sc[:, idx_rob] = sc_rob.fit_transform(train_F[:, idx_rob])
    if idx_mm:
        train_F_sc[:, idx_mm] = sc_mm.fit_transform(train_F[:, idx_mm])
    train_T_sc = scaler_t.fit_transform(train_T.reshape(-1, 1)).flatten()

    transformed = []
    for F_split, T_split in other_splits:
        F_sc = np.zeros_like(F_split)
        if idx_std:
            F_sc[:, idx_std] = sc_std.transform(F_split[:, idx_std])
        if idx_rob:
            F_sc[:, idx_rob] = sc_rob.transform(F_split[:, idx_rob])
        if idx_mm:
            F_sc[:, idx_mm] = sc_mm.transform(F_split[:, idx_mm])
        T_sc = scaler_t.transform(T_split.reshape(-1, 1)).flatten() if T_split is not None else None
        transformed.append((F_sc, T_sc))

    return train_F_sc, train_T_sc, transformed, scaler_t


# =====================================================================
# 5. Model Architectures (Cells 17, 19, 23, 30)
# =====================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class Baseline_LSTM(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 32, pred_length: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, d_model, num_layers=2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(d_model * 2, pred_length)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class Baseline_GRU(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 32, pred_length: int = 1):
        super().__init__()
        self.gru = nn.GRU(input_dim, d_model, num_layers=2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(d_model * 2, pred_length)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


class Baseline_Transformer(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 32, pred_length: int = 1):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pe = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=2, batch_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.fc = nn.Linear(d_model, pred_length)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pe(self.proj(x))
        return self.fc(self.transformer(x)[:, -1, :])


class Hybrid_LSTM_Transformer(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 32, num_heads: int = 4, num_layers_lstm: int = 2, dropout: float = 0.2, pred_len: int = 1):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.input_dropout = nn.Dropout(dropout)

        self.self_attention = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True, dropout=dropout)
        self.norm_t = nn.LayerNorm(d_model)

        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=num_layers_lstm,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers_lstm > 1 else 0.0,
        )
        self.norm_l = nn.LayerNorm(d_model)

        self.cross_attn_T2L = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True, dropout=dropout)
        self.norm_T2L = nn.LayerNorm(d_model)

        self.cross_attn_L2T = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True, dropout=dropout)
        self.norm_L2T = nn.LayerNorm(d_model)

        self.fusion = nn.Linear(d_model * 2, d_model)
        self.norm_f = nn.LayerNorm(d_model)
        self.drop_f = nn.Dropout(dropout)
        self.output = nn.Linear(d_model, pred_len)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(src)
        x_pe = self.input_dropout(self.pos_encoder(x))

        t_out, _ = self.self_attention(x_pe, x_pe, x_pe)
        t_feat = self.norm_t(x_pe + t_out)

        l_out, _ = self.lstm(x_pe)
        l_feat = self.norm_l(x_pe + l_out)

        t2l, _ = self.cross_attn_T2L(query=l_feat, key=t_feat, value=t_feat)
        t2l = self.norm_T2L(l_feat + t2l)

        l2t, _ = self.cross_attn_L2T(query=t_feat, key=l_feat, value=l_feat)
        l2t = self.norm_L2T(t_feat + l2t)

        fused = torch.relu(self.fusion(torch.cat([t2l, l2t], dim=-1)))
        fused = self.norm_f(fused)
        return self.output(self.drop_f(fused[:, -1, :]))


class Hybrid_GRU_Transformer(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 32, num_heads: int = 4, num_layers_gru: int = 2, dropout: float = 0.2, pred_len: int = 1):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.input_dropout = nn.Dropout(dropout)

        self.self_attention = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True, dropout=dropout)
        self.norm_t = nn.LayerNorm(d_model)

        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=num_layers_gru,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers_gru > 1 else 0.0,
        )
        self.norm_g = nn.LayerNorm(d_model)

        self.cross_attn_T2G = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True, dropout=dropout)
        self.norm_T2G = nn.LayerNorm(d_model)

        self.cross_attn_G2T = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True, dropout=dropout)
        self.norm_G2T = nn.LayerNorm(d_model)

        self.fusion = nn.Linear(d_model * 2, d_model)
        self.norm_f = nn.LayerNorm(d_model)
        self.drop_f = nn.Dropout(dropout)
        self.output = nn.Linear(d_model, pred_len)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(src)
        x_pe = self.input_dropout(self.pos_encoder(x))

        t_out, _ = self.self_attention(x_pe, x_pe, x_pe)
        t_feat = self.norm_t(x_pe + t_out)

        g_out, _ = self.gru(x_pe)
        g_feat = self.norm_g(x_pe + g_out)

        t2g, _ = self.cross_attn_T2G(query=g_feat, key=t_feat, value=t_feat)
        t2g = self.norm_T2G(g_feat + t2g)

        g2t, _ = self.cross_attn_G2T(query=t_feat, key=g_feat, value=g_feat)
        g2t = self.norm_G2T(t_feat + g2t)

        fused = torch.relu(self.fusion(torch.cat([t2g, g2t], dim=-1)))
        fused = self.norm_f(fused)
        return self.output(self.drop_f(fused[:, -1, :]))


# =====================================================================
# 6. Loss Functions (Cells 33 & 53)
# =====================================================================
class VolatilityDirectionalLoss(nn.Module):
    def __init__(self, delta: float = 1.0, dir_weight: float = 1.5):
        super().__init__()
        self.huber = nn.HuberLoss(delta=delta)
        self.dir_weight = dir_weight

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor, x_input: torch.Tensor = None) -> torch.Tensor:
        y_pred = y_pred.view(y_pred.size(0), -1)
        y_true = y_true.view(y_true.size(0), -1)
        loss_mag = self.huber(y_pred, y_true)
        loss_dir = torch.relu(-(y_pred * torch.sign(y_true))).mean()
        return loss_mag + self.dir_weight * loss_dir


class DynamicVIXLoss(nn.Module):
    def __init__(self, vix_col_idx: int, base_lambda: float = 0.1, max_lambda: float = 1.5, delta: float = 1.0):
        super().__init__()
        self.huber = nn.HuberLoss(delta=delta)
        self.vix_col_idx = vix_col_idx
        self.base_lam = base_lambda
        self.max_lam = max_lambda

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor, x_input: torch.Tensor) -> torch.Tensor:
        y_pred = y_pred.view(y_pred.size(0), -1)
        y_true = y_true.view(y_true.size(0), -1)
        loss_mag = self.huber(y_pred, y_true)

        loss_dir_raw = torch.relu(-(y_pred * torch.sign(y_true)))
        vix_t = x_input[:, -1, self.vix_col_idx]
        vmin, vmax = vix_t.min(), vix_t.max()
        vix_norm = (vix_t - vmin) / (vmax - vmin + 1e-8)
        dyn_lam = (self.base_lam + vix_norm * (self.max_lam - self.base_lam)).view(-1, 1)

        loss_dir = (dyn_lam * loss_dir_raw).mean()
        return loss_mag + loss_dir


# =====================================================================
# 7. Metrics & Training Engines
# =====================================================================
def calc_metrics(y_real: np.ndarray, y_pred: np.ndarray, p_prev: np.ndarray = None) -> dict:
    y_real = np.asarray(y_real, dtype=np.float64).flatten()
    y_pred = np.asarray(y_pred, dtype=np.float64).flatten()

    mse = mean_squared_error(y_real, y_pred)
    mae = mean_absolute_error(y_real, y_pred)
    mape = float(np.mean(np.abs((y_real - y_pred) / np.where(y_real == 0, 1e-8, y_real))) * 100.0)

    if p_prev is not None:
        real_diff = y_real - p_prev
        pred_diff = y_pred - p_prev
    else:
        real_diff = np.diff(y_real)
        pred_diff = y_pred[1:] - y_real[:-1]
    mda = float(np.mean(np.sign(real_diff) == np.sign(pred_diff)) * 100.0)

    return {"RMSE": float(np.sqrt(mse)), "MAE": float(mae), "MAPE (%)": mape, "MDA (%)": mda}


def build_models(input_dim: int, pred_len: int) -> dict[str, nn.Module]:
    return {
        "LSTM Baseline": Baseline_LSTM(input_dim, d_model=32, pred_length=pred_len),
        "GRU Baseline": Baseline_GRU(input_dim, d_model=32, pred_length=pred_len),
        "Transformer Base": Baseline_Transformer(input_dim, d_model=32, pred_length=pred_len),
        "Hybrid LSTM (Ours)": Hybrid_LSTM_Transformer(input_dim, d_model=32, num_heads=4, num_layers_lstm=2, dropout=0.2, pred_len=pred_len),
        "Hybrid GRU (Ours)": Hybrid_GRU_Transformer(input_dim, d_model=32, num_heads=4, num_layers_gru=2, dropout=0.2, pred_len=pred_len),
    }


def run_chronological_benchmark(data_prep: dict, seq_len: int, epochs: int, patience: int, device: torch.device, label: str):
    """Chronological 70% Train / 15% Val (Early Stopping) / 15% Blind Test with Dynamic VIX Loss."""
    features_raw = data_prep["features_raw"]
    target_raw = data_prep["target_raw"]
    precios = data_prep["precios_absolutos"]
    cols = data_prep["feature_cols"]
    N = len(features_raw)

    n_train = int(N * 0.70)
    n_val = int(N * 0.85)

    train_F, train_T = features_raw[:n_train], target_raw[:n_train]
    val_F, val_T = features_raw[n_train - seq_len : n_val], target_raw[n_train - seq_len : n_val]
    test_F, test_T = features_raw[n_val - seq_len :], target_raw[n_val - seq_len :]

    train_F_sc, train_T_sc, [(val_F_sc, val_T_sc), (test_F_sc, test_T_sc)], scaler_t = fit_and_transform_splits(
        train_F, train_T, [(val_F, val_T), (test_F, test_T)], cols
    )

    X_tr, y_tr = create_sequences(train_F_sc, train_T_sc, seq_length=seq_len, pred_length=1)
    X_va, y_va = create_sequences(val_F_sc, val_T_sc, seq_length=seq_len, pred_length=1)
    X_te, y_te = create_sequences(test_F_sc, test_T_sc, seq_length=seq_len, pred_length=1)

    loader_tr = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)
    input_dim = X_tr.shape[2]

    if "Sentiment_VIX" in cols:
        vix_idx = cols.index("Sentiment_VIX")
        criterion = DynamicVIXLoss(vix_col_idx=vix_idx, base_lambda=0.1, max_lambda=1.5, delta=1.0)
        loss_name = "DynamicVIXLoss"
    else:
        criterion = VolatilityDirectionalLoss(delta=1.0, dir_weight=1.5)
        loss_name = "VolatilityDirectionalLoss"

    print(f"\n[{label}] Chronological 70/15/15 Split | seq_len={seq_len} | train={len(X_tr)}, val={len(X_va)}, test={len(X_te)} | loss={loss_name}")

    y_te_log_ret = scaler_t.inverse_transform(y_te.numpy()).flatten()
    p_prev = precios[n_val - 1 : n_val - 1 + len(y_te_log_ret)]
    true_usd = p_prev * np.exp(y_te_log_ret)

    results = []
    trajectories = {}

    for model_name, model in build_models(input_dim, pred_len=1).items():
        t0 = time.time()
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

        best_val_loss = float("inf")
        best_weights = copy.deepcopy(model.state_dict())
        wait = 0
        best_ep = 0

        X_va_d, y_va_d = X_va.to(device), y_va.to(device)
        for ep in range(1, epochs + 1):
            model.train()
            for xb, yb in loader_tr:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb, xb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            model.eval()
            with torch.no_grad():
                val_loss = criterion(model(X_va_d), y_va_d, X_va_d).item()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = copy.deepcopy(model.state_dict())
                wait = 0
                best_ep = ep
            else:
                wait += 1
                if wait >= patience:
                    break

        model.load_state_dict(best_weights)
        model.eval()
        with torch.no_grad():
            p_te_sc = model(X_te.to(device)).cpu().numpy()

        p_te_log_ret = scaler_t.inverse_transform(p_te_sc).flatten()
        pred_usd = p_prev * np.exp(p_te_log_ret)
        met = calc_metrics(true_usd, pred_usd, p_prev=p_prev)
        elapsed = time.time() - t0

        print(
            f"  {model_name:<20} | best_ep={best_ep:2d} | {elapsed:5.1f}s | "
            f"RMSE=${met['RMSE']:8,.2f} | MAE=${met['MAE']:8,.2f} | "
            f"MAPE={met['MAPE (%)']:5.2f}% | MDA={met['MDA (%)']:5.2f}%"
        )

        results.append({
            "Timeframe": label,
            "Model": model_name,
            "RMSE (USD)": met["RMSE"],
            "MAE (USD)": met["MAE"],
            "MAPE (%)": met["MAPE (%)"],
            "MDA (%)": met["MDA (%)"],
            "Best Epoch": best_ep,
            "Train Time (s)": round(elapsed, 1),
        })
        trajectories[model_name] = (true_usd, pred_usd)

    return results, trajectories


def run_walkforward_benchmark(data_prep: dict, seq_len: int, pred_len: int, warmup_size: int, device: torch.device, label: str):
    """Sliding Walk-Forward evaluation (from Cell 33 / Cell 55) with Dynamic VIX Loss."""
    features_raw = data_prep["features_raw"]
    target_raw = data_prep["target_raw"]
    precios = data_prep["precios_absolutos"]
    cols = data_prep["feature_cols"]
    N = len(features_raw)

    warmup_size = min(warmup_size, int(N * 0.65))
    input_dim = features_raw.shape[1]

    if "Sentiment_VIX" in cols:
        vix_idx = cols.index("Sentiment_VIX")
        criterion = DynamicVIXLoss(vix_col_idx=vix_idx, base_lambda=0.1, max_lambda=1.5, delta=1.0)
    else:
        criterion = VolatilityDirectionalLoss(delta=1.0, dir_weight=1.5)

    n_steps = len(range(warmup_size, N - pred_len + 1, pred_len))
    print(f"\n[{label}] Sliding Walk-Forward | seq_len={seq_len}, pred_len={pred_len}, warmup={warmup_size}, steps={n_steps}")

    results = []
    trajectories = {}

    for model_name, model in build_models(input_dim, pred_len=pred_len).items():
        t0 = time.time()
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

        all_reals, all_preds = [], []
        is_warmup = True

        for t in range(warmup_size, N - pred_len + 1, pred_len):
            train_F = features_raw[t - warmup_size : t]
            train_T = target_raw[t - warmup_size : t]
            test_F = features_raw[t - seq_len : t]

            train_F_sc, train_T_sc, [(test_F_sc, _)], scaler_t = fit_and_transform_splits(
                train_F, train_T, [(test_F, None)], cols
            )

            X_tr, y_tr = create_sequences(train_F_sc, train_T_sc, seq_length=seq_len, pred_length=pred_len)
            loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)

            ep_count = 15 if is_warmup else 2
            for _ in range(ep_count):
                model.train()
                for xb, yb in loader:
                    xb, yb = xb.to(device), yb.to(device)
                    optimizer.zero_grad()
                    loss = criterion(model(xb), yb, xb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

            model.eval()
            with torch.no_grad():
                x_infer = torch.tensor(test_F_sc, dtype=torch.float32).unsqueeze(0).to(device)
                p_sc = model(x_infer).cpu().numpy()[0]
                p_log_ret = scaler_t.inverse_transform(p_sc.reshape(-1, 1)).flatten()
                pred_usd = precios[t - 1] * np.exp(np.cumsum(p_log_ret))

            all_preds.extend(pred_usd)
            all_reals.extend(precios[t : t + pred_len])
            is_warmup = False

        met = calc_metrics(np.array(all_reals), np.array(all_preds))
        elapsed = time.time() - t0

        print(
            f"  {model_name:<20} | {elapsed:5.1f}s | "
            f"RMSE=${met['RMSE']:8,.2f} | MAE=${met['MAE']:8,.2f} | "
            f"MAPE={met['MAPE (%)']:5.2f}% | MDA={met['MDA (%)']:5.2f}%"
        )

        results.append({
            "Timeframe": label,
            "Model": model_name,
            "RMSE (USD)": met["RMSE"],
            "MAE (USD)": met["MAE"],
            "MAPE (%)": met["MAPE (%)"],
            "MDA (%)": met["MDA (%)"],
            "Train Time (s)": round(elapsed, 1),
        })
        trajectories[model_name] = (np.array(all_reals), np.array(all_preds))

    return results, trajectories


# =====================================================================
# 8. Visualization & Artifact Export
# =====================================================================
def save_plots(df_results: pd.DataFrame, all_trajectories: dict, output_dir: str) -> None:
    sns.set_theme(style="whitegrid")

    # 1. Summary Barplots (MDA & RMSE)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.barplot(data=df_results, x="Timeframe", y="MDA (%)", hue="Model", ax=axes[0], palette="viridis")
    axes[0].set_title("Mean Directional Accuracy (MDA %)", fontweight="bold")
    axes[0].axhline(50.0, color="red", linestyle="--", label="50% Random Walk")
    axes[0].set_ylim(max(35, df_results["MDA (%)"].min() - 5), df_results["MDA (%)"].max() + 5)
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="%.1f%%", padding=2, fontsize=9)

    sns.barplot(data=df_results, x="Timeframe", y="RMSE (USD)", hue="Model", ax=axes[1], palette="rocket")
    axes[1].set_title("Root Mean Squared Error (RMSE USD)", fontweight="bold")
    for c in axes[1].containers:
        axes[1].bar_label(c, fmt="$%.0f", padding=2, fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "benchmark_summary.png"), dpi=150)
    plt.close()

    # 2. Predicted vs Actual Price Trajectories (last 120 test candles)
    for label, model_trajs in all_trajectories.items():
        fig, axes = plt.subplots(len(model_trajs), 1, figsize=(14, 3.0 * len(model_trajs)), sharex=True)
        if len(model_trajs) == 1:
            axes = [axes]
        for ax, (model_name, (reals, preds)) in zip(axes, model_trajs.items()):
            window = min(120, len(reals))
            x_axis = np.arange(len(reals) - window, len(reals))
            ax.plot(x_axis, reals[-window:], color="black", linewidth=2.0, alpha=0.8, label="Actual BTC (USD)")
            color = "#D32F2F" if "Hybrid" in model_name else "#1976D2"
            ax.plot(x_axis, preds[-window:], color=color, linewidth=1.6, linestyle="--", label=f"Predicted ({model_name})")
            ax.set_ylabel("BTC (USD)")
            ax.set_title(f"{label} — {model_name} (Last {window} Test Candles)", fontweight="bold")
            ax.legend(loc="upper left")
            ax.grid(True, alpha=0.3)
        axes[-1].set_xlabel("Test Candle Index")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"predictions_{label.lower()}.png"), dpi=150)
        plt.close()


def main():
    parser = argparse.ArgumentParser(description="Hybrid LSTM/GRU-Transformer Crypto Forecasting Pipeline")
    parser.add_argument("--timeframes", nargs="+", default=["1d"], choices=["1d", "1h", "15m"], help="Timeframes to evaluate (default: 1d)")
    parser.add_argument("--mode", choices=["benchmark", "walkforward"], default="benchmark", help="Evaluation mode (default: benchmark)")
    parser.add_argument("--epochs", type=int, default=40, help="Max training epochs per model in benchmark mode (default: 40)")
    parser.add_argument("--patience", type=int, default=12, help="Early stopping patience (default: 12)")
    parser.add_argument("--pred-len", type=int, default=7, help="Prediction horizon for walkforward mode (default: 7)")
    parser.add_argument("--warmup", type=int, default=730, help="Warmup window size for walkforward mode (default: 730)")
    parser.add_argument("--output-dir", default="outputs", help="Directory for CSV & PNG outputs")
    parser.add_argument("--cache-dir", default="data_cache", help="Directory for cached Yahoo Finance CSV datasets")
    parser.add_argument("--refresh-data", action="store_true", help="Force re-download from Yahoo Finance")
    parser.add_argument("--download-only", action="store_true", help="Only download/cache Yahoo Finance datasets and exit")
    args = parser.parse_args()

    set_seed(42)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 72)
    print("  Hybrid LSTM/GRU-Transformer Cryptocurrency Forecasting Pipeline")
    print(f"  Device: {device} | Mode: {args.mode} | Timeframes: {args.timeframes}")
    print("=" * 72)

    # Always fetch Daily first for XGBoost feature selection (matches notebook Cell 21)
    datasets = {}
    df_daily = fetch_dataset("1d", "max", cache_dir=args.cache_dir, refresh=args.refresh_data)
    if "1d" in args.timeframes:
        datasets["1d"] = df_daily
    for tf in args.timeframes:
        if tf != "1d":
            _, period = TIMEFRAME_PERIODS[tf]
            datasets[tf] = fetch_dataset(tf, period, cache_dir=args.cache_dir, refresh=args.refresh_data)

    if args.download_only:
        print("\n[Done] Data download and caching complete.")
        return

    top_features = select_features_xgboost(df_daily, args.output_dir)

    all_results = []
    all_trajectories = {}

    for tf in args.timeframes:
        label, _ = TIMEFRAME_PERIODS[tf]
        df_raw = datasets[tf]
        seq_len = compute_pacf_seq_len(df_raw, label)
        data_prep = prepare_stationarized_data(df_raw, top_features, label)

        if args.mode == "benchmark":
            res, trajs = run_chronological_benchmark(
                data_prep, seq_len=seq_len, epochs=args.epochs, patience=args.patience, device=device, label=label
            )
        else:
            res, trajs = run_walkforward_benchmark(
                data_prep, seq_len=seq_len, pred_len=args.pred_len, warmup_size=args.warmup, device=device, label=label
            )

        all_results.extend(res)
        all_trajectories[label] = trajs

    df_results = pd.DataFrame(all_results).sort_values(by=["Timeframe", "MDA (%)"], ascending=[True, False])
    csv_path = os.path.join(args.output_dir, "benchmark_results.csv")
    df_results.to_csv(csv_path, index=False)
    save_plots(df_results, all_trajectories, args.output_dir)

    print("\n" + "=" * 72)
    print("  FINAL BENCHMARK RESULTS")
    print("=" * 72)
    print(df_results.to_string(index=False))
    print(f"\nSaved results to: {os.path.abspath(csv_path)}")
    print(f"Saved charts to:  {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
