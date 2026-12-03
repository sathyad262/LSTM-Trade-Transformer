"""Application configuration, directory paths, and hardware auto-detection."""

import os
from pathlib import Path
import torch
from dotenv import load_dotenv

# Resolve paths relative to TradeFormer-AI/
APP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = APP_DIR.parent
ROOT_DIR = BACKEND_DIR.parent

load_dotenv(ROOT_DIR / ".env")

DATA_DIR = ROOT_DIR / "data"
HISTORICAL_DIR = DATA_DIR / "historical"
PROCESSED_DIR = DATA_DIR / "processed"
DATABASE_DIR = DATA_DIR / "database"
SAVED_MODELS_DIR = BACKEND_DIR / "saved_models"
MULTI_HORIZON_MODELS_DIR = SAVED_MODELS_DIR / "multi_horizon"
MODELS_REGISTRY_DIR = ROOT_DIR / "models" / "registry"
BINANCE_VISION_DIR = HISTORICAL_DIR / "binance_vision"

for _d in (
    HISTORICAL_DIR,
    PROCESSED_DIR,
    DATABASE_DIR,
    SAVED_MODELS_DIR,
    MULTI_HORIZON_MODELS_DIR,
    MODELS_REGISTRY_DIR,
    BINANCE_VISION_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

DATABASE_PATH = Path(os.getenv("DATABASE_PATH", str(DATABASE_DIR / "tradeformer.db")))
if not DATABASE_PATH.is_absolute():
    DATABASE_PATH = ROOT_DIR / DATABASE_PATH
DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

BINANCE_REST_BASE_URL = os.getenv("BINANCE_REST_BASE_URL", "https://api.binance.com").rstrip("/")
BINANCE_FALLBACK_REST_URL = os.getenv("BINANCE_FALLBACK_REST_URL", "https://data-api.binance.vision").rstrip("/")
BINANCE_WS_BASE_URL = os.getenv("BINANCE_WS_BASE_URL", "wss://stream.binance.com:9443/ws").rstrip("/")

SUPPORTED_SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"]
TRAINING_ASSETS = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]
SUPPORTED_TIMEFRAMES = ["15m", "1h", "4h", "1d"]
ALL_SUPPORTED_TIMEFRAMES = ["1m", "15m", "1h", "4h", "1d"]

TIMEFRAME_MS = {
    "1m": 60 * 1000,
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
}

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]

RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
DEFAULT_LOOKBACK = int(os.getenv("DEFAULT_LOOKBACK", "60"))
DEFAULT_BATCH_SIZE = int(os.getenv("DEFAULT_BATCH_SIZE", "32"))
DEFAULT_EPOCHS = int(os.getenv("DEFAULT_EPOCHS", "50"))


def get_device() -> torch.device:
    """Select CUDA if available and functional (e.g. RTX 2050), else fallback to CPU."""
    pref = os.getenv("PREFERRED_DEVICE", "auto").lower()
    if pref == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        try:
            _ = torch.zeros(1, device="cuda")
            return torch.device("cuda")
        except Exception:
            return torch.device("cpu")
    return torch.device("cpu")
