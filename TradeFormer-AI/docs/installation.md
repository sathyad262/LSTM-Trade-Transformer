# Windows 11 Installation & Setup Guide

## Hardware Requirements
- **OS:** Windows 11 (64-bit)
- **CPU:** Intel Core i5 (or equivalent)
- **RAM:** 8 GB minimum
- **GPU:** NVIDIA RTX 2050 (4 GB VRAM) optional — automatic CUDA detection with seamless CPU fallback
- **Software:** Python 3.10 or 3.11, Node.js 18+

## Step 1: Clone / Navigate to Project
```powershell
cd TradeFormer-AI
copy .env.example .env
```

## Step 2: Install Dependencies
Run the included installer:
```bat
install.bat
```
Or install manually:
```powershell
python -m pip install -r backend\requirements.txt
cd frontend
npm install
cd ..
```

### Optional: Enable CUDA on RTX 2050
If your PyTorch build is CPU-only and you have NVIDIA drivers installed:
```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## Step 3: Download Historical Binance Data & Train Initial Models
```powershell
python scripts\seed_and_train.py
```
This downloads historical spot candles for BTCUSDT, ETHUSDT, and SOLUSDT into `data/database/tradeformer.db` and trains the baseline and hybrid models on BTCUSDT (1h).

## Step 4: Launch LSTM Trade Transformer
Double-click `run.bat` or run:
```bat
run.bat
```
- Frontend Dashboard: `http://127.0.0.1:5173`
- Backend Swagger Docs: `http://127.0.0.1:8000/docs`
- Separate logs are saved to `logs\backend.log` and `logs\frontend.log`.

## Step 5: Run Verification Tests
```powershell
cd backend
python -m pytest -v
```
