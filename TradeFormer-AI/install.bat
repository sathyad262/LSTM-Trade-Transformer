@echo off
setlocal EnableDelayedExpansion
title LSTM Trade Transformer — Windows Installer

echo ========================================================================
echo   LSTM Trade Transformer — Windows 11 Installation Script
echo ========================================================================

cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH. Install Python 3.10 or 3.11 first.
    pause
    exit /b 1
)

where npm >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Node.js / npm is not installed or not in PATH. Install Node.js 18+ first.
    pause
    exit /b 1
)

if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo [OK] Created .env from .env.example
)

echo.
echo [1/2] Installing Python backend dependencies...
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install Python dependencies.
    pause
    exit /b 1
)

echo.
echo [2/2] Installing React frontend dependencies...
pushd frontend
call npm install
if errorlevel 1 (
    popd
    echo [ERROR] Failed to install frontend npm dependencies.
    pause
    exit /b 1
)
popd

echo.
echo ========================================================================
echo   Installation Complete!
echo   Optional: run "python scripts\seed_and_train.py" to sync Binance data
echo             and pre-train models, then launch with "run.bat".
echo ========================================================================
pause
