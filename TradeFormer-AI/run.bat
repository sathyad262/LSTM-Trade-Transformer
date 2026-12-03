@echo off
setlocal EnableDelayedExpansion
title LSTM Trade Transformer — Launcher

cd /d "%~dp0"
if not exist "logs" mkdir logs

echo ========================================================================
echo   LSTM Trade Transformer — Starting Backend (FastAPI) and Frontend (Vite)
echo ========================================================================

set "PYTHON_EXE=python"
if exist "C:\Users\Sathya D\AppData\Local\Programs\Python\Python310\python.exe" (
    set "PYTHON_EXE=C:\Users\Sathya D\AppData\Local\Programs\Python\Python310\python.exe"
)

where "%PYTHON_EXE%" >nul 2>nul
if errorlevel 1 (
    if not exist "%PYTHON_EXE%" (
        echo [ERROR] Python executable not found. Run install.bat or verify PATH.
        pause
        exit /b 1
    )
)

where npm >nul 2>nul
if errorlevel 1 (
    echo [ERROR] npm not found in PATH. Install Node.js 18+ first.
    pause
    exit /b 1
)

if not exist "frontend\node_modules" (
    echo [ERROR] frontend\node_modules missing. Please run install.bat first.
    pause
    exit /b 1
)

echo [1/2] Launching FastAPI Backend on http://127.0.0.1:8001 ...
echo       Log file: logs\backend.log
start "LSTM Trade Transformer Backend" cmd /c "cd /d "%~dp0backend" && "%PYTHON_EXE%" -m uvicorn app.main:app --host 127.0.0.1 --port 8001 > ..\logs\backend.log 2>&1"

timeout /t 3 /nobreak >nul

echo [2/2] Launching React Frontend on http://127.0.0.1:5173 ...
echo       Log file: logs\frontend.log
start "LSTM Trade Transformer Frontend" cmd /c "cd /d "%~dp0frontend" && npm run dev > ..\logs\frontend.log 2>&1"

echo.
echo ========================================================================
echo   LSTM Trade Transformer is running!
echo   - Dashboard UI : http://127.0.0.1:5173
echo   - API Docs     : http://127.0.0.1:8001/docs
echo   - Logs         : logs\backend.log  ^&  logs\frontend.log
echo ========================================================================
echo.
pause
