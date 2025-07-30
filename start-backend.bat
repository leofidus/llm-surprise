@echo off
echo 🚀 Starting LLM Surprise UI Backend Server
echo ==========================================

cd backend

REM Check if Poetry is available
poetry --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Poetry not found. Installing dependencies with pip...
    pip install -r requirements.txt
    echo 🐍 Starting server with Python...
    python main.py
) else (
    echo ✅ Poetry found. Starting server...
    poetry run python main.py
)

pause