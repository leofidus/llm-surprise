@echo off
setlocal

echo 🚀 Starting LLM Surprise UI Development Environment
echo =================================================

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python is not installed. Please install Python 3.8+ first.
    exit /b 1
)

REM Check if Poetry is installed
poetry --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Poetry is not installed. Please install Poetry first:
    echo    ^(Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing^).Content ^| py -
    exit /b 1
)

REM Check if Node.js is installed
node --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Node.js is not installed. Please install Node.js 16+ first.
    exit /b 1
)

REM Check if ports are available
netstat -an | find "8000" >nul
if not errorlevel 1 (
    echo ⚠️  Port 8000 is already in use. Please stop the process using this port first.
    exit /b 1
)

netstat -an | find "3000" >nul
if not errorlevel 1 (
    echo ⚠️  Port 3000 is already in use. Please stop the process using this port first.
    exit /b 1
)

echo 📦 Setting up backend...
cd backend

REM Install backend dependencies with Poetry
echo Installing backend dependencies with Poetry...
poetry install

REM Start backend in background
echo 🐍 Starting FastAPI backend on http://127.0.0.1:8000
start /b poetry run python main.py

REM Wait for backend to start
echo ⏳ Waiting for backend to start...
timeout /t 10 /nobreak >nul

REM Check if backend started successfully
curl -s http://127.0.0.1:8000/health >nul 2>&1
if errorlevel 1 (
    echo ❌ Backend may have failed to start. Check if the server is running manually.
)

echo ✅ Backend startup initiated!

REM Setup frontend
echo 📦 Setting up frontend...
cd ..\frontend

REM Install frontend dependencies
echo Installing frontend dependencies...
call npm install

REM Start frontend
echo ⚛️  Starting React frontend on http://localhost:3000
start /b npm start

echo.
echo 🎉 LLM Surprise UI is now starting!
echo    Backend:  http://127.0.0.1:8000
echo    Frontend: http://localhost:3000
echo.
echo Both servers are starting in the background.
echo Check your browser for the frontend, and monitor console for any errors.
echo.
echo To stop the servers, close this window or manually stop the processes.

pause