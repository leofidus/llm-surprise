@echo off
echo 🚀 Installing PyTorch with CUDA 12.4 support using Poetry
echo ========================================================

REM Check if Poetry is installed
poetry --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Poetry is not installed. Please install Poetry first:
    echo    ^(Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing^).Content ^| py -
    exit /b 1
)

echo ⚡ Checking current PyTorch installation...
poetry run python -c "import torch; print(f'Current PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')" 2>nul

echo.
echo 🔧 Installing PyTorch with CUDA 12.4 support...
poetry add --source pytorch-cuda124 "torch>=2.1.0"

echo.
echo ✅ Verifying installation...
poetry run python -c "import torch; print(f'✅ PyTorch version: {torch.__version__}'); print(f'✅ CUDA available: {torch.cuda.is_available()}'); print(f'✅ CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"CPU only\"}')"

if errorlevel 1 (
    echo ❌ Installation verification failed
    exit /b 1
)

echo.
echo 🎉 PyTorch with CUDA 12.4 installed successfully!
echo.
echo 💡 To test GPU functionality, run:
echo    poetry run python -c "import torch; print(f'GPU count: {torch.cuda.device_count()}'); print(f'GPU name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

pause