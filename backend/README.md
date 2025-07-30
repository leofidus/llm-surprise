# LLM Surprise UI Backend

High-performance FastAPI backend for token surprise analysis with Poetry dependency management.

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Poetry (install from https://python-poetry.org/docs/#installation)
- CUDA 12.4 compatible GPU (optional, CPU fallback available)

### Installation

1. **Install Poetry** (if not already installed):
   ```bash
   # Windows (PowerShell)
   (Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | py -

   # Linux/Mac
   curl -sSL https://install.python-poetry.org | python3 -
   ```

2. **Install dependencies**:
   ```bash
   cd backend
   poetry install
   ```

   This will automatically:
   - Create a virtual environment
   - Install PyTorch with CUDA 12.4 support on Windows
   - Install all other dependencies with exact versions

3. **Start the server**:
   ```bash
   poetry run python main.py
   ```

   Or activate the virtual environment first:
   ```bash
   poetry shell
   python main.py
   ```

## 🔧 Development

### Running with Poetry
```bash
# Start the server
poetry run python main.py

# Run with uvicorn directly
poetry run uvicorn main:app --reload --host 127.0.0.1 --port 8000

# Run tests
poetry run pytest

# Format code
poetry run black .
poetry run isort .

# Type checking
poetry run mypy .

# Linting
poetry run flake8 .
```

### Virtual Environment Management
```bash
# Activate the virtual environment
poetry shell

# Show virtual environment info
poetry env info

# Show installed packages
poetry show

# Add new dependency
poetry add package-name

# Add development dependency
poetry add --group dev package-name

# Update dependencies
poetry update
```

## 🐍 Python Environment

Poetry automatically manages the virtual environment. The configuration ensures:

- **PyTorch CUDA 12.4**: Specifically configured for Windows CUDA 12.4 compatibility
- **Dependency Isolation**: All packages are pinned to compatible versions
- **Reproducible Builds**: `poetry.lock` ensures identical environments across deployments

### CUDA Configuration

The `pyproject.toml` includes a custom PyTorch source for CUDA 12.4:

```toml
[[tool.poetry.source]]
name = "pytorch-cuda124"
url = "https://download.pytorch.org/whl/cu124"
priority = "explicit"
```

This ensures PyTorch is installed with proper CUDA 12.4 support on Windows.

## 📁 Project Structure

```
backend/
├── pyproject.toml          # Poetry configuration
├── poetry.lock             # Locked dependencies
├── main.py                 # FastAPI application
├── models.py               # Pydantic models
├── analyzer_service.py     # Core analyzer service
├── .env.example           # Environment variables template
└── tests/                 # Test files (future)
```

## 🔧 Configuration

### Environment Variables
Copy `.env.example` to `.env` and configure:

```bash
# Server configuration
HOST=127.0.0.1
PORT=8000
DEBUG=true

# Model configuration
MODEL_NAME=Qwen/Qwen2.5-1.5B
USE_GPU=true

# CORS configuration
ALLOWED_ORIGINS=http://localhost:3000,http://127.0.0.1:3000

# Logging
LOG_LEVEL=INFO
```

## 🐳 Docker

The Docker configuration has been updated to work with Poetry:

```bash
# Build the Docker image
docker build -t llm-surprise-backend .

# Run with GPU support
docker run --gpus all -p 8000:8000 llm-surprise-backend
```

## 📊 Performance

### System Requirements
- **Minimum**: 4GB GPU VRAM (CUDA 12.4), 8GB system RAM
- **Recommended**: RTX 3060+ (CUDA 12.4), 16GB+ system RAM
- **CPU Fallback**: Works without GPU but ~10× slower

### Expected Performance
- **Analysis Time**: 72-82ms per sentence
- **Throughput**: 36+ tokens/second
- **Model Loading**: ~2-3 seconds (first run)
- **Memory Usage**: ~3GB GPU VRAM

## 🧪 Testing

```bash
# Run all tests
poetry run pytest

# Run with coverage
poetry run pytest --cov=. --cov-report=html

# Run specific test file
poetry run pytest tests/test_analyzer.py

# Run with verbose output
poetry run pytest -v
```

## 🔧 Code Quality

The project includes configured tools for code quality:

```bash
# Format code
poetry run black .

# Sort imports
poetry run isort .

# Type checking
poetry run mypy .

# Linting
poetry run flake8 .

# All quality checks at once
poetry run black . && poetry run isort . && poetry run mypy . && poetry run flake8 .
```

## 🚀 Production Deployment

### Using Poetry
```bash
# Install only production dependencies
poetry install --only=main

# Export requirements.txt if needed
poetry export -f requirements.txt --output requirements.txt --without-hashes
```

### Environment Setup
```bash
# Production environment variables
export HOST=0.0.0.0
export PORT=8000
export USE_GPU=true
export DEBUG=false

# Start with production settings
poetry run uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

## 🔍 Troubleshooting

### CUDA Issues
```bash
# Check CUDA version
nvidia-smi

# Verify PyTorch CUDA
poetry run python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Version: {torch.version.cuda}')"

# Reinstall PyTorch with correct CUDA version
poetry remove torch
poetry add --source pytorch-cuda124 torch
```

### Memory Issues
```bash
# Monitor GPU memory
poetry run python -c "import torch; print(f'GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB')"
```

### Dependency Issues
```bash
# Clear Poetry cache
poetry cache clear --all pypi

# Rebuild lock file
rm poetry.lock
poetry install
```