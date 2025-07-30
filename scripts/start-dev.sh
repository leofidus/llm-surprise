#!/bin/bash

# Development startup script for LLM Surprise UI

echo "🚀 Starting LLM Surprise UI Development Environment"
echo "================================================="

# Check if Python is installed
if ! command -v python &> /dev/null; then
    echo "❌ Python is not installed. Please install Python 3.8+ first."
    exit 1
fi

# Check if Poetry is installed
if ! command -v poetry &> /dev/null; then
    echo "❌ Poetry is not installed. Please install Poetry first:"
    echo "   curl -sSL https://install.python-poetry.org | python3 -"
    exit 1
fi

# Check if Node.js is installed
if ! command -v node &> /dev/null; then
    echo "❌ Node.js is not installed. Please install Node.js 16+ first."
    exit 1
fi

# Function to check if port is in use
check_port() {
    if lsof -i :$1 &> /dev/null; then
        echo "⚠️  Port $1 is already in use. Please stop the process using this port first."
        return 1
    fi
    return 0
}

# Check ports
check_port 8000 || exit 1
check_port 3000 || exit 1

echo "📦 Setting up backend..."
cd backend

# Install backend dependencies with Poetry
echo "Installing backend dependencies with Poetry..."
poetry install

# Start backend in background
echo "🐍 Starting FastAPI backend on http://127.0.0.1:8000"
poetry run python main.py &
BACKEND_PID=$!

# Wait for backend to start
echo "⏳ Waiting for backend to start..."
sleep 10

# Check if backend started successfully
if ! curl -s http://127.0.0.1:8000/health > /dev/null; then
    echo "❌ Backend failed to start. Check the logs above."
    kill $BACKEND_PID 2>/dev/null
    exit 1
fi

echo "✅ Backend started successfully!"

# Setup frontend
echo "📦 Setting up frontend..."
cd ../frontend

# Install frontend dependencies
echo "Installing frontend dependencies..."
npm install

# Start frontend
echo "⚛️  Starting React frontend on http://localhost:3000"
npm start &
FRONTEND_PID=$!

# Wait for user to stop
echo ""
echo "🎉 LLM Surprise UI is now running!"
echo "   Backend:  http://127.0.0.1:8000"
echo "   Frontend: http://localhost:3000"
echo ""
echo "Press Ctrl+C to stop both servers..."

# Handle cleanup on exit
cleanup() {
    echo ""
    echo "🛑 Stopping servers..."
    kill $BACKEND_PID 2>/dev/null
    kill $FRONTEND_PID 2>/dev/null
    echo "✅ Servers stopped"
    exit 0
}

trap cleanup INT TERM

# Wait for processes
wait