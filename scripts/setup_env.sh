#!/bin/bash

echo "🐍 Python Environment Setup Script"
echo "=================================="
if ! command -v python3 &> /dev/null; then
    echo "❌ Error: python3 could not be found. Please install it first."
    exit 1
fi

VENV_DIR="venv"
if [ -d "$VENV_DIR" ]; then
    echo "🗑️  Removing existing virtual environment..."
    rm -rf "$VENV_DIR"
fi

echo "✨ Creating new virtual environment..."
python3 -m venv "$VENV_DIR"

echo "📦 Activating environment and installing dependencies..."

"$VENV_DIR/bin/pip" install pandas numpy scikit-learn joblib

echo "=================================="
echo "✅ Setup complete! To activate the environment, run:"
echo "source $VENV_DIR/bin/activate"
