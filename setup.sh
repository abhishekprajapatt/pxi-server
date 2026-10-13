#!/bin/bash
# PRAJAPATT AI - Linux/MacOS Installation Script
# One-click setup for Unix-like systems

set -e

echo ""
echo "========================================"
echo "PRAJAPATT AI - Linux/MacOS Installation"
echo "========================================"
echo ""

# Check if Python3 is installed
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3.9+ required but not found!"
    echo "Please install Python from: https://www.python.org/"
    exit 1
fi

echo "[1/3] Python found ✓"
python3 --version
echo ""

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "[2/3] Creating virtual environment..."
    python3 -m venv venv
else
    echo "[2/3] Virtual environment exists ✓"
fi
echo ""

# Activate and install
source venv/bin/activate

echo "[3/3] Installing dependencies..."
pip install --quiet --upgrade pip
pip install --quiet torch torchvision torchaudio
pip install --quiet -r requirements.txt

echo ""
echo "========================================"
echo "✅ Installation Complete!"
echo "========================================"
echo ""
echo "To use Prajapatt AI:"
echo "  1. Run: source venv/bin/activate"
echo "  2. Run: python -m app.main"
echo ""
echo "Or use training:"
echo "  python -m training.train"
echo ""
echo "✓ Dependencies installed"

# Show device info
echo ""
echo "Device Information:"
python3 -c "from app.src.utils.device import DeviceManager; import json; print(json.dumps(DeviceManager.get_device_info(), indent=2))"

echo ""
echo "✓ Setup complete!"
echo ""
echo "To get started:"
echo "  source venv/bin/activate"
echo "  python3 -m app.main --interactive"
