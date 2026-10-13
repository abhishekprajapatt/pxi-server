@echo off
REM PRAJAPATT AI - Windows Installation Script
REM One-click setup for Windows users

echo.
echo ========================================
echo PRAJAPATT AI - Windows Installation
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python 3.9+ required but not found!
    echo Please install from: https://www.python.org/
    echo (Make sure to check "Add Python to PATH")
    pause
    exit /b 1
)

echo [1/3] Python found ✓
python --version
echo.

REM Create virtual environment
if not exist "venv" (
    echo [2/3] Creating virtual environment...
    python -m venv venv
) else (
    echo [2/3] Virtual environment exists ✓
)
echo.

REM Activate venv and install requirements
echo [3/3] Installing dependencies...
call venv\Scripts\activate.bat
pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -q -r requirements.txt

echo.
echo ========================================
echo ✅ Installation Complete!
echo ========================================
echo.
echo To use Prajapatt AI:
echo   1. Run: venv\Scripts\activate
echo   2. Run: python -m app.main
echo.
echo Or use training:
echo   python -m training.train
echo.
pause
)

REM Activate virtual environment
call venv\Scripts\activate.bat
echo ✓ Virtual environment activated

REM Install dependencies
echo Installing dependencies...
pip install --upgrade pip
pip install -r requirements.txt
echo ✓ Dependencies installed

REM Show device info
echo.
echo Device Information:
python -c "from app.src.utils.device import DeviceManager; import json; print(json.dumps(DeviceManager.get_device_info(), indent=2))"

echo.
echo ✓ Setup complete!
echo.
echo To get started:
echo   venv\Scripts\activate.bat
echo   python -m app.main --interactive
