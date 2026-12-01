@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python is not installed or not in PATH.
    echo Install Python 3.10+ from https://www.python.org/downloads/
    echo Make sure "Add python.exe to PATH" is checked during setup.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo Failed to create virtual environment.
        pause
        exit /b 1
    )
)

if not exist ".venv\.installed" (
    echo Installing dependencies (first run takes a few minutes)...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    where nvidia-smi >nul 2>nul
    if not errorlevel 1 (
        echo NVIDIA GPU detected. Installing PyTorch with CUDA support...
        ".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
    )
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Dependency installation failed.
        pause
        exit /b 1
    )
    echo ok > ".venv\.installed"
)

echo.
echo Starting AutoVidClip at http://127.0.0.1:8000
echo First launch downloads the local Laya model (~800 MB) once.
echo Close this window to stop the server.
echo.

start "" cmd /c "timeout /t 4 /nobreak >nul && start http://127.0.0.1:8000"
".venv\Scripts\python.exe" app.py
pause
