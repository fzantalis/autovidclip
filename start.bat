@echo off
setlocal
title AutoVidClip
cd /d "%~dp0"

echo ============================================
echo   AutoVidClip Local Launcher
echo ============================================
echo.

echo [1/4] Checking Python...
set "PY_CMD="
where python >nul 2>nul
if not errorlevel 1 (
    python --version >nul 2>nul
    if not errorlevel 1 set "PY_CMD=python"
)
if not defined PY_CMD (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 --version >nul 2>nul
        if not errorlevel 1 set "PY_CMD=py -3"
    )
)
if not defined PY_CMD (
    echo ERROR: Python 3.10+ was not found on this machine.
    echo Download it from: https://www.python.org/downloads/
    echo Check "Add python.exe to PATH" during installation.
    goto :fail
)
%PY_CMD% --version

echo.
echo [2/4] Checking virtual environment...
if exist ".venv\Scripts\python.exe" goto :check_deps
echo Creating .venv ...
%PY_CMD% -m venv .venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment.
    goto :fail
)

:check_deps
echo.
echo [3/4] Checking dependencies...
if exist ".venv\.installed" (
    echo Dependencies already installed.
    goto :run_app
)
echo First-time setup: installing packages. This can take 2 to 5 minutes.
".venv\Scripts\python.exe" -m pip install --upgrade pip
where nvidia-smi >nul 2>nul
if errorlevel 1 goto :install_reqs
echo NVIDIA GPU detected. Installing PyTorch with CUDA support...
".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
    echo Note: CUDA PyTorch wheel unavailable for this Python version. Falling back to default PyTorch.
)

:install_reqs
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Dependency installation failed.
    goto :fail
)
echo ok > ".venv\.installed"

:run_app
echo.
echo [4/4] Starting AutoVidClip server at http://127.0.0.1:8000
echo Your browser will open automatically once the model finishes loading.
echo Keep this window open while using the app. Press Ctrl+C to stop.
echo.
".venv\Scripts\python.exe" app.py --open
if errorlevel 1 goto :fail
goto :end

:fail
echo.
echo AutoVidClip stopped with an error. See the messages above.

:end
echo.
pause
