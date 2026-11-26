@echo off
setlocal enabledelayedexpansion
echo ============================================================
echo   OPPORTUNITY++ Activity Recognition Studio - Backend
echo ============================================================

cd /d "%~dp0backend" || (
    echo [ERROR] Could not navigate to backend directory.
    pause
    exit /b 1
)

if not exist ".env" (
    if exist ".env.example" (
        copy /Y ".env.example" ".env" >nul
        echo [INFO] Created backend\.env from .env.example
    )
)

set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
    echo [INFO] Activated backend\.venv
) else (
    where python >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Python is not installed or not in PATH.
        pause
        exit /b 1
    )
    python -c "import fastapi, uvicorn, sklearn, pandas" >nul 2>&1
    if errorlevel 1 (
        echo [INFO] Creating virtual environment and installing backend dependencies...
        python -m venv .venv || (
            echo [ERROR] Failed to create Python virtual environment.
            pause
            exit /b 1
        )
        call ".venv\Scripts\activate.bat"
        pip install --upgrade pip
        pip install -r requirements.txt || (
            echo [ERROR] Failed to install backend requirements.
            pause
            exit /b 1
        )
    ) else (
        echo [INFO] Using system Python environment.
    )
)

echo [INFO] Starting FastAPI server on http://127.0.0.1:8000 ...
echo [INFO] Swagger API Docs: http://127.0.0.1:8000/docs
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
if errorlevel 1 (
    echo [ERROR] Backend server exited with an error.
    pause
    exit /b 1
)
