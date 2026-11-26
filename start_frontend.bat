@echo off
setlocal enabledelayedexpansion
echo ============================================================
echo   OPPORTUNITY++ Activity Recognition Studio - Frontend
echo ============================================================

cd /d "%~dp0frontend" || (
    echo [ERROR] Could not navigate to frontend directory.
    pause
    exit /b 1
)

where node >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js is not installed or not in PATH.
    pause
    exit /b 1
)

if not exist ".env" (
    if exist ".env.example" (
        copy /Y ".env.example" ".env" >nul
        echo [INFO] Created frontend\.env from .env.example
    )
)

if not exist "node_modules" (
    echo [INFO] Installing frontend dependencies via npm install...
    call npm install || (
        echo [ERROR] npm install failed. Check network access and Node.js version.
        pause
        exit /b 1
    )
)

echo [INFO] Starting Vite dev server on http://127.0.0.1:5173 ...
call npm run dev -- --host 127.0.0.1 --port 5173
if errorlevel 1 (
    echo [ERROR] Frontend dev server exited with an error.
    pause
    exit /b 1
)
