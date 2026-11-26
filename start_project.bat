@echo off
echo ============================================================
echo   Launching OPPORTUNITY++ Activity Recognition Studio
echo ============================================================
echo Starting Backend (FastAPI :8000) and Frontend (Vite :5173)...

start "OPPORTUNITY++ Backend (:8000)" cmd /k "%~dp0start_backend.bat"
timeout /t 3 /nobreak >nul
start "OPPORTUNITY++ Frontend (:5173)" cmd /k "%~dp0start_frontend.bat"

echo.
echo Both services are launching in separate terminal windows:
echo   - Frontend UI:   http://127.0.0.1:5173
echo   - Backend API:   http://127.0.0.1:8000
echo   - Swagger Docs:  http://127.0.0.1:8000/docs
echo.
