@echo off
REM Get the directory where this script is located
cd /d "%~dp0"

echo Starting Trading Bot Dashboard...
echo.

echo Starting FastAPI Backend...
start "Dashboard Backend" cmd /k "cd /d %~dp0backend && python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000"

timeout /t 3 /nobreak >nul

echo Starting React Frontend...
start "Dashboard Frontend" cmd /k "cd /d %~dp0frontend && npm run dev"

echo.
echo Dashboard started!
echo Backend: http://localhost:8000
echo Frontend: http://localhost:3000
echo.
echo Press any key to exit...
pause >nul

