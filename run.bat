@echo off
echo ====================================================================
echo               CarPredict AI - Startup Assistant
echo ====================================================================
echo.
echo Launching services...
echo.

:: 1. Launch FastAPI backend
echo [1/3] Starting FastAPI python backend on port 8000...
start "CarPredict API Backend" cmd /k "title CarPredict Backend && echo Starting FastAPI Server... && echo. && .\venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000"

:: 2. Launch Vite React frontend
echo [2/3] Starting Vite React dev server on port 5173...
start "CarPredict React Frontend" cmd /k "title CarPredict Frontend && echo Starting Vite Dev Server... && echo. && cd frontend && npm run dev"

:: 3. Launch browser
echo [3/3] Waiting for servers to initialize...
timeout /t 3 /nobreak > NUL
echo Opening CarPredict AI dashboard in browser...
start http://localhost:5173

echo.
echo Services running in secondary windows. Close this terminal or those windows to exit.
echo ====================================================================
