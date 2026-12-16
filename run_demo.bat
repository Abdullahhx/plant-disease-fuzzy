@echo off
REM Starts the FastAPI backend (port 8000) and the React frontend (port 5173) in two windows.
REM Run from the repo root after setup (see README.md).
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [error] .venv not found. Create it first: py -3.13 -m venv .venv  then  .venv\Scripts\pip install -r requirements.txt
  exit /b 1
)
if not exist "models\mobilenetv2_plantvillage.keras" (
  echo [error] models\mobilenetv2_plantvillage.keras is missing. Copy it from the Kaggle output zip.
  exit /b 1
)
if not exist "frontend\node_modules" (
  echo Installing frontend packages...
  pushd frontend && call npm install && popd
)
if not exist "frontend\.env" copy "frontend\.env.example" "frontend\.env" >nul

start "Backend :8000" cmd /k ".venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000"
start "Frontend :5173" cmd /k "cd frontend && npm run dev"

echo Backend:  http://localhost:8000/docs   (model takes ~10 s to load)
echo Frontend: http://localhost:5173
timeout /t 8 >nul
start "" http://localhost:5173
