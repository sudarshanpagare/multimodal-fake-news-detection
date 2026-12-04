# PowerShell Script to Launch FastAPI Backend
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Starting Multi-Modal Fake News Sentinel Backend (API)   " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

$WorkspaceRoot = $PSScriptRoot
Set-Location $WorkspaceRoot

$PythonExe = Join-Path $WorkspaceRoot "venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Host "[ERROR] Virtual environment python not found at $PythonExe" -ForegroundColor Red
    exit 1
}

Write-Host "Initializing SQLite database and starting Uvicorn server on http://127.0.0.1:8000 ..." -ForegroundColor Green
& $PythonExe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
