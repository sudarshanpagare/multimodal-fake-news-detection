# PowerShell Script to Launch Both Backend and Frontend in separate windows
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Starting Sentinel AI Multi-Modal Application Suite      " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

$WorkspaceRoot = $PSScriptRoot

Write-Host "1. Spawning Backend Server Window..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $WorkspaceRoot "run_backend.ps1")

Start-Sleep -Seconds 3

Write-Host "2. Spawning Frontend Client Window..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $WorkspaceRoot "run_frontend.ps1")

Write-Host "Sentinel AI is now booting up!" -ForegroundColor Green
Write-Host "Backend API:  http://127.0.0.1:8000" -ForegroundColor Cyan
Write-Host "Frontend App: http://localhost:5173" -ForegroundColor Cyan
