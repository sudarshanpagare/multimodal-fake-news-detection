# PowerShell Script to Launch React Vite Frontend
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Starting Multi-Modal Fake News Sentinel Frontend (UI)   " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

$WorkspaceRoot = $PSScriptRoot
$FrontendDir = Join-Path $WorkspaceRoot "frontend"

if (-not (Test-Path $FrontendDir)) {
    Write-Host "[ERROR] Frontend directory not found at $FrontendDir" -ForegroundColor Red
    exit 1
}

# 1. Check for Node.js installation
$NodeCmd = Get-Command node -ErrorAction SilentlyContinue
if (-not $NodeCmd) {
    Write-Host "`n[ERROR] Node.js is not installed or not found in system PATH." -ForegroundColor Red
    Write-Host "To fix this issue:" -ForegroundColor Yellow
    Write-Host "  1. Download and install Node.js (version 18 or newer) from https://nodejs.org/" -ForegroundColor Yellow
    Write-Host "  2. Restart your terminal after installing to update system PATH." -ForegroundColor Yellow
    exit 1
}

# 2. Check for npm installation
$NpmCmd = Get-Command npm -ErrorAction SilentlyContinue
if (-not $NpmCmd) {
    Write-Host "`n[ERROR] npm package manager is not installed or not found in system PATH." -ForegroundColor Red
    Write-Host "npm is bundled with Node.js. Please reinstall Node.js from https://nodejs.org/" -ForegroundColor Yellow
    exit 1
}

$NodeVersion = & node -v
$NpmVersion = & npm -v
Write-Host "Detected Node.js $NodeVersion and npm $NpmVersion." -ForegroundColor Gray

# 3. Check for frontend node_modules
$NodeModulesDir = Join-Path $FrontendDir "node_modules"
if (-not (Test-Path $NodeModulesDir)) {
    Write-Host "`n[WARNING] Frontend dependencies (node_modules) not found." -ForegroundColor Yellow
    Write-Host "Installing dependencies now via 'npm install'..." -ForegroundColor Cyan
    Set-Location $FrontendDir
    npm install
    if ($LASTEXITCODE -ne 0) {
        Write-Host "`n[ERROR] npm install failed with exit code $LASTEXITCODE." -ForegroundColor Red
        Write-Host "Please check your internet connection or run 'npm install' manually inside the frontend directory." -ForegroundColor Yellow
        exit $LASTEXITCODE
    }
    Write-Host "[OK] Dependencies installed successfully." -ForegroundColor Green
}

Set-Location $FrontendDir
Write-Host "Launching Vite development server on http://localhost:5173 ..." -ForegroundColor Green
npm run dev
