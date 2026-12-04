# PowerShell Script to Execute Verification & ML Regression Tests
$ErrorActionPreference = "Stop"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Running Sentinel AI Multi-Agent & ML Regression Tests   " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

$WorkspaceRoot = $PSScriptRoot
Set-Location $WorkspaceRoot
$PythonExe = Join-Path $WorkspaceRoot "venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Host "[ERROR] Python virtual environment not found at $PythonExe" -ForegroundColor Red
    exit 1
}

$AllPassed = $true

# Step 1: ML Pipeline Regression Tests
Write-Host "1. Testing ML Pipeline Label-Independence Regression..." -ForegroundColor Yellow
& $PythonExe tests\test_ml_pipeline.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "[FAIL] ML Pipeline regression test failed with exit code $LASTEXITCODE." -ForegroundColor Red
    $AllPassed = $false
    exit $LASTEXITCODE
} else {
    Write-Host "[PASS] ML Pipeline regression tests passed." -ForegroundColor Green
}

# Step 2: Multi-Agent Orchestrator Pipeline
Write-Host "`n2. Testing Multi-Agent Orchestrator Pipeline..." -ForegroundColor Yellow
& $PythonExe -c "
from backend.services.orchestrator import BlackboardOrchestrator
orch = BlackboardOrchestrator()
res = orch.run_analysis(
    headline='NASA confirms 15 days of total darkness in November 2026',
    article='Rumors claim planetary blackout for 15 days.',
    language='en'
)
v = res['verdict']
num_agents = len(res['agent_results'])
print('Verdict:', v, '| Confidence:', res['confidence'], '| Agents:', num_agents)
assert v == 'FAKE', f'Expected FAKE, got {v}'
assert num_agents >= 7, f'Expected at least 7 agent results, got {num_agents}'
print('[PASS] Orchestrator end-to-end verification succeeded!')
"
if ($LASTEXITCODE -ne 0) {
    Write-Host "[FAIL] Multi-Agent Orchestrator pipeline test failed with exit code $LASTEXITCODE." -ForegroundColor Red
    $AllPassed = $false
    exit $LASTEXITCODE
} else {
    Write-Host "[PASS] Multi-Agent Orchestrator pipeline tests passed." -ForegroundColor Green
}

# Step 3: Dataset Integrity Check
Write-Host "`n3. Checking Dataset Integrity & Splits..." -ForegroundColor Yellow
& $PythonExe -c "
import json
from pathlib import Path
manifest_path = Path('datasets/processed/dataset_index.json')
assert manifest_path.exists(), 'dataset_index.json missing!'
with open(manifest_path, 'r', encoding='utf-8') as f:
    manifest = json.load(f)
tr_cnt = manifest['splits']['train']['samples']
va_cnt = manifest['splits']['val']['samples']
te_cnt = manifest['splits']['test']['samples']
dups = manifest['cross_split_overlap']['total_duplicate_ids']
excl = manifest['exclusions']['total_excluded']
assert tr_cnt == 10269, f'Unexpected train count: {tr_cnt}'
assert va_cnt == 1284, f'Unexpected val count: {va_cnt}'
assert te_cnt == 1283, f'Unexpected test count: {te_cnt}'
assert dups == 0, f'Duplicate IDs detected across splits: {dups}'
assert excl == 0, f'Unexpected exclusions recorded: {excl}'
print(f'[PASS] Verified all 12,836 LIAR records intact with 0 exclusions across official splits.')
"
if ($LASTEXITCODE -ne 0) {
    Write-Host "[FAIL] Dataset integrity check failed with exit code $LASTEXITCODE." -ForegroundColor Red
    $AllPassed = $false
    exit $LASTEXITCODE
} else {
    Write-Host "[PASS] Dataset integrity verification passed." -ForegroundColor Green
}

if ($AllPassed) {
    Write-Host "`n==========================================================" -ForegroundColor Green
    Write-Host "  All verification checks passed successfully!            " -ForegroundColor Green
    Write-Host "==========================================================" -ForegroundColor Green
    exit 0
} else {
    Write-Host "`n[ERROR] One or more verification checks failed." -ForegroundColor Red
    exit 1
}
