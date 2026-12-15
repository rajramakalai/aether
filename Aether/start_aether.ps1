# Aether Neuromorphic Voice Copilot Startup Script
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  Starting Aether - Neuromorphic Affective Copilot" -ForegroundColor Green
Write-Host "  Port: 5014 | Dual-Agent System 1 & 2 Reflex Pipeline" -ForegroundColor Yellow
Write-Host "========================================================" -ForegroundColor Cyan

Set-Location -Path $PSScriptRoot
if (Get-Command py -ErrorAction SilentlyContinue) {
    py -3.12 -m uvicorn server:app --host 127.0.0.1 --port 5014 --reload
} else {
    python -m uvicorn server:app --host 127.0.0.1 --port 5014 --reload
}
