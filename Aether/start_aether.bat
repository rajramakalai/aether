@echo off
title Aether Neuromorphic Affective Copilot (Port 5014)
echo =======================================================================
echo   🌌 AETHER: Autonomous Neuromorphic Affective Copilot
echo   Dual-Agent Architecture ^| System 1 Somatic Reflex ^| Jev-Gemma Brain
echo   Port: 5014 ^| Host: http://127.0.0.1:5014
echo =======================================================================

cd /d "%~dp0"

:: Prefer Python 3.12 with PyTorch CUDA and Uvicorn
set PYTHON_EXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe
if not exist "%PYTHON_EXE%" (
    where py >nul 2>nul
    if %ERRORLEVEL% EQU 0 (
        set PYTHON_EXE=py -3.12
    ) else (
        set PYTHON_EXE=python
    )
)

echo [1/2] Launching Aether Server using: %PYTHON_EXE%
echo [2/2] Opening browser at http://127.0.0.1:5014/ ...

:: Launch browser after 2 seconds
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:5014"

:: Run Uvicorn server
"%PYTHON_EXE%" -m uvicorn server:app --host 127.0.0.1 --port 5014 --reload

pause
