@echo off
title Aether tests
cd /d "%~dp0"
set PYTHON_EXE=%~dp0venv\Scripts\python.exe

echo [1/3] Unit and integration tests (tests\)...
"%PYTHON_EXE%" -m pytest tests -q
if %ERRORLEVEL% NEQ 0 (
    echo Tests failed with error code %ERRORLEVEL%
    pause
    exit /b %ERRORLEVEL%
)

echo [2/3] Reflex, suite bridge and Edge-TTS check...
"%PYTHON_EXE%" test_aether.py
if %ERRORLEVEL% NEQ 0 (
    echo test_aether.py failed with error code %ERRORLEVEL%
    pause
    exit /b %ERRORLEVEL%
)

echo [3/3] Actor cues and prosody...
"%PYTHON_EXE%" test_expressive_actor_prosody.py
if %ERRORLEVEL% NEQ 0 (
    echo test_expressive_actor_prosody.py failed with error code %ERRORLEVEL%
    pause
    exit /b %ERRORLEVEL%
)

echo All Aether tests passed.
pause
