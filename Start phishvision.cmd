@echo off
setlocal
cd /d "%~dp0"
set "DEMO_URL=http://127.0.0.1:8766"
powershell.exe -NoProfile -Command "try { $spec = Invoke-RestMethod '%DEMO_URL%/openapi.json' -TimeoutSec 2 -ErrorAction Stop; if ($spec.info.title -eq 'PhishVision AI URL Demo') { exit 0 } } catch {} ; exit 1" >nul 2>&1
if not errorlevel 1 (
    start "" "%DEMO_URL%"
    exit /b 0
)
set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=%~dp0..\.venv-cuda\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo Python environment not found: %PYTHON%
    pause
    exit /b 1
)
echo Open %DEMO_URL% after Uvicorn reports startup.
"%PYTHON%" -m uvicorn url_demo:app --host 127.0.0.1 --port 8766
if errorlevel 1 pause
