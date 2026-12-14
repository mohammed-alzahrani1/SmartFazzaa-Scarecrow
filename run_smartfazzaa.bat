@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo SmartFazzaa requires the project .venv. See README.en.md for setup.
    pause
    exit /b 1
)
if "%~1"=="" (
    start "SmartFazzaa" ".venv\Scripts\pythonw.exe" -B smartfazzaa_live.py
    exit /b
)
".venv\Scripts\python.exe" -B smartfazzaa_live.py %*
exit /b %errorlevel%
