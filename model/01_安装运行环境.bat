@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
if exist ".venv\Scripts\python.exe" goto install
python -c "import sys;assert sys.version_info[:2]==(3,12)" >nul 2>&1
if errorlevel 1 (
 py -3.12 -m venv .venv
) else (
 python -m venv .venv
)
if errorlevel 1 goto fail
:install
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo Setup complete.
if "%~1"=="" pause
exit /b 0
:fail
echo Install Python 3.12 x64 and check your Internet connection.
pause
exit /b 1
