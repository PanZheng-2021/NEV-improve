@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
if not exist ".venv\Scripts\python.exe" (
 for %%F in (01_*.bat) do call "%%F" silent
 if errorlevel 1 exit /b 1
)
".venv\Scripts\python.exe" run.py serve --open
if errorlevel 1 goto fail
echo Done.
pause
exit /b 0
:fail
echo Command failed. Check the message above.
pause
exit /b 1
