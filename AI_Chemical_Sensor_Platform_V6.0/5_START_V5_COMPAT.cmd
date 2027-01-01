@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Please run 1_INSTALL_FIRST.cmd first.
  pause
  exit /b 1
)
call ".venv\Scripts\activate.bat"
python legacy_v55\app.py
pause
