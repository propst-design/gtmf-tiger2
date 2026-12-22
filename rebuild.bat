@echo off
cd /d "%~dp0\.."
tiger2_mod\.venv\Scripts\python.exe tiger2_mod\tools\convert_tiger2.py
if errorlevel 1 (
  echo.
  echo Build failed - make sure Graviteam Tactics is closed first so .flatdata files are not locked.
  pause
)
