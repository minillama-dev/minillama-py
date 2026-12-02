@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title MiniLlama Setup

set "PY_CMD="
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
  if not errorlevel 1 set "PY_CMD=py -3"
)
if not defined PY_CMD (
  where python >nul 2>nul
  if %errorlevel%==0 (
    python -c "import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
    if not errorlevel 1 set "PY_CMD=python"
  )
)
if not defined PY_CMD (
  echo Python 3.10 or newer is required. Install it from https://www.python.org/downloads/windows/
  pause
  exit /b 1
)

%PY_CMD% install.py %*
if errorlevel 1 (
  echo.
  echo MiniLlama setup did not complete. Review the error above.
  pause
  exit /b 1
)

echo %* | findstr /i "no-pause" >nul || pause
exit /b 0
