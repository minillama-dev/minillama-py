@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
title MiniLlama

if not exist ".venv\Scripts\python.exe" (
  echo MiniLlama is not installed yet. Run install.bat first.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\pythonw.exe" (
  echo The private Python windowless runtime is missing. Run install.bat again.
  pause
  exit /b 1
)

set "PY=%~dp0.venv\Scripts\python.exe"
set "PYW=%~dp0.venv\Scripts\pythonw.exe"
set "ML_PORT=11434"

rem Fail clearly instead of silently running without the notification-area backend.
"%PY%" -c "import pystray; from PIL import Image" >nul 2>nul
if errorlevel 1 (
  echo MiniLlama's tray dependencies are missing or damaged.
  echo Run install.bat to repair the private Python environment, then start again.
  pause
  exit /b 1
)

rem Start the original single-process daemon (HTTP dashboard plus system tray).
start "MiniLlama Service" /min "%PYW%" -m minillama daemon

rem Wait for MiniLlama's own health endpoint, not merely an open TCP port.
for /l %%I in (1,1,60) do (
  for /f "usebackq delims=" %%P in (`"%PY%" -c "from minillama import config; print(int(config.load().get('port', 11434)))" 2^>nul`) do set "ML_PORT=%%P"
  powershell -NoProfile -NonInteractive -Command "$u='http://127.0.0.1:!ML_PORT!/healthz'; try { $r=Invoke-RestMethod -Uri $u -TimeoutSec 1; if ($r.service -eq 'minillama' -and $r.status -eq 'ok') { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>nul
  if not errorlevel 1 goto open_dashboard
  timeout /t 1 /nobreak >nul
)

echo MiniLlama did not become ready on the configured public port.
echo Expected address: http://127.0.0.1:!ML_PORT!/
echo Check the daemon log and tray.log under the MiniLlama data folder.
echo You can also run: .venv\Scripts\python.exe -m minillama ps
pause
exit /b 1

:open_dashboard
start "" "http://127.0.0.1:!ML_PORT!/"
exit /b 0
