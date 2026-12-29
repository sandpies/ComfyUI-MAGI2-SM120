@echo off
setlocal
cd /d "%~dp0"
set "PY="
for %%P in ("..\..\..\python_embeded\python.exe" "..\..\venv\Scripts\python.exe" "..\..\.venv\Scripts\python.exe") do if not defined PY if exist %%P set "PY=%%~fP"
if not defined PY (
  echo Could not find ComfyUI's own Python by itself.
  echo Drag its python.exe into this window and press Enter.
  set /p "PY=python.exe: "
)
set "PY=%PY:"=%"
"%PY%" setup_magi2.py %*
echo.
pause
