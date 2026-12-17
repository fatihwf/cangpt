@echo off
cd /d "%~dp0"
set "PY_EXE=%CANGPT_PYTHON%"
if "%PY_EXE%"=="" if exist "%~dp0venv\Scripts\python.exe" set "PY_EXE=%~dp0venv\Scripts\python.exe"
if "%PY_EXE%"=="" if exist "%~dp0..\serdar\venv\Scripts\python.exe" set "PY_EXE=%~dp0..\serdar\venv\Scripts\python.exe"
if "%PY_EXE%"=="" set "PY_EXE=python"

echo [CanGPT] Baslatiliyor... Tarayicinizda http://127.0.0.1:8000 acilacak.
start "" http://127.0.0.1:8000
"%PY_EXE%" app\cangpt_server.py
pause
