@echo off
setlocal
cd /d "%~dp0"
title MusicSheet
set "UV_CACHE_DIR=%CD%\program\cache"
set "UV_PYTHON_INSTALL_DIR=%CD%\program\python"
set "UV_LINK_MODE=copy"
if exist "program\ready" goto run
echo Setting up MusicSheet. This happens once and needs the internet.
if not exist "program" mkdir "program"
if not exist "program\uv.exe" (
  curl.exe -fL --retry 3 -o "program\uv.zip" "https://github.com/astral-sh/uv/releases/download/0.11.32/uv-x86_64-pc-windows-msvc.zip" || goto failed
  tar.exe -xf "program\uv.zip" -C "program" || goto failed
)
set "TORCH=cpu"
nvidia-smi >nul 2>nul && set "TORCH=cu128"
"program\uv.exe" venv --quiet --allow-existing --python 3.11 "program\env" || goto failed
"program\uv.exe" pip install --python "program\env\Scripts\python.exe" --torch-backend %TORCH% -r "download\requirements.txt" || goto failed
rmdir /s /q "program\cache" 2>nul
echo done> "program\ready"
:run
"program\env\Scripts\python.exe" "download\start.py"
if errorlevel 1 goto failed
exit /b 0
:failed
echo.
echo MusicSheet stopped. The lines above say why. Starting it again goes on where it stopped.
pause
exit /b 1
