@echo off
chcp 65001 >nul
cd /d "%~dp0.." || exit /b 1
setlocal
set "PYTHONPATH=D:\.espressif\v6.1\tools\python\v6.1\venv\Lib\site-packages"
".\build\teacher\Scripts\python.exe" -X utf8 -m pc.split_live --port COM4 --guided %*
if errorlevel 1 pause
