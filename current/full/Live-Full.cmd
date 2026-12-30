@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
if exist "build\teacher\Lib\site-packages" set "PYTHONPATH=%CD%\build\teacher\Lib\site-packages"
python -B -X utf8 -u -m full.preview %*
exit /b %errorlevel%
