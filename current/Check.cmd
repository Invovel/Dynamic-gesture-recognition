@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONPATH=%CD%\build\teacher\Lib\site-packages"
python -B -X utf8 -m pc.model_paths || exit /b 1
python -B -X utf8 -m unittest discover -s tests
exit /b %errorlevel%
