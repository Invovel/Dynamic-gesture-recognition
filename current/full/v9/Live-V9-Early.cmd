@echo off
setlocal
cd /d "%~dp0..\.." || exit /b 1
call "%~dp0Compare-V9-Turn.cmd" --single --early %*
