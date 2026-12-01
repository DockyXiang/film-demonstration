@echo off
setlocal
set "PYTHONUTF8=1"
python "%~dp0tools\setup_inference.py"
exit /b %errorlevel%
