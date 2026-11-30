@echo off
setlocal
set "PYTHONUTF8=1"
"%~dp0external\GenDoP\.venv\Scripts\python.exe" "%~dp0run_camera.py" %*
exit /b %errorlevel%
