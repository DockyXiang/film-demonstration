@echo off
setlocal
set "PYTHONUTF8=1"
if not exist "%~dp0external\GenDoP\.venv\Scripts\python.exe" (
  echo Run setup.cmd in the repository first. 1>&2
  exit /b 1
)
"%~dp0external\GenDoP\.venv\Scripts\python.exe" "%~dp0run_camera.py" %*
exit /b %errorlevel%
