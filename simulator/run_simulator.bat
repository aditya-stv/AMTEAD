@echo off
title AMTEAD EVCI Security Console
echo ======================================================================
echo   AMTEAD EVCI Security Console
echo   Live AMTEAD inference on held-out CICEV2023 test windows
echo ======================================================================
echo.
cd /d "%~dp0"
if not exist "data\cicev_package.pkl" (
  echo Playback package missing - building it from the CICEV2023 dataset ...
  python build_package.py || goto :error
)
echo Open http://localhost:8000 in a browser. Press Ctrl+C to stop.
echo.
python server.py
pause
exit /b 0

:error
echo Failed to build the test package.
pause
exit /b 1
