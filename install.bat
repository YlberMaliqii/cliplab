@echo off
cd /d "%~dp0"
python --version >nul 2>&1
if errorlevel 1 goto nopython
ffmpeg -version >nul 2>&1
if errorlevel 1 goto noffmpeg
python -m pip install -r requirements.txt
if errorlevel 1 goto failed
where ollama >nul 2>&1
if errorlevel 1 echo Note: Ollama was not found. AI highlights need it (https://ollama.com). Fixed mode works without it.
echo.
echo Done. Double-click run.bat to start ClipLab.
pause
exit /b 0
:nopython
echo Python was not found. Install it from https://python.org and tick Add Python to PATH.
pause
exit /b 1
:noffmpeg
echo FFmpeg was not found in PATH. Install it from https://ffmpeg.org and try again.
pause
exit /b 1
:failed
echo The installation failed. Check the messages above.
pause
exit /b 1
