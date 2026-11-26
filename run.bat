@echo off
cd /d "%~dp0"
python clipper.py
if errorlevel 1 pause
