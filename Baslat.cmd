@echo off
cd /d "%~dp0"
python demo.py --open
if errorlevel 1 pause
