@echo off
rem Opens the window of the handwriting renderer (no console stays open).
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" -m handwriter gui
