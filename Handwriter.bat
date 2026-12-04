@echo off
rem Opens the window of the handwriting renderer (no console stays open).
rem
rem The first start on a computer: the program needs its own Python environment - the folder
rem .venv beside this file, with the packages named in requirements.txt.  If it is not there
rem it is made here, once, with the internet; after that the program works offline.
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" goto run

title Handwriter - first start
echo.
echo  Handwriter: first start on this computer.
echo.

rem Which Python?  "py" is the launcher that the installer of python.org brings; else "python".
set "PY="
py -3 --version >nul 2>&1
if not errorlevel 1 set "PY=py -3"
if defined PY goto found
python --version >nul 2>&1
if not errorlevel 1 set "PY=python"
if defined PY goto found

echo  Python was not found on this computer.
echo.
echo  Install Python 3.12 or newer from  https://www.python.org/downloads/
echo  (in its installer tick "Add python.exe to PATH"), then start Handwriter.bat again.
echo.
pause
exit /b 1

:found
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)"
if not errorlevel 1 goto setup
echo  The Python found on this computer is too old - the program needs 3.12 or newer:
%PY% --version
echo.
echo  Install a newer one from  https://www.python.org/downloads/  and start Handwriter.bat again.
echo.
pause
exit /b 1

:setup
echo  The program keeps its own copy of a few Python packages (numpy, opencv, pillow, scipy)
echo  in the folder .venv beside this file: about 350 MB, downloaded once.  After that it
echo  works without the internet.
echo.
echo  Press a key to set it up now - or close this window to leave everything as it is.
pause >nul
echo.
echo  Making .venv ...
%PY% -m venv .venv
if errorlevel 1 goto failed
echo  Installing the packages (a few minutes) ...
echo.
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
echo.
echo  Ready - the window opens now.

:run
start "" ".venv\Scripts\pythonw.exe" -m handwriter gui
exit /b 0

:failed
echo.
echo  The setup did not finish - see the message above (no internet? no room on the disk?).
echo  Nothing is left half done: start Handwriter.bat again to try once more.
if exist ".venv" rmdir /s /q ".venv"
echo.
pause
exit /b 1
