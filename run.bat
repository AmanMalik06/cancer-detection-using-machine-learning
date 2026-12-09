@echo off
REM Double-click this file (or run it from a terminal) to set up and start OncoScan on Windows.
REM First run creates a virtual environment and installs everything, later runs just start the app.

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    py -3.10 -m venv .venv 2>nul || python -m venv .venv
    if errorlevel 1 (
        echo Could not create a virtual environment. Install Python 3.10 from python.org and try again.
        pause
        exit /b 1
    )
    echo Installing requirements, this takes a few minutes the first time...
    .venv\Scripts\python.exe -m pip install --upgrade pip
    .venv\Scripts\python.exe -m pip install -r requirements.txt
)

echo.
echo Starting OncoScan at http://127.0.0.1:8000  (press Ctrl+C to stop)
start "" http://127.0.0.1:8000
.venv\Scripts\python.exe manage.py runserver
