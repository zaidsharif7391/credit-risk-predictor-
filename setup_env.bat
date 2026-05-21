@echo off
REM Environment Setup Script for Windows

echo Creating virtual environment 'venv'...
python -m venv venv

echo Activating virtual environment...
call venv\Scripts\activate

echo Installing required libraries from requirements.txt...
pip install --upgrade pip
pip install -r requirements.txt

echo Setup complete! You can now run 'venv\Scripts\activate' to use your environment.
pause
