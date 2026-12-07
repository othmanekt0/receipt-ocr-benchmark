@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Environnement Python absent. Consultez les instructions du README.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py
