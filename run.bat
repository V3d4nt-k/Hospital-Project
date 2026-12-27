@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    py -3.11 -m venv .venv || python -m venv .venv || goto failed
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements.txt || goto failed
if not exist costs.csv "%PY%" generate_data.py || goto failed
"%PY%" -m streamlit run app.py --browser.gatherUsageStats=false
if errorlevel 1 goto failed
exit /b 0

:failed
echo Check your internet connection and Python 3.11 installation.
pause
exit /b 1
