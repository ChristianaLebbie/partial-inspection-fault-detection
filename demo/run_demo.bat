@echo off
rem Opens the MetroPT-3 replay demo in your web browser. Close this window to stop the demo.
cd /d "%~dp0.."
setlocal
for %%P in (".runtime57\python.exe" ".venv\Scripts\python.exe" "python.exe") do (
    "%%~P" -c "import streamlit, pandas, numpy, pyarrow, altair, xgboost" >nul 2>&1
    if not errorlevel 1 (
        "%%~P" -m streamlit run demo\app.py --server.address 127.0.0.1 --server.port 8501
        if errorlevel 1 pause
        exit /b
    )
)
echo No working demo environment found. Install demo\requirements.txt or use https://partial-inspection-demo.streamlit.app
pause
exit /b 1
