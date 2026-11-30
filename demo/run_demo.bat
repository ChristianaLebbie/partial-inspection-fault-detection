@echo off
rem Opens the MetroPT-3 replay demo in your web browser. Close this window to stop the demo.
cd /d "%~dp0.."
".venv\Scripts\python.exe" -m streamlit run demo\app.py --server.port 8501
