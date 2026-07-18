@echo off
REM Bulletproof launcher for the Football Analysis System web dashboard.
REM Always launches from the correct project dir using the venv's Streamlit,
REM so you never hit the "youtube-content-agent\app.py not found" error.
cd /d C:\Users\Spoidy\football-analysis-system
C:\Users\Spoidy\football_venv\Scripts\python.exe -m streamlit run "C:\Users\Spoidy\football-analysis-system\app.py" --server.port 8501
pause
