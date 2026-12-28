@echo off
cd /d "%~dp0"
echo Installing backend deps (first run only)...
pip -q install -r api\requirements.txt
echo Starting The Oracle demo on http://127.0.0.1:8000
set ORACLE_CHECKPOINT=%CD%\..\data\runs\oracle\best.pt
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000 --reload