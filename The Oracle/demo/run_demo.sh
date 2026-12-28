#!/usr/bin/env bash
cd "$(dirname "$0")"
pip -q install -r api/requirements.txt
export ORACLE_CHECKPOINT="$(pwd)/../data/runs/oracle/best.pt"
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000 --reload