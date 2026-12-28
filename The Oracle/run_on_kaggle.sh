#!/usr/bin/env bash
# Run The Oracle training in the background on Kaggle and save logs.
# Usage:  bash run_on_kaggle.sh
set -u
cd "$(dirname "$0")"
nohup python run_on_kaggle.py > /kaggle/working/train.log 2>&1 &
echo "started pid $!  ->  tail -f /kaggle/working/train.log"