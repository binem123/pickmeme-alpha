@echo off
cd /d C:\pickmeme-alpha
set PYTHONIOENCODING=utf-8
py scripts\verify.py --train --preset lab --steps 600 --seq-len 192 --data data\synthetic\sft_train.jsonl --out-dir runs\lab > artifacts\lab_train.log 2>&1
echo exit=%errorlevel% >> artifacts\lab_train.log
