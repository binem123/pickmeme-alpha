@echo off
cd /d C:\pickmeme-alpha
set PYTHONIOENCODING=utf-8
py scripts\verify.py --eval --suite data\synthetic\eval_dev.jsonl --checkpoint runs\lab\best.pt --limit 40 --max-new-tokens 12 > artifacts\lab_eval.log 2>&1
echo exit=%errorlevel% >> artifacts\lab_eval.log
