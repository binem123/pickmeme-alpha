@echo off
cd /d C:\pickmeme-alpha
set PYTHONIOENCODING=utf-8
py _patch_verify_eval.py > artifacts\verify_eval.log 2>&1
py scripts\verify_evaluate.py >> artifacts\verify_eval.log 2>&1
echo exit=%errorlevel% >> artifacts\verify_eval.log
