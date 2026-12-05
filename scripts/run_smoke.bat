@echo off
cd /d C:\pickmeme-alpha
set PYTHONIOENCODING=utf-8
py scripts\verify.py --smoke --steps 6 --seq-len 128 > artifacts\smoke_run.log 2>&1
echo exit=%errorlevel% >> artifacts\smoke_run.log
