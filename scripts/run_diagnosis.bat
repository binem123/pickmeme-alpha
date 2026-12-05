@echo off
cd /d C:\pickmeme-alpha
set PYTHONIOENCODING=utf-8
py scripts\diagnose_eos.py > artifacts\diagnosis_run.log 2>&1
echo exit=%errorlevel% >> artifacts\diagnosis_run.log
