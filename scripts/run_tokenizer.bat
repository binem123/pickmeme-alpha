@echo off
cd /d C:\pickmeme-alpha
set PYTHONIOENCODING=utf-8
py scripts\verify.py --tokenizer --vocab-size 65536 --min-frequency 3 > artifacts\tokenizer_run.log 2>&1
echo exit=%errorlevel% >> artifacts\tokenizer_run.log
