@echo off
cd /d C:\pickmeme-alpha
set PY=C:\Users\LYNHDA~1\AppData\Local\Python\pythoncore-3.14-64\python.exe
%PY% C:\pickmeme-alpha\scripts\bf16_resume_seed_fix.py > C:\pickmeme-alpha\artifacts\bf16_resume_seed_fix\run.log 2>&1
echo EXIT %ERRORLEVEL% >> C:\pickmeme-alpha\artifacts\bf16_resume_seed_fix\run.log
