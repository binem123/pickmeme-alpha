@echo off
cd /d C:\pickmeme-alpha
set PY=C:\Users\LYNHDA~1\AppData\Local\Python\pythoncore-3.14-64\python.exe
%PY% C:\pickmeme-alpha\scripts\block_timing_breakdown.py > C:\pickmeme-alpha\artifacts\chunked_1b_memory_test\breakdown.log 2>&1
echo EXIT %ERRORLEVEL% >> C:\pickmeme-alpha\artifacts\chunked_1b_memory_test\breakdown.log
