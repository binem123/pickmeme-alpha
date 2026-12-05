@echo off
cd /d C:\vyra\pickmeme-alpha
set PY=C:\Users\LYNHDA~1\AppData\Local\Python\pythoncore-3.14-64\python.exe
%PY% C:\pickmeme-alpha\scripts\phase7_continuation.py > C:\pickmeme-alpha\scripts\phase7c_run.log 2>&1
echo EXIT %ERRORLEVEL% >> C:\pickmeme-alpha\scripts\phase7c_run.log
