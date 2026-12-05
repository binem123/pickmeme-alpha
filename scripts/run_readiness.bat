@echo off
cd /d C:\pickmeme-alpha
set PYTHONIOENCODING=utf-8
py -m unittest discover -s tests -p test_regressions.py > artifacts\readiness_tests.log 2>&1
echo tests_exit=%errorlevel% >> artifacts\readiness_tests.log
py scripts\check_readiness.py >> artifacts\readiness_tests.log 2>&1
echo readiness_exit=%errorlevel% >> artifacts\readiness_tests.log
