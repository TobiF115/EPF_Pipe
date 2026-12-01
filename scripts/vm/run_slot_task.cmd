@echo off
rem Task Scheduler entry point: python run_slot.py <arguments>
rem Times in the arguments (--start-at) are Europe/Berlin, whatever the VM time zone.
rem Runs from the repository root with the project venv (forecast\) and
rem appends console output to output\operational\logs\scheduled_tasks.log.
rem Each slot additionally writes its own log (see OPERATIONAL_OUTPUT_ROOT\logs).
setlocal
cd /d "%~dp0..\.."
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not defined EPF_PYTHON set "EPF_PYTHON=%CD%\forecast\Scripts\python.exe"
if not exist "%CD%\output\operational\logs" mkdir "%CD%\output\operational\logs"
set "TASKLOG=%CD%\output\operational\logs\scheduled_tasks.log"
echo ==== %DATE% %TIME% run_slot.py %* >> "%TASKLOG%"
"%EPF_PYTHON%" run_slot.py %* >> "%TASKLOG%" 2>&1
set "CODE=%ERRORLEVEL%"
echo ==== %DATE% %TIME% exit %CODE% >> "%TASKLOG%"
exit /b %CODE%
