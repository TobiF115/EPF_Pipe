@echo off
rem Task Scheduler entry point: python run_slot.py <arguments>
rem Times in the arguments (--start-at) are Europe/Berlin, whatever the VM time zone.
rem Python: %EPF_PYTHON%, else scripts\vm\python_path.txt (written by
rem register_tasks.ps1), else forecast\, .venv\ or venv\ in the repository,
rem else python on PATH. Console output is appended to
rem output\operational\logs\scheduled_tasks.log; each slot also writes its own log.
setlocal
cd /d "%~dp0..\.."
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not defined EPF_PYTHON if exist "%~dp0python_path.txt" set /p EPF_PYTHON=<"%~dp0python_path.txt"
if not defined EPF_PYTHON if exist "%CD%\forecast\Scripts\python.exe" set "EPF_PYTHON=%CD%\forecast\Scripts\python.exe"
if not defined EPF_PYTHON if exist "%CD%\.venv\Scripts\python.exe" set "EPF_PYTHON=%CD%\.venv\Scripts\python.exe"
if not defined EPF_PYTHON if exist "%CD%\venv\Scripts\python.exe" set "EPF_PYTHON=%CD%\venv\Scripts\python.exe"
if not defined EPF_PYTHON set "EPF_PYTHON=python"
if not exist "%CD%\output\operational\logs" mkdir "%CD%\output\operational\logs"
set "TASKLOG=%CD%\output\operational\logs\scheduled_tasks.log"
echo ==== %DATE% %TIME% %EPF_PYTHON% run_slot.py %* >> "%TASKLOG%"
"%EPF_PYTHON%" run_slot.py %* >> "%TASKLOG%" 2>&1
set "CODE=%ERRORLEVEL%"
echo ==== %DATE% %TIME% exit %CODE% >> "%TASKLOG%"
exit /b %CODE%
