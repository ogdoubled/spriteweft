@echo off
setlocal
if exist "%~dp0.deps\scipy" set "PYTHONPATH=%~dp0.deps;%PYTHONPATH%"
python -B "%~dp0studio.py" %*
if errorlevel 1 pause
