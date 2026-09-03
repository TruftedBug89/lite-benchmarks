@echo off
rem Lite-Benchmarks Fast Recorder & Live Visualizer
cd /d "%~dp0"

REM Launch windowless with pyw if available, else fall back to py
where pyw >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    start "" pyw fast_recorder.py %*
) else (
    start "" py fast_recorder.py %*
)
exit /b 0
