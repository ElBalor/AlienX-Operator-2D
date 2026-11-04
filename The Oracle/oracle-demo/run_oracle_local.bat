@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_oracle_local.ps1"
if errorlevel 1 pause
