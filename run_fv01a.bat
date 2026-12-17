@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src;%CD%"
set "PYTHONUTF8=1"
set "UV_PROJECT_ENVIRONMENT=%USERPROFILE%\Desktop\lerobot-force-vla\.venv"
uv run --no-sync python examples\force_student\fv04_teacher_entry.py --01-a %*
if errorlevel 1 pause
