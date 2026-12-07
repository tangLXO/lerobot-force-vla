@echo off
call "%~dp0run_force_student.bat" --no-deployment-defaults %*
exit /b %ERRORLEVEL%
