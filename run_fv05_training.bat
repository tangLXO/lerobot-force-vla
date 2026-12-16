@echo off
setlocal
call "%~dp0run_force_pos_teacher.bat" --fv05-training %*
exit /b %ERRORLEVEL%
