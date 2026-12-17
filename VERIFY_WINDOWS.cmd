@echo off
call "%~dp0START_WINDOWS.cmd" --verify
exit /b %ERRORLEVEL%
