@echo off
call "%~dp0run-windows.bat" benchmark "%~1"
exit /b %errorlevel%
