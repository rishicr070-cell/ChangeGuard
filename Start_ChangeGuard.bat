@echo off
setlocal
title ChangeGuard
pushd "%~dp0"
if errorlevel 1 goto location_error

echo Starting ChangeGuard...
echo Frontend and backend run together. Keep this window open.
echo Press Ctrl+C to stop the server.
echo.

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "scripts\start_workspace.py" %*
    goto finished
)
where python >nul 2>nul
if not errorlevel 1 (
    python "scripts\start_workspace.py" %*
    goto finished
)
where py >nul 2>nul
if not errorlevel 1 (
    py -3 "scripts\start_workspace.py" %*
    goto finished
)
echo Python was not found. Install Python 3.10 or newer and try again.
pause
popd
exit /b 1

:finished
set "changeguard_exit=%errorlevel%"
if not "%changeguard_exit%"=="0" (
    echo.
    echo ChangeGuard could not start. Review the error above.
    pause
)
popd
exit /b %changeguard_exit%

:location_error
echo Cannot open the ChangeGuard project folder.
pause
exit /b 1
