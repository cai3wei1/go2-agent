@echo off
REM ============================================================================
REM  start_sim.cmd -- double-click this to start the SIMULATOR stack.
REM
REM  Sibling of start_all.cmd. Kept separate rather than adding a flag to it,
REM  because the two have different safety checks: the real launcher insists the
REM  robot answers a ping, while this one insists the real driver is NOT running.
REM  Both bind port 8800 and must never be up at the same time.
REM
REM  A .cmd wrapper is used because double-clicking a .ps1 opens it in Notepad
REM  instead of running it, and the default execution policy blocks .ps1 files.
REM
REM  UNC note: the project lives on the WSL filesystem, so this folder may be
REM  reached as \\wsl.localhost\Ubuntu\... . cmd.exe cannot use a UNC path as
REM  its working directory, and PowerShell scripts launched from there then fail
REM  to find their own files. `pushd "%~dp0"` maps a temporary drive letter,
REM  which makes double-clicking work from the network path.
REM
REM  Arguments pass through, e.g.:
REM      start_sim.cmd -Force        kill whatever holds the ports first
REM      start_sim.cmd -NoBrowser    start without opening a browser
REM ============================================================================

setlocal

pushd "%~dp0" || (
  echo ERROR: cannot enter "%~dp0"
  echo If this is a UNC path and pushd failed, map a drive letter to it first.
  pause
  exit /b 1
)

echo.
echo   Go2 simulator - one-click start
echo   ------------------------------
echo   Four services:
echo     1. simulated driver   WSL      port 8800  (no robot involved)
echo     2. agent backend      Windows  port 8000
echo     3. simulator console  Windows  port 5180
echo     4. control console    Windows  port 5173
echo.
echo   Note: the REAL robot driver must be stopped first - both use port 8800.
echo.

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_sim.ps1" %*

set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (
  echo   Simulator stack is up.
) else (
  echo   Startup failed with code %RC%.
  echo   Read the messages above. Common causes:
  echo     - the real robot driver still holds port 8800  ^(use -Force^)
  echo     - npm install has not been run in sim_web/ or go2_web/
  echo     - WSL is not running
)
echo.

popd
echo   Press any key to close this window.
pause >nul
endlocal
