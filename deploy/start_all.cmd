@echo off
REM ============================================================================
REM  start_all.cmd -- double-click this to start everything.
REM
REM  A .cmd wrapper is used because double-clicking a .ps1 opens it in Notepad
REM  instead of running it, and the default execution policy blocks .ps1 files.
REM
REM  UNC note: the project lives on the WSL filesystem, so this folder may be
REM  reached as \\wsl.localhost\Ubuntu\... . cmd.exe cannot use a UNC path as
REM  its working directory ("CMD.EXE was started with the above path... UNC
REM  paths are not supported"), and PowerShell scripts launched from there then
REM  fail to find their own files. `pushd "%~dp0"` maps a temporary drive letter
REM  instead, which makes double-clicking work from the network path.
REM
REM  Any arguments are passed through, e.g.:
REM      start_all.cmd -SkipDriver
REM      start_all.cmd -NoBrowser
REM ============================================================================

setlocal

pushd "%~dp0" || (
  echo ERROR: cannot enter "%~dp0"
  echo If this is a UNC path and pushd failed, map a drive letter to it first.
  pause
  exit /b 1
)

echo.
echo   Go2 one-click start
echo   -------------------
echo   Starting services. This window shows the overall progress;
echo   each service gets its own window with its own log.
echo.

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_all.ps1" %*

set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (
  echo   All services are up.
) else (
  echo   Startup failed with code %RC%.
  echo   Read the messages above, and see START.md for what to check.
)
echo.

popd
echo   Press any key to close this window.
pause >nul
endlocal
