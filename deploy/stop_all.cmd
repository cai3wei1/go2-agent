@echo off
REM ============================================================================
REM  stop_all.cmd -- double-click this to stop every Go2 service cleanly.
REM
REM  Why a separate tool instead of just closing windows: a clean restart needs
REM  three things that closing windows does not give you --
REM
REM    1. every leftover process killed, including ones whose window is gone;
REM    2. the Python bytecode cache cleared, because a stale .pyc silently makes
REM       an edited file run its OLD code -- the usual reason a change "did not
REM       take effect" after a restart;
REM    3. a report of which ports are actually free before you start again.
REM
REM  Use:  stop_all.cmd     -> wait for the port list
REM        start_sim.cmd    -> simulator back up
REM        start_all.cmd    -> real robot back up
REM
REM  UNC note: the project lives on the WSL filesystem, so this folder may be
REM  reached as \\wsl.localhost\Ubuntu\... . cmd.exe cannot use a UNC path as its
REM  working directory, so pushd maps a temporary drive letter first -- the same
REM  trick the other launchers here use.
REM ============================================================================

setlocal

pushd "%~dp0" || (
  echo ERROR: cannot enter "%~dp0"
  pause
  exit /b 1
)

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop_all.ps1"

echo.
popd
echo   Press any key to close this window.
pause >nul
endlocal
