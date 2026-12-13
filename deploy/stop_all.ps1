<#
  stop_all.ps1 -- kill every Go2 service so the next start is genuinely clean.

  What it stops:

      WSL        the driver (robot_driver.py, real or --sim)   port 8800
      Windows    the agent backend (python apps.agent)         port 8000
      Windows    both vite dev servers (go2_web, sim_web)      ports 5173, 5180
      Windows    the launcher's service windows themselves     (powershell -EncodedCommand)

  It ALSO clears the Python bytecode cache. That is not an afterthought: Python reuses
  a stale .pyc whenever the .py file's timestamp looks older than the cache -- which
  happens with some editors and copy tools -- and then the running program silently
  uses the OLD code. A "clean stop" that does not clear the cache can still run old
  code after the next start. This is the usual reason an edit "did not take effect".

  Use: double-click stop_all.cmd. Then start_sim.cmd (or start_all.cmd for the real
  robot) to bring everything back.
#>

[CmdletBinding()]
param()

$ErrorActionPreference = 'SilentlyContinue'

# Project root for the WSL calls below. Shared with the other launchers.
. "$PSScriptRoot\_paths.ps1"

function Say([string]$t, [string]$c = 'Gray') { Write-Host $t -ForegroundColor $c }
function Kill-ByName([string]$ProcessName, [string]$Match) {
    $n = 0
    Get-CimInstance Win32_Process -Filter "Name = '$ProcessName'" | Where-Object {
        $_.CommandLine -like "*$Match*"
    } | ForEach-Object {
        Stop-Process -Id $_.ProcessId -Force
        $n++
    }
    return $n
}

Write-Host ''
Write-Host ('=' * 66) -ForegroundColor DarkGray
Write-Host '  Go2 -- stop everything' -ForegroundColor Cyan
Write-Host ('=' * 66) -ForegroundColor DarkGray

# ---- 1. WSL: the driver, plus the bytecode cache -------------------------
Say '[1/4] stopping the WSL driver and clearing the bytecode cache ...' 'White'
wsl.exe -e bash -c "pkill -f 'apps/driver/robot_driver.py' 2>/dev/null; rm -rf "$ProjectWsl/apps/sim/__pycache__" "$ProjectWsl/apps/agent/__pycache__" "$ProjectWsl/apps/driver/__pycache__" "$ProjectWsl/go2_agent/__pycache__"; echo done" | Out-Null
Say '       driver stopped, __pycache__ cleared' 'Green'

# ---- 2. Windows: the agent backend --------------------------------------
Say '[2/4] stopping the agent backend ...' 'White'
$n = Kill-ByName 'python.exe' 'apps.agent'
Say "       agent processes stopped: $n" 'Green'

# ---- 3. Windows: the vite dev servers -----------------------------------
Say '[3/4] stopping the web apps ...' 'White'
$n = Kill-ByName 'node.exe' 'vite'
Say "       vite processes stopped: $n" 'Green'

# ---- 4. the launcher's own service windows ------------------------------
Say '[4/4] closing the launcher windows ...' 'White'
$n = Kill-ByName 'powershell.exe' 'EncodedCommand'
Say "       launcher windows stopped: $n" 'Green'

# ---- fallback: anything still listening on the known ports ---------------
foreach ($port in 8800, 8000, 5173, 5180) {
    Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -Unique -ExpandProperty OwningProcess |
        Where-Object { $_ -gt 0 } |
        ForEach-Object {
            Say "       leftover listener on port $port (pid $_), killing" 'Yellow'
            Stop-Process -Id $_ -Force
        }
}

Start-Sleep -Seconds 2

Write-Host ''
foreach ($port in 8800, 8000, 5173, 5180) {
    $busy = $null -ne (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)
    Say ("  port {0,-5} {1}" -f $port, $(if ($busy) { 'still busy' } else { 'free' })) $(if ($busy) { 'Red' } else { 'DarkGray' })
}

Write-Host ''
Say '  Everything is down. Start again with:' 'White'
Say '      start_sim.cmd     (simulator)' 'Cyan'
Say '      start_all.cmd     (real robot)' 'Cyan'
Write-Host ''
