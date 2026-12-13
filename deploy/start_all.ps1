<#
  start_all.ps1 -- start every Go2 service with one command.

  Run it by right-clicking -> "Run with PowerShell", or:

      powershell -ExecutionPolicy Bypass -File .\start_all.ps1

  Starts three services, each in its own window:

      1. robot driver    WSL        port 8800   must hold the WebRTC session
      2. agent backend   Windows    port 8000   proxies to the driver
      3. web UI          Windows    port 5173   proxies to the agent

  Why each window is separate: they are long-running servers with their own
  logs. Keeping them visible means a failure is diagnosable instead of silent.
  Close a window to stop that service.

  Options:
      -SkipDriver      do not touch WSL (robot already connected elsewhere)
      -SkipAgent       do not start the agent backend
      -SkipWeb         do not start the web UI
      -NoBrowser       do not open the browser at the end
      -Force           kill whatever is already using the ports, without asking

  The messages here are ASCII on purpose: full-width characters and Chinese
  punctuation do not survive every PowerShell 5.1 code path, and mojibake in a
  startup script is worse than plain English. See START.md for the Chinese guide.
#>

[CmdletBinding()]
param(
    [switch]$SkipDriver,
    [switch]$SkipAgent,
    [switch]$SkipWeb,
    [switch]$NoBrowser,
    [switch]$Force
)

$ErrorActionPreference = 'Continue'

# --------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------

. "$PSScriptRoot\_paths.ps1"
$PylibsWin    = Join-Path $env:USERPROFILE 'go2_pylibs'      # local copy: 53 s faster imports
$WebWin       = Join-Path $env:USERPROFILE 'go2_web'         # front end run copy
$HelperName   = 'go2_driver_start.sh'

$DriverPort   = 8800
$AgentPort    = 8000
$WebPort      = 5173

function Say([string]$text, [string]$colour = 'Gray') {
    Write-Host $text -ForegroundColor $colour
}
function Head([string]$text) {
    Write-Host ''
    Write-Host ('=' * 66) -ForegroundColor DarkGray
    Write-Host "  $text" -ForegroundColor Cyan
    Write-Host ('=' * 66) -ForegroundColor DarkGray
}

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

function Test-Port([int]$Port) {
    <# Checks the WINDOWS connection table.

       Note: under WSL2 mirrored networking the WSL process's listening socket
       does NOT appear here, even though the port is reachable from Windows and
       services on it work fine. So this must not be used to judge whether the
       WSL driver is up -- use Test-Http for anything that might live in WSL.
       It remains correct for "is a Windows process holding this port", which is
       what the stop-and-restart logic needs. #>
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    return [bool]$conn
}

function Test-Http([string]$Url, [int]$TimeoutSec = 4) {
    <# Reachability that works across the WSL/Windows boundary. #>
    try {
        $r = Invoke-WebRequest $Url -TimeoutSec $TimeoutSec -UseBasicParsing
        return ($r.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Wait-Http([string]$Url, [int]$Seconds = 60, [string]$Label = 'service') {
    <# Poll until the endpoint answers, so the next stage does not start against
       a service that is not up yet. #>
    $deadline = (Get-Date).AddSeconds($Seconds)
    $waited = 0
    while ((Get-Date) -lt $deadline) {
        try {
            $r = Invoke-WebRequest $Url -TimeoutSec 4 -UseBasicParsing
            if ($r.StatusCode -eq 200) {
                Say ("  [ok]   {0} is up after {1}s" -f $Label, $waited) 'Green'
                return $true
            }
        } catch {
            # not ready yet
        }
        Start-Sleep -Seconds 2
        $waited += 2
    }
    Say ("  [FAIL] {0} did not answer {1} within {2}s" -f $Label, $Url, $Seconds) 'Red'
    return $false
}

function Stop-Port([int]$Port, [string]$Label) {
    $conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if (-not $conns) { return $true }
    $pids = $conns | Select-Object -ExpandProperty OwningProcess -Unique

    Say ("  port {0} is already in use by {1} (pid {2})" -f $Port, $Label, ($pids -join ', ')) 'Yellow'
    if (-not $Force) {
        $answer = Read-Host "  stop it and continue? [y/N]"
        if ($answer -notmatch '^[Yy]') {
            Say '  leaving it alone.' 'Yellow'
            return $false
        }
    }
    foreach ($procId in $pids) {
        try {
            $p = Get-Process -Id $procId -ErrorAction Stop
            Say ("  stopping {0} (pid {1})" -f $p.ProcessName, $procId) 'Yellow'
            Stop-Process -Id $procId -Force -ErrorAction Stop
        } catch {
            Say ("  could not stop pid {0}: {1}" -f $procId, $_.Exception.Message) 'Red'
        }
    }
    Start-Sleep -Seconds 3
    return -not (Test-Port $Port)
}

function Test-Prerequisites {
    $problems = @()

    # WSL reachable? One cheap call; if the distro is down nothing else matters.
    $wslProbe = & wsl -e true 2>&1
    if ($LASTEXITCODE -ne 0) {
        $problems += 'WSL is not running. Open a WSL terminal once, then retry.'
    } else {
        # The project is on the WSL filesystem but reachable as a UNC path, so
        # Test-Path works directly. Shelling out to `wsl -e test` for this was
        # needlessly fragile.
        if (-not (Test-Path "$ProjectWin\myenv\bin\python")) {
            $problems += "WSL venv missing: $ProjectWsl/myenv/bin/python"
        }
        if (-not (Test-Path "$ProjectWin\server\robot_driver.py")) {
            $problems += "driver missing: $ProjectWsl/apps/driver/robot_driver.py"
        }
    }

    if (-not (Test-Path $PylibsWin)) {
        $problems += "local dependencies missing: $PylibsWin  (see START.md)"
    }
    if (-not (Test-Path (Join-Path $WebWin 'node_modules'))) {
        $problems += "front end dependencies missing: $WebWin\node_modules  (run: npm.cmd install)"
    }
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
        $problems += 'the "py" launcher was not found on PATH'
    }
    if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) {
        $problems += 'npm.cmd was not found on PATH'
    }
    return $problems
}

# --------------------------------------------------------------------------
# preflight
# --------------------------------------------------------------------------

Head 'Go2 one-click start'

Say 'Checking prerequisites ...'
$problems = Test-Prerequisites
if ($problems.Count -gt 0) {
    Say ''
    Say 'Cannot start:' 'Red'
    foreach ($p in $problems) { Say "  - $p" 'Red' }
    Say ''
    Say 'See START.md next to this script.' 'Yellow'
    exit 1
}
Say '  [ok]   prerequisites look fine' 'Green'

if (-not (Test-Path $ProjectWin)) {
    Say "  [warn] cannot browse $ProjectWin ; continuing anyway" 'Yellow'
}

# --------------------------------------------------------------------------
# 1. robot driver (WSL)
# --------------------------------------------------------------------------

if (-not $SkipDriver) {
    Head '1/3  robot driver  (WSL, port 8800)'

    # The helper sits next to this script and is invoked as a real file, so
    # nothing has to survive a quoting or encoding round trip through the
    # Windows -> WSL boundary.
    $helperWin = Join-Path $PSScriptRoot $HelperName
    if (-not (Test-Path $helperWin)) {
        Say "  [FAIL] helper script not found: $helperWin" 'Red'
        exit 1
    }
    $helperWsl = (& wsl -e wslpath -a "$helperWin" 2>$null)
    if (-not $helperWsl) {
        Say '  [FAIL] could not translate the helper path into WSL form' 'Red'
        exit 1
    }
    Say "  using $helperWsl"

    & wsl -e bash $helperWsl
    $driverExit = $LASTEXITCODE

    if ($driverExit -ne 0) {
        Say ''
        Say "  [FAIL] the driver did not come up (exit $driverExit)" 'Red'
        Say '         Most common cause: this PC is not on the robot wifi.' 'Yellow'
        Say '         The robot AP SSID on this machine is 47243.' 'Yellow'
        Say '         Full log: wsl -e cat /tmp/robot_driver.log' 'Yellow'
        exit 1
    }
    Say '  [ok]   driver connected to the robot' 'Green'
} else {
    Head '1/3  robot driver  (skipped)'
    # HTTP, not the port table: the driver runs in WSL and is invisible to
    # Get-NetTCPConnection under mirrored networking.
    if (Test-Http "http://127.0.0.1:$DriverPort/health") {
        Say "  [ok]   a driver is already answering on $DriverPort" 'Green'
    } else {
        Say "  [warn] nothing is answering on $DriverPort -- the agent will have no robot" 'Yellow'
    }
}

# --------------------------------------------------------------------------
# 2. agent backend (Windows)
# --------------------------------------------------------------------------

if (-not $SkipAgent) {
    Head '2/3  agent backend  (Windows, port 8000)'

    if (Test-Port $AgentPort) {
        $ok = Stop-Port $AgentPort 'agent backend'
        if (-not $ok) {
            Say '  [warn] continuing with the existing agent backend' 'Yellow'
        }
    }

    if (-not (Test-Port $AgentPort)) {
        $env:PYTHONPATH = "$PylibsWin;$ProjectWin"
        $env:YOLO_CONFIG_DIR = Join-Path $env:TEMP 'Ultralytics'
        $env:PYTHONUNBUFFERED = '1'

        Start-Process -FilePath 'py' `
            -ArgumentList '-3', '-u', '-m', 'apps.agent.main' `
            -WorkingDirectory $ProjectWin `
            -WindowStyle Normal
        Say '  started in a new window (close it to stop the agent)'
    }

    if (-not (Wait-Http "http://127.0.0.1:$AgentPort/health" 90 'agent backend')) {
        Say '  check that window for the error.' 'Yellow'
        exit 1
    }
} else {
    Head '2/3  agent backend  (skipped)'
}

# --------------------------------------------------------------------------
# 3. web UI (Windows)
# --------------------------------------------------------------------------

if (-not $SkipWeb) {
    Head '3/3  web UI  (Windows, port 5173)'

    if (Test-Port $WebPort) {
        $ok = Stop-Port $WebPort 'web UI'
        if (-not $ok) {
            Say '  [warn] continuing with the existing web UI' 'Yellow'
        }
    }

    if (-not (Test-Port $WebPort)) {
        # npm.cmd, not npm: PowerShell refuses to run npm.ps1 under the default
        # execution policy.
        Start-Process -FilePath 'npm.cmd' `
            -ArgumentList 'run', 'dev' `
            -WorkingDirectory $WebWin `
            -WindowStyle Normal
        Say '  started in a new window (close it to stop the web UI)'
    }

    if (-not (Wait-Http "http://127.0.0.1:$WebPort/" 90 'web UI')) {
        Say '  check that window for the error.' 'Yellow'
        exit 1
    }
} else {
    Head '3/3  web UI  (skipped)'
}

# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------

Head 'Ready'

# Report what is actually true rather than what was requested. Each service is
# judged by HTTP, not by the local port table, because the driver lives in WSL
# and mirrored networking hides its socket from Get-NetTCPConnection.
$rows = @(
    @{ Name = 'robot driver'; Port = $DriverPort; Url = "http://127.0.0.1:$DriverPort/health" },
    @{ Name = 'agent backend'; Port = $AgentPort; Url = "http://127.0.0.1:$AgentPort/health" },
    @{ Name = 'web UI'; Port = $WebPort; Url = "http://127.0.0.1:$WebPort/" }
)
$allUp = $true
foreach ($row in $rows) {
    if (Test-Http $row.Url) {
        $detail = ''
        try {
            $j = Invoke-RestMethod $row.Url -TimeoutSec 5
            if ($row.Name -eq 'robot driver') { $detail = "link=$($j.link)" }
            elseif ($row.Name -eq 'agent backend') { $detail = "tools=$($j.agent.tools.Count)" }
        } catch { }
        Say ("  [up]   {0,-14} :{1}   {2}" -f $row.Name, $row.Port, $detail) 'Green'
    } else {
        Say ("  [down] {0,-14} :{1}   not answering {2}" -f $row.Name, $row.Port, $row.Url) 'Red'
        $allUp = $false
    }
}

# The driver answering is not the same as the driver being connected to the dog.
try {
    $d = Invoke-RestMethod "http://127.0.0.1:$DriverPort/health" -TimeoutSec 5
    if ($d.link -ne 'connected') {
        $allUp = $false
        Say ''
        Say "  [warn] the driver is up but link=$($d.link), not connected." 'Yellow'
        Say '         The robot may still be holding the previous session.' 'Yellow'
        Say '         Wait 60-130 s, then start again.' 'Yellow'
    }
} catch { }

try {
    $health = Invoke-RestMethod "http://127.0.0.1:$AgentPort/health" -TimeoutSec 5
    if ($health.agent.llm.mock) {
        Say ''
        Say '  [warn] the agent is running the MOCK model, not DeepSeek.' 'Yellow'
        Say '         Put DEEPSEEK_API_KEY in .env to use the real model.' 'Yellow'
    }
} catch { }

Say ''
Say "  Open:  http://127.0.0.1:$WebPort/" 'Cyan'
Say ''

if (-not $NoBrowser -and (Test-Http "http://127.0.0.1:$WebPort/")) {
    Start-Process "http://127.0.0.1:$WebPort/"
}

$startedAnything = (-not $SkipDriver) -or (-not $SkipAgent) -or (-not $SkipWeb)
if ($allUp -and $startedAnything) {
    Say 'Everything is up. Close the service windows to stop them.' 'DarkGray'
} elseif ($allUp) {
    Say 'Nothing was started, but all three services are already answering.' 'DarkGray'
} else {
    Say 'Some services are not healthy -- see the warnings above.' 'Yellow'
}
