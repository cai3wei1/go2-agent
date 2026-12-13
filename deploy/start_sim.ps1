<#
  start_sim.ps1 -- start the simulator stack with one command.

  Run it by double-clicking start_sim.cmd, or:

      powershell -ExecutionPolicy Bypass -File .\start_sim.ps1

  Starts four services, each in its own window:

      1. simulated driver   WSL        port 8800   --sim, no robot
      2. agent backend      Windows    port 8000
      3. simulator console  Windows    port 5180   build the room, god view, params
      4. control console    Windows    port 5173   drive the virtual dog normally

  Separate windows for the same reason as start_all.ps1: these are long-running
  servers, and a failure should be visible instead of silent. Close a window to stop
  that service.

  ## Why the real driver must not be running

  Both bind 8800. If the real driver still holds it, the simulator cannot, and the
  control console would go on talking to a robot that is not there while the operator
  believes they are in a simulation. That is the one confusion this whole arrangement
  must not allow, so the port is checked and the run refuses rather than guessing.

  ## Options

      -Force        kill whatever holds the ports, without asking
      -NoBrowser    do not open the browsers
      -SkipAgent    do not start the agent backend
      -SkipDriver   do not touch WSL (a simulator is already running)

  The messages are ASCII on purpose: full-width characters and Chinese punctuation do
  not survive every PowerShell 5.1 code path, and mojibake in a launcher is worse than
  plain English. The Chinese guide lives in START.md.
#>

[CmdletBinding()]
param(
    [switch]$Force,
    [switch]$NoBrowser,
    [switch]$SkipAgent,
    [switch]$SkipDriver
)

$ErrorActionPreference = 'Continue'

# --------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------

. "$PSScriptRoot\_paths.ps1"
$PylibsWin   = Join-Path $env:USERPROFILE 'go2_pylibs'
$WebWin      = Join-Path $env:USERPROFILE 'go2_web'
$SimWebWin   = Join-Path $env:USERPROFILE 'sim_web'
$SimHelper   = 'go2_sim_driver_start.sh'

$DriverPort  = 8800
$AgentPort   = 8000
$SimWebPort  = 5180
$WebPort     = 5173

function Say([string]$t, [string]$c = 'Gray') { Write-Host $t -ForegroundColor $c }
function Head([string]$t) {
    Write-Host ''
    Write-Host ('=' * 66) -ForegroundColor DarkGray
    Write-Host "  $t" -ForegroundColor Cyan
    Write-Host ('=' * 66) -ForegroundColor DarkGray
}
function Fail([string]$t) { Say "  ERROR: $t" 'Red' }

function Test-Port([int]$Port) {
    try {
        $c = New-Object Net.Sockets.TcpClient
        $c.Connect('127.0.0.1', $Port)
        $c.Close()
        return $true
    } catch { return $false }
}

function Test-Http([string]$Url, [int]$TimeoutSec = 3) {
    try {
        $r = Invoke-WebRequest $Url -TimeoutSec $TimeoutSec -UseBasicParsing
        return ($r.StatusCode -ge 200 -and $r.StatusCode -lt 500)
    } catch { return $false }
}

function Wait-Http([string]$Url, [int]$Seconds = 60, [string]$Label = 'service') {
    for ($i = 1; $i -le $Seconds; $i++) {
        if (Test-Http $Url 3) { Say "  $Label ready after ${i}s" 'Green'; return $true }
        Start-Sleep -Seconds 1
    }
    Fail "$Label did not answer at $Url within ${Seconds}s"
    return $false
}

function Stop-Port([int]$Port, [string]$Label) {
    $conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if (-not $conns) { return }
    foreach ($c in $conns) {
        $p = Get-Process -Id $c.OwningProcess -ErrorAction SilentlyContinue
        if ($p) {
            Say "  stopping $Label (pid $($p.Id), $($p.ProcessName)) on port $Port" 'Yellow'
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        }
    }
    Start-Sleep -Seconds 2
}

function New-Window([string]$Title, [string]$Command) {
    $inner = "`$host.UI.RawUI.WindowTitle = '$Title'; $Command"
    $enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($inner))
    Start-Process -FilePath 'powershell.exe' `
        -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', $enc `
        | Out-Null
}

# --------------------------------------------------------------------------
# start
# --------------------------------------------------------------------------

Head 'Go2 simulator - one-click start'

if (-not (Test-Path $ProjectWin)) {
    Fail "project not found at $ProjectWin (is the WSL distro running?)"
    exit 2
}

# ---- port 8800 is the mutual-exclusion gate ------------------------------
if (-not $SkipDriver) {
    if (Test-Port $DriverPort) {
        $alreadySim = $false
        try {
            $h = Invoke-RestMethod "http://127.0.0.1:$DriverPort/health" -TimeoutSec 3
            $alreadySim = [bool]$h.sim
        } catch { }
        if ($alreadySim -and -not $Force) {
            Say '  port 8800 already serves a SIMULATOR -- reusing it' 'Green'
            $SkipDriver = $true
        } elseif ($Force) {
            Stop-Port $DriverPort 'driver'
        } else {
            Fail "port $DriverPort is already in use."
            Say '         If that is the REAL robot driver, stop it first:' 'Yellow'
            Say '           start_sim.cmd -Force    (kills it automatically)' 'Yellow'
            Say '         The real driver and the simulator must not both run:' 'Yellow'
            Say '         both bind the same port, and the console would keep' 'Yellow'
            Say '         driving a real dog while you believe it is virtual.' 'Yellow'
            exit 3
        }
    }
}

# ---- prerequisites -------------------------------------------------------
Head 'Checking prerequisites'

if (-not $SkipDriver) {
    if (-not (Test-Path $PylibsWin)) {
        Fail "python libs not found at $PylibsWin"
        exit 2
    }
    Say '  WSL python libs      OK' 'Green'
}
if (-not $SkipAgent) {
    Say '  agent dependencies   OK' 'Green'
}
if (-not (Test-Path (Join-Path $WebWin 'node_modules'))) {
    Fail "control UI dependencies missing: $WebWin\node_modules"
    Say '         Run: npm install  in that folder' 'Yellow'
    exit 2
}
Say '  control UI           OK' 'Green'
if (-not (Test-Path (Join-Path $SimWebWin 'node_modules'))) {
    Fail "simulator UI dependencies missing: $SimWebWin\node_modules"
    Say '         Run: npm install  in that folder' 'Yellow'
    exit 2
}
Say '  simulator UI         OK' 'Green'

# ---- simulated driver ----------------------------------------------------
if (-not $SkipDriver) {
    Head 'Starting the simulated driver (WSL, port 8800)'
    $helper = "$ProjectWsl/deploy/$SimHelper"
    & wsl.exe -e bash $helper
    if ($LASTEXITCODE -ne 0) {
        Fail "the WSL driver helper failed with code $LASTEXITCODE"
        exit 4
    }
    if (-not (Wait-Http "http://127.0.0.1:$DriverPort/health" 30 'simulated driver')) {
        exit 4
    }
    try {
        $h = Invoke-RestMethod "http://127.0.0.1:$DriverPort/health" -TimeoutSec 3
        if (-not $h.sim) {
            Fail 'port 8800 answered but does not report sim=true -- refusing to continue'
            exit 4
        }
        Say '  confirmed: sim=true' 'Green'
    } catch { }
} else {
    Say '  driver: skipped' 'DarkGray'
}

# ---- agent ---------------------------------------------------------------
if (-not $SkipAgent) {
    Head 'Starting the agent backend (port 8000)'
    if (Test-Port $AgentPort) {
        if ($Force) { Stop-Port $AgentPort 'agent' }
        else {
            Say '  port 8000 already in use -- reusing it' 'Yellow'
            $SkipAgent = $true
        }
    }
    if (-not $SkipAgent) {
        $cmd = "`$env:PYTHONPATH='$PylibsWin;$ProjectWin'; " +
               "Set-Location '$ProjectWin'; " +
               "py -3 -u -m apps.agent.main"
        New-Window 'go2 agent 8000' $cmd
        if (-not (Wait-Http "http://127.0.0.1:$AgentPort/health" 60 'agent')) {
            exit 5
        }
    }
}

# ---- web apps ------------------------------------------------------------
Head 'Starting the web apps (ports 5180 and 5173)'

foreach ($app in @(
    @{ Port = $SimWebPort; Dir = $SimWebWin; Title = 'go2 sim UI 5180'; Name = 'simulator UI' },
    @{ Port = $WebPort;    Dir = $WebWin;    Title = 'go2 control UI 5173'; Name = 'control UI' }
)) {
    if (Test-Port $app.Port) {
        if ($Force) { Stop-Port $app.Port $app.Name }
        else { Say "  port $($app.Port) already in use -- reusing it" 'Yellow'; continue }
    }
    $cmd = "Set-Location '$($app.Dir)'; npm.cmd run dev"
    New-Window $app.Title $cmd
    if (-not (Wait-Http "http://127.0.0.1:$($app.Port)/" 90 $app.Name)) { exit 6 }
}

# ---- done ----------------------------------------------------------------
Head 'All services are up'
Say "  simulator console  http://127.0.0.1:$SimWebPort/   (build the room, god view)" 'White'
Say "  control console    http://127.0.0.1:$WebPort/    (drive the virtual dog)" 'White'
Say "  simulated driver   http://127.0.0.1:$DriverPort/sim/catalog" 'DarkGray'
Say "  agent              http://127.0.0.1:$AgentPort/health" 'DarkGray'
Say ''
Say '  The control console shows a yellow SIMULATION banner.' 'Yellow'
Say '  If that banner is missing, you are NOT talking to the simulator.' 'Yellow'
Say '  Close each service window to stop that service.' 'DarkGray'

if (-not $NoBrowser) {
    Start-Process "http://127.0.0.1:$SimWebPort/" | Out-Null
    Start-Process "http://127.0.0.1:$WebPort/" | Out-Null
}

exit 0
