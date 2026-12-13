# _paths.ps1 -- shared path resolution for the launchers.
#
# Dot-source it: `. "$PSScriptRoot\_paths.ps1"`. It defines $ProjectWin and
# $ProjectWsl.
#
# The repository lives on the WSL filesystem while these launchers run on
# Windows, so both path forms are needed. They used to be hardcoded strings in
# each launcher, which meant any move or rename broke all of them at once, with
# the failure showing up as "driver missing" or an unreadable PYTHONPATH.
# Deriving them from $PSScriptRoot keeps a relocated checkout working.

$ProjectWin = Split-Path -Parent $PSScriptRoot     # deploy/.. = repository root

function ConvertTo-WslPath([string]$winPath) {
    # \\wsl.localhost\<distro>\a\b  ->  /a/b
    if ($winPath.StartsWith('\\wsl.localhost\') -or $winPath.StartsWith('\\wsl$\')) {
        $parts = $winPath.TrimStart('\') -split '\\', 3
        if ($parts.Count -ge 3) { return '/' + ($parts[2] -replace '\\', '/') }
    }
    # C:\a\b  ->  /mnt/c/a/b
    if ($winPath -match '^[A-Za-z]:') {
        $drive = $winPath.Substring(0, 1).ToLower()
        $tail = $winPath.Substring(2).TrimStart('\')
        return '/mnt/' + $drive + '/' + ($tail -replace '\\', '/')
    }
    return $winPath
}

$ProjectWsl = ConvertTo-WslPath $ProjectWin
