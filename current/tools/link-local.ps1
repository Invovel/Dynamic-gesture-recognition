# Run from any working directory. Never replace an existing folder or link.
$ErrorActionPreference = 'Stop'
$current = Split-Path $PSScriptRoot
$workspace = Split-Path $current
foreach ($name in 'Database','Models','References','build') {
    $source = Join-Path $workspace $name
    $link = Join-Path $current $name
    if (!(Test-Path -LiteralPath $source -PathType Container)) {throw "Missing $source"}
    $entry = Get-Item -LiteralPath $link -Force -ErrorAction SilentlyContinue
    if (!$entry) {
        $entry = New-Item -ItemType Junction -Path $link -Target $source
    }
    if ($entry.LinkType -ne 'Junction' -or $entry.LinkTarget -ne $source) {
        throw "Inspect existing path manually: $link"
    }
    Write-Output "$link -> $source"
}
