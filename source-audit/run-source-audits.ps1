param(
    [string]$NjordPython,
    [string]$MatchedDir
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$workspace = Split-Path -Parent $PSScriptRoot
if (-not $NjordPython) {
    $NjordPython = Join-Path $workspace '05-njord-2605.15470/.venv/Scripts/python.exe'
}
if (-not $MatchedDir) {
    $MatchedDir = Join-Path $workspace 'followup/2605.15470/results/main/rows_0-5m'
}
python -B (Join-Path $PSScriptRoot 'gist_public_sources.py') --output (Join-Path $PSScriptRoot 'gist_public_sources.json')
& $NjordPython -B (Join-Path $PSScriptRoot 'njord_observation_sources.py') --matched-dir $MatchedDir --output (Join-Path $PSScriptRoot 'njord_observation_sources.json')
