$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms

$runner = Join-Path $PSScriptRoot 'target\release\livevi.exe'
if (-not (Test-Path -LiteralPath $runner -PathType Leaf)) {
    [System.Windows.Forms.MessageBox]::Show(
        "LiveVI has not been built yet.`n`nOpen PowerShell in this folder and run:`ncargo build --locked --release --bin livevi",
        'LiveVI', 'OK', 'Information'
    ) | Out-Null
    exit 1
}

$picker = New-Object System.Windows.Forms.OpenFileDialog
$picker.Title = 'Select your game executable'
$picker.Filter = 'Game executable (*.exe)|*.exe|All files (*.*)|*.*'
$picker.CheckFileExists = $true
try {
    if ($picker.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) { exit 0 }
    $gameExe = $picker.FileName
} finally {
    $picker.Dispose()
}

$env:VICTORY_GAME_DIR = Split-Path -Parent $gameExe
Push-Location $PSScriptRoot
try {
    & $runner run $gameExe --execute
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
