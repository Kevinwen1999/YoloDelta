param(
    [double]$ActualPixelsPerCount = 1,
    [double]$CalibratedPixelsPerCount = 1,
    [double]$ResponseTimeSeconds = 0.08,
    [double]$ResponseDelayMs = 0,
    [double]$TransportDelayMs = 1,
    [double]$ObservationDelayMs = 12,
    [double]$VelocityAlpha = 0.23,
    [double]$CadenceMs = 16,
    [double]$InitialErrorPx = 400,
    [double]$RateHz = 165,
    [string]$Output,
    [string]$Executable,
    [switch]$AssertStable
)
$ErrorActionPreference = 'Stop'
if ($CadenceMs -le 0) { throw 'Cadence must be positive.' }
$frames = [Math]::Max(20, [int][Math]::Ceiling(1600 / $CadenceMs))
$portRoot = Split-Path $PSScriptRoot -Parent
if (!$Executable) { $Executable = Join-Path $portRoot 'build/vs2022-x64/Release/delta_control_response.exe' }
if (!(Test-Path -LiteralPath $Executable)) { throw 'Build delta_control_response in Release first.' }
if (!$Output) { $Output = Join-Path $portRoot ('benchmark-results/fast-engage-' + [guid]::NewGuid().ToString('N')) }
if (Test-Path -LiteralPath $Output) { throw 'Use a new output directory to retain previous evidence.' }
New-Item -ItemType Directory -Path $Output | Out-Null
$Output = (Resolve-Path -LiteralPath $Output).Path
$runtime = [ordered]@{
    calibrated_control_enable = $true
    pid_enable = $true
    display_rate_servo_enable = $true
    tracking_strategy = 6
    calibrated_pixels_per_count_x = $CalibratedPixelsPerCount
    calibrated_pixels_per_count_y = $CalibratedPixelsPerCount
    calibrated_response_time_s = $ResponseTimeSeconds
    calibrated_response_delay_ms = $ResponseDelayMs
    predictive_pid_velocity_alpha = $VelocityAlpha
    display_rate_servo_hz = $RateHz
}
$configPath = Join-Path $Output 'runtime.json'
$runtime | ConvertTo-Json | Set-Content -LiteralPath $configPath -Encoding UTF8
$provenance = [ordered]@{
    executable = (Resolve-Path -LiteralPath $Executable).Path
    executable_sha256 = (Get-FileHash -LiteralPath $Executable -Algorithm SHA256).Hash
    actual_pixels_per_count = $ActualPixelsPerCount
    transport_delay_ms = $TransportDelayMs
    observation_delay_ms = $ObservationDelayMs
    cadence_ms = $CadenceMs
    frames = $frames
    initial_error_px = $InitialErrorPx
    detection = 'perfect stationary single target; no recoil; acquisition gates disabled'
}
$provenance | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Output 'provenance.json') -Encoding UTF8
$runPath = Join-Path $Output 'run.json'
& $Executable --output $runPath --config $configPath --gain $ActualPixelsPerCount --speed 0 `
    --initial-error $InitialErrorPx --frames $frames --cadence-ms $CadenceMs `
    --delay-ms $ObservationDelayMs --transport-delay-ms $TransportDelayMs | Out-Null
if ($LASTEXITCODE) { throw 'Control response simulation failed.' }
& (Join-Path $PSScriptRoot 'measure-engage.ps1') -Run $runPath `
    -Output (Join-Path $Output 'acquisition.json') -AssertStable:$AssertStable
if ($AssertStable -and $LASTEXITCODE) { exit $LASTEXITCODE }
