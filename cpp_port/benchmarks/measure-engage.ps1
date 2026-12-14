param(
    [Parameter(Mandatory)][string]$Run,
    [double]$WindowMs = 1000,
    [double]$TolerancePx = 2,
    [double]$OvershootLimitPx = 12,
    [int]$CrossingLimit = 2,
    [string]$Output,
    [switch]$AssertStable
)
$ErrorActionPreference = 'Stop'
$data = Get-Content -LiteralPath $Run -Raw | ConvertFrom-Json
if ($data.speed_px_s -ne 0 -or $data.initial_error_px -eq 0) {
    throw 'Engage measurement requires a stationary target and a nonzero initial error.'
}
if ($WindowMs -le 0 -or $TolerancePx -le 0) { throw 'Window and tolerance must be positive.' }
$start = [double]$data.samples[0].time_ms
$direction = [Math]::Sign([double]$data.initial_error_px)
$events = @((@($data.samples) + @($data.movements)) |
    Where-Object { $_.time_ms -ge $start -and $_.time_ms -le $start + $WindowMs } |
    Sort-Object time_ms)
$sign = 0
$crossings = 0
$overshoot = 0.0
$firstNear = $null
$lastOutside = -1
for ($i = 0; $i -lt $events.Count; ++$i) {
    $errorPx = [double]$events[$i].error_px * $direction
    $overshoot = [Math]::Max($overshoot, -$errorPx)
    $next = 0
    if ($errorPx -gt $TolerancePx) { $next = 1 }
    if ($errorPx -lt -$TolerancePx) { $next = -1 }
    if ($next -ne 0) {
        if ($sign -ne 0 -and $next -ne $sign) { ++$crossings }
        $sign = $next
        $lastOutside = $i
    } elseif ($null -eq $firstNear) {
        $firstNear = $events[$i].time_ms - $start
    }
}
$settled = $null
if ($lastOutside + 1 -lt $events.Count) { $settled = $events[$lastOutside + 1].time_ms - $start }
$summary = [ordered]@{
    scope = 'stationary_target_acquisition_including_first_500ms'
    run = (Resolve-Path -LiteralPath $Run).Path
    initial_error_px = $data.initial_error_px
    window_ms = $WindowMs
    tolerance_px = $TolerancePx
    overshoot_px = $overshoot
    crossings_outside_tolerance = $crossings
    first_within_tolerance_ms = $firstNear
    settling_time_within_window_ms = $settled
    observed_span_ms = $events[-1].time_ms - $start
    settled_within_window = $null -ne $settled
    overshoot_limit_px = $OvershootLimitPx
    crossing_limit = $CrossingLimit
    passes_wobble_gate = $overshoot -le $OvershootLimitPx -and $crossings -le $CrossingLimit
}
$json = $summary | ConvertTo-Json
if ($Output) { [System.IO.File]::WriteAllText($Output, $json) }
$json
if ($AssertStable -and !$summary.passes_wobble_gate) { exit 1 }
