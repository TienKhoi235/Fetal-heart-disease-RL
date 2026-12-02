# Check that the Kvasir images referenced by the October pilot manifests are present, then run two smoke tests.
# No training is performed.
$ErrorActionPreference = 'Stop'
$base = Split-Path $PSScriptRoot -Parent
$prepared = Join-Path $base 'datasets\kvasir_capsule\prepared\labelled_images'
$totalImages = (Get-ChildItem -LiteralPath $prepared -File -Filter '*.jpg' -Recurse).Count
if ($totalImages -ne 4266) { throw "Prepared image count differs: $totalImages" }
$manifestNames = @('latest_vg_small_run','grid_square_rl_pilot','hierarchical_grid_search','pilot_small_20261015')
foreach ($name in $manifestNames) {
    $manifest = Get-Content -LiteralPath (Join-Path $base "experiments\$name\manifest.json") -Raw | ConvertFrom-Json
    foreach ($item in $manifest.items) {
        if ([IO.Path]::IsPathRooted($item.path)) { throw "External image dependency: $($item.path)" }
        $resolved = [IO.Path]::GetFullPath((Join-Path $base $item.path))
        if (-not $resolved.StartsWith($prepared+'\',[StringComparison]::OrdinalIgnoreCase)) { throw "Invalid image path: $resolved" }
        if (-not (Test-Path -LiteralPath $resolved -PathType Leaf)) { throw "Missing image: $resolved" }
    }
    Write-Output "$name : $($manifest.items.Count) image paths OK"
}
& (Join-Path $base 'run.ps1') hierarchical_grid_search.py tests
if ($LASTEXITCODE -ne 0) { throw 'Hierarchy smoke test failed' }
& (Join-Path $base 'run.ps1') grid_square_rl_pilot.py tests
if ($LASTEXITCODE -ne 0) { throw 'Grid smoke test failed' }
Write-Output 'Data paths and smoke tests passed. No training performed.'
