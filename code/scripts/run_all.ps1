# Prepared data only. No automated test-set evaluation.
$ErrorActionPreference = 'Stop'
foreach ($variant in 'v2_control','no_scene','full','no_cbam','no_asff','no_context') {
    & (Join-Path $PSScriptRoot '02_train_dior.ps1') -Variant $variant
    & (Join-Path $PSScriptRoot '03_train_hrrsd.ps1') -Variant $variant
}
