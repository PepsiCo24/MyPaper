# Prepared data only. No automated test-set evaluation.
$ErrorActionPreference = 'Stop'
foreach ($variant in 'full','base','fasterrcnn','retinanet','ours_onestage','v2_control','no_conditional','no_scene','no_cbam','no_asff','no_context','no_ugsf','no_cir','no_interaction','no_regret','dense') {
    & (Join-Path $PSScriptRoot '02_train_dior.ps1') -Variant $variant
    & (Join-Path $PSScriptRoot '03_train_hrrsd.ps1') -Variant $variant
}
