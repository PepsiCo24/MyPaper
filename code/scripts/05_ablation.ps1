param([ValidateSet('DIOR','HRRSD')][string]$Dataset = 'DIOR')
$ErrorActionPreference = 'Stop'
$scriptName = if ($Dataset -eq 'DIOR') { '02_train_dior.ps1' } else { '03_train_hrrsd.ps1' }
foreach ($variant in 'no_conditional','no_scene','no_cbam','no_asff','no_context','no_ugsf','no_cir','no_interaction','no_regret','dense') {
    & (Join-Path $PSScriptRoot $scriptName) -Variant $variant
}
