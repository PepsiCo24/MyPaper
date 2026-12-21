param([ValidateSet('DIOR','HRRSD')][string]$Dataset = 'DIOR')
$ErrorActionPreference = 'Stop'
$scriptName = if ($Dataset -eq 'DIOR') { '02_train_dior.ps1' } else { '03_train_hrrsd.ps1' }
foreach ($variant in 'base','retinanet','ours_onestage','fasterrcnn','v2_control','full') {
    & (Join-Path $PSScriptRoot $scriptName) -Variant $variant
}
