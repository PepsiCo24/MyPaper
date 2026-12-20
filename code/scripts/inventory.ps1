#Requires -Version 5.1
<#
.SYNOPSIS
    Windows 实验机开跑前体检：扫描 paper 目录，输出体积 / 目录树 / 文件类型 / 数据集计数 / Python+GPU 环境。

.DESCRIPTION
    单文件脚本，双击或命令行运行即可。默认自动寻找 paper 目录（脚本上一级、当前目录、
    用户目录、各磁盘），找不到再用 -Root 指定。

    输出会同时打印到屏幕并写入 <paper>\docs\inventory.txt，最后给一张 OK/FAIL 结论表。

.PARAMETER Root
    paper 根目录。留空则自动查找。

.PARAMETER OutFile
    报告路径，默认 <Root>\docs\inventory.txt。

.PARAMETER Csv
    额外导出完整文件清单 <Root>\docs\inventory_files.csv（路径 / 字节数 / 修改时间）。

.PARAMETER MinBigMB
    “大文件”阈值，默认 200 MB。

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File .\inventory.ps1

.EXAMPLE
    .\inventory.ps1 -Root "E:\research\Paper" -Csv
#>
[CmdletBinding()]
param(
    [string]$Root = '',
    [string]$OutFile = '',
    [switch]$Csv,
    [int]$MinBigMB = 200
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

# ============================================================================
# 0. 定位 paper 目录
# ============================================================================
function Test-PaperRoot {
    param([string]$Path)
    if ([string]::IsNullOrWhiteSpace($Path)) { return $false }
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    $code = Join-Path (Join-Path $Path 'code') 'rsdet'
    $data = Join-Path $Path 'datasets'
    return ((Test-Path -LiteralPath $code) -and (Test-Path -LiteralPath $data))
}

function Find-PaperRoot {
    $candidates = New-Object 'System.Collections.Generic.List[string]'
    if ($PSScriptRoot) {
        $candidates.Add((Split-Path -Parent $PSScriptRoot))          # <paper>/code
        $candidates.Add((Split-Path -Parent (Split-Path -Parent $PSScriptRoot)))  # <paper>
    }
    $candidates.Add((Get-Location).Path)

    foreach ($c in $candidates) {
        if (Test-PaperRoot $c) { return (Resolve-Path -LiteralPath $c).Path }
    }

    Write-Host '未在脚本目录/当前目录找到 paper，正在用户目录下搜索…' -ForegroundColor Yellow
    $hit = Get-ChildItem -LiteralPath $env:USERPROFILE -Directory -Recurse -Depth 4 -ErrorAction SilentlyContinue |
           Where-Object { Test-PaperRoot $_.FullName } | Select-Object -First 1
    if ($hit) { return $hit.FullName }

    Write-Host '用户目录没找到，改为搜索各磁盘（可能要几分钟）…' -ForegroundColor Yellow
    foreach ($drv in (Get-PSDrive -PSProvider FileSystem)) {
        if ($null -eq $drv.Free) { continue }
        $hit = Get-ChildItem -LiteralPath $drv.Root -Directory -Recurse -Depth 4 -ErrorAction SilentlyContinue |
               Where-Object { Test-PaperRoot $_.FullName } | Select-Object -First 1
        if ($hit) { return $hit.FullName }
    }
    return $null
}

if ([string]::IsNullOrWhiteSpace($Root)) { $Root = Find-PaperRoot }
if ([string]::IsNullOrWhiteSpace($Root) -or -not (Test-Path -LiteralPath $Root)) {
    throw '找不到 paper 目录。请执行： .\inventory.ps1 -Root "C:\你的实际路径\Paper"'
}
$Root = (Resolve-Path -LiteralPath $Root).Path

if ([string]::IsNullOrWhiteSpace($OutFile)) { $OutFile = Join-Path $Root 'inventory.txt' }
$outDir = Split-Path -Parent $OutFile
if ([string]::IsNullOrWhiteSpace($outDir)) { $outDir = $Root }
if (-not (Test-Path -LiteralPath $outDir)) { New-Item -ItemType Directory -Force -Path $outDir | Out-Null }

$mplCache = Join-Path (Join-Path (Join-Path $Root 'code') '.cache') 'matplotlib'
if (-not (Test-Path -LiteralPath $mplCache)) { New-Item -ItemType Directory -Force -Path $mplCache | Out-Null }
$env:MPLCONFIGDIR = $mplCache

# ============================================================================
# 1. 输出辅助
# ============================================================================
$script:Lines = New-Object 'System.Collections.Generic.List[string]'
function Out-Line {
    param([string]$Text = '')
    Write-Host $Text
    $script:Lines.Add($Text)
}
function Out-Head { param([string]$Text) Out-Line ''; Out-Line ('== ' + $Text) }
function Format-Size {
    param([double]$Bytes)
    if ($Bytes -ge 1GB) { return ('{0:N2} GB' -f ($Bytes / 1GB)) }
    if ($Bytes -ge 1MB) { return ('{0:N1} MB' -f ($Bytes / 1MB)) }
    if ($Bytes -ge 1KB) { return ('{0:N0} KB' -f ($Bytes / 1KB)) }
    return ('{0:N0} B' -f $Bytes)
}

$skipDirs = @('.git', '.venv', '__pycache__', 'node_modules', '.mypy_cache', '.pytest_cache', '.cache')
$isWin = ($env:OS -eq 'Windows_NT')

# ============================================================================
# 2. 一次遍历（跳过 .git/.venv/__pycache__）
# ============================================================================
$files = New-Object 'System.Collections.Generic.List[object]'
$dirCount = 0
$stack = New-Object 'System.Collections.Stack'
$stack.Push($Root)
while ($stack.Count -gt 0) {
    $dir = [string]$stack.Pop()
    $dirCount++
    try {
        foreach ($sub in [IO.Directory]::EnumerateDirectories($dir)) {
            $leaf = [IO.Path]::GetFileName($sub)
            if ($skipDirs -contains $leaf) { continue }
            $stack.Push($sub)
        }
    } catch { }
    try {
        foreach ($f in [IO.Directory]::EnumerateFiles($dir)) {
            $name = [IO.Path]::GetFileName($f)
            if ($name -eq '.DS_Store' -or $name -eq 'Thumbs.db') { continue }
            try {
                $fi = New-Object System.IO.FileInfo($f)
                $files.Add([pscustomobject]@{
                    Rel    = $f.Substring($Root.Length).TrimStart('\', '/')
                    Length = [long]$fi.Length
                    Ext    = [IO.Path]::GetExtension($f).ToLowerInvariant()
                    MTime  = $fi.LastWriteTime
                })
            } catch { }
        }
    } catch { }
}

$totalBytes = ($files | Measure-Object -Property Length -Sum).Sum
if ($null -eq $totalBytes) { $totalBytes = 0 }

# ============================================================================
# 3. 概览
# ============================================================================
Out-Head ('概览  ({0:yyyy-MM-dd HH:mm:ss})' -f (Get-Date))
Out-Line ("根目录      : $Root")
Out-Line ("系统        : $([Environment]::OSVersion.VersionString)")
Out-Line ("PowerShell  : $($PSVersionTable.PSVersion)")
try {
    $di = New-Object System.IO.DriveInfo([IO.Path]::GetPathRoot($Root))
    Out-Line ("磁盘        : {0}  可用 {1} / 共 {2}（{3:P1} 已用）" -f `
        $di.Name, (Format-Size $di.AvailableFreeSpace), (Format-Size $di.TotalSize),
        (1 - $di.AvailableFreeSpace / $di.TotalSize))
} catch { }
Out-Line ("合计        : {0}，{1:N0} 个文件，{2:N0} 个目录" -f (Format-Size $totalBytes), $files.Count, $dirCount)

# ============================================================================
# 4. 顶层
# ============================================================================
Out-Head ('顶层（{0} 项）' -f (Get-ChildItem -LiteralPath $Root -Force | Measure-Object).Count)
foreach ($item in (Get-ChildItem -LiteralPath $Root -Force | Sort-Object Name)) {
    if ($item.PSIsContainer) {
        $size = ($files | Where-Object { $_.Rel -like ($item.Name + '\*') -or $_.Rel -like ($item.Name + '/*') } |
                 Measure-Object -Property Length -Sum).Sum
        if ($null -eq $size) { $size = 0 }
        Out-Line ('[目录] {0,-30} {1,10}    {2:yyyy-MM-dd HH:mm}' -f $item.Name, (Format-Size $size), $item.LastWriteTime)
    } else {
        Out-Line ('[文件] {0,-30} {1,10}    {2:yyyy-MM-dd HH:mm}' -f $item.Name, (Format-Size $item.Length), $item.LastWriteTime)
    }
}

# ============================================================================
# 5. 各一级目录体积
# ============================================================================
Out-Head '目录体积'
$groups = $files | Group-Object { ($_.Rel -split '[\\/]')[0] } |
          Sort-Object { ($_.Group | Measure-Object Length -Sum).Sum } -Descending
foreach ($g in $groups) {
    $sum = ($g.Group | Measure-Object -Property Length -Sum).Sum
    Out-Line ('{0,-24} {1,10}  {2,7:N0} 个文件' -f $g.Name, (Format-Size $sum), $g.Count)
}

# ============================================================================
# 6. 目录树（最多 3 层）
# ============================================================================
Out-Head '目录树（<=3 层，已排除 .git/.venv/__pycache__）'
Out-Line ((Split-Path -Leaf $Root) + '\')
function Show-Tree {
    param([string]$Path, [int]$Level)
    if ($Level -gt 3) { return }
    $children = Get-ChildItem -LiteralPath $Path -Directory -ErrorAction SilentlyContinue |
                Where-Object { $skipDirs -notcontains $_.Name } | Sort-Object Name
    foreach ($d in $children) {
        Out-Line (('  ' * $Level) + $d.Name + '\')
        Show-Tree -Path $d.FullName -Level ($Level + 1)
    }
}
Show-Tree -Path $Root -Level 1

# ============================================================================
# 7. 文件类型
# ============================================================================
Out-Head '文件类型（Top 15）'
$files | Group-Object Ext | Sort-Object Count -Descending | Select-Object -First 15 | ForEach-Object {
    $ext = if ($_.Name) { $_.Name } else { '(无扩展名)' }
    $sum = ($_.Group | Measure-Object -Property Length -Sum).Sum
    Out-Line ('{0,7:N0}  {1,-12} {2,10}' -f $_.Count, $ext, (Format-Size $sum))
}

# ============================================================================
# 8. 大文件
# ============================================================================
Out-Head ("大文件（> $MinBigMB MB）")
$big = @($files | Where-Object { $_.Length -ge ($MinBigMB * 1MB) } | Sort-Object Length -Descending | Select-Object -First 15)
if ($big.Count -eq 0) {
    Out-Line '（无）'
} else {
    foreach ($f in $big) { Out-Line ('{0,10}  {1}' -f (Format-Size $f.Length), $f.Rel) }
}

# ============================================================================
# 9. 数据集计数
# ============================================================================
Out-Head '数据集计数'
$dsStats = @{}
foreach ($f in $files) {
    if ($f.Rel -match '^datasets[\\/]([^\\/]+)[\\/]') {
        $ds = $Matches[1]
        if (-not $dsStats.ContainsKey($ds)) { $dsStats[$ds] = @{} }
        $e = if ($f.Ext) { $f.Ext.TrimStart('.') } else { 'other' }
        if (-not $dsStats[$ds].ContainsKey($e)) { $dsStats[$ds][$e] = 0 }
        $dsStats[$ds][$e]++
    }
}
function Get-DsCount {
    param([string]$Name, [string]$Ext)
    if ($dsStats.ContainsKey($Name) -and $dsStats[$Name].ContainsKey($Ext)) { return $dsStats[$Name][$Ext] }
    return 0
}
if ($dsStats.Count -eq 0) {
    Out-Line '（datasets 下没有文件）'
} else {
    Out-Line ('{0,-10} {1,9} {2,9} {3,9} {4,9}' -f '数据集', 'jpg', 'xml', 'txt', 'json')
    foreach ($ds in ($dsStats.Keys | Sort-Object)) {
        Out-Line ('{0,-10} {1,9:N0} {2,9:N0} {3,9:N0} {4,9:N0}' -f $ds,
            (Get-DsCount $ds 'jpg'), (Get-DsCount $ds 'xml'), (Get-DsCount $ds 'txt'), (Get-DsCount $ds 'json'))
    }
}

$hrrsdSets = @($files | Where-Object { $_.Rel -match '^datasets[\\/]HRRSD[\\/]ImageSets[\\/]Main[\\/].+\.txt$' }).Count

# ============================================================================
# 10. Git
# ============================================================================
Out-Head 'Git'
$git = Get-Command git.exe -ErrorAction SilentlyContinue
if (-not $git) { $git = Get-Command git -ErrorAction SilentlyContinue }
if ($git -and (Test-Path -LiteralPath (Join-Path $Root '.git'))) {
    & $git.Source -C $Root status -sb 2>&1 | Select-Object -First 10 | ForEach-Object { Out-Line ([string]$_) }
    Out-Line '--- 最近 5 次提交'
    & $git.Source -C $Root log --oneline -5 2>&1 | ForEach-Object { Out-Line ([string]$_) }
} else {
    Out-Line '（不是 git 仓库）'
}

# ============================================================================
# 11. Python 环境
# ============================================================================
Out-Head 'Python 环境'
$py = $null
foreach ($cand in @((Join-Path (Join-Path (Join-Path (Join-Path $Root 'code') '.venv') 'Scripts') 'python.exe'),
                    (Join-Path (Join-Path (Join-Path (Join-Path $Root 'code') '.venv') 'bin') 'python'))) {
    if (Test-Path -LiteralPath $cand) { $py = $cand; break }
}
if (-not $py) {
    $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if (-not $cmd) { $cmd = Get-Command python -ErrorAction SilentlyContinue }
    if ($cmd) { $py = $cmd.Source }
}
$cudaOk = $false
$gpuText = ''
if (-not $py) {
    Out-Line '（没找到 Python，跳过）'
} else {
    Out-Line ("解释器      : $py")
    $code = @'
import sys, importlib
print("Python      :", sys.version.split()[0])
mods = [("torch","torch"),("torchvision","torchvision"),("numpy","numpy"),("PIL","Pillow"),
        ("yaml","pyyaml"),("tqdm","tqdm"),("scipy","scipy"),("pycocotools","pycocotools"),
        ("cv2","opencv-python"),("matplotlib","matplotlib")]
for mod, name in mods:
    try:
        m = importlib.import_module(mod)
        print("%-16s OK     %s" % (name, getattr(m, "__version__", "-")))
    except Exception as e:
        print("%-16s 缺失   (%s)" % (name, type(e).__name__))
try:
    import torch
    print("CUDA        :", torch.cuda.is_available(), "| 设备数:", torch.cuda.device_count())
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print("  GPU%d      : %s, %.1f GB" % (i, torch.cuda.get_device_name(i),
                  torch.cuda.get_device_properties(i).total_memory / 1024**3))
except Exception as e:
    print("CUDA        : 检测失败", e)
'@
    $pyOut = & $py -c $code 2>&1
    $pyOut | ForEach-Object { Out-Line ([string]$_) }
    $gpuLine = $pyOut | Where-Object { $_ -like 'CUDA*' } | Select-Object -First 1
    if ($gpuLine -match 'True') { $cudaOk = $true }
    $gpuText = ($pyOut | Where-Object { $_ -like '  GPU*' } | Select-Object -First 1)
}

# ============================================================================
# 12. 硬件
# ============================================================================
Out-Head '硬件'
if ($isWin) {
    try {
        $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
        Out-Line ("CPU         : {0}（{1} 核 / {2} 线程）" -f $cpu.Name.Trim(), $cpu.NumberOfCores, $cpu.NumberOfLogicalProcessors)
    } catch { }
    try {
        $ram = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
        Out-Line ("内存        : {0:N1} GB" -f ($ram / 1GB))
    } catch { }
    $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    if (-not $smi) {
        $smiPath = Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'
        if (Test-Path -LiteralPath $smiPath) { $smi = Get-Item -LiteralPath $smiPath }
    }
    if ($smi) {
        Out-Line '--- nvidia-smi'
        & $smi.Source --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 |
            ForEach-Object { Out-Line ('  ' + [string]$_) }
    } else {
        Out-Line 'GPU         : 未找到 nvidia-smi（未装驱动 / 无独显）'
    }
} else {
    Out-Line ("平台        : {0}" -f [Environment]::OSVersion.VersionString)
}

# ============================================================================
# 13. 配置与脚本
# ============================================================================
Out-Head '训练配置与脚本'
$cfgDir = Join-Path (Join-Path $Root 'code') 'configs'
if (Test-Path -LiteralPath $cfgDir) {
    Get-ChildItem -LiteralPath $cfgDir -Filter '*.yaml' | Sort-Object Name | ForEach-Object { Out-Line ('  ' + $_.Name) }
} else {
    Out-Line '（无 code\configs）'
}
$scriptDir = Join-Path (Join-Path $Root 'code') 'scripts'
if (Test-Path -LiteralPath $scriptDir) {
    Out-Line '--- scripts'
    Get-ChildItem -LiteralPath $scriptDir | Sort-Object Name | ForEach-Object { Out-Line ('  ' + $_.Name) }
}

# ============================================================================
# 14. 结论
# ============================================================================
Out-Head '结论'
$checks = New-Object 'System.Collections.Generic.List[object]'
function Add-Check {
    param([string]$Item, $Actual, $Expect)
    $ok = ($Actual -eq $Expect)
    $checks.Add([pscustomobject]@{ 项目 = $Item; 实际 = $Actual; 期望 = $Expect; 结果 = $(if ($ok) { 'OK' } else { 'FAIL' }) })
}
Add-Check 'DIOR  jpg'        (Get-DsCount 'DIOR' 'jpg')   23463
Add-Check 'DIOR  xml'        (Get-DsCount 'DIOR' 'xml')   23463
Add-Check 'HRRSD jpg'        (Get-DsCount 'HRRSD' 'jpg')  21761
Add-Check 'HRRSD xml'        (Get-DsCount 'HRRSD' 'xml')  21761
Add-Check 'HRRSD ImageSets'  $hrrsdSets                   56

$table = $checks | Format-Table -AutoSize | Out-String
Write-Host $table
$table.TrimEnd() -split "`r?`n" | ForEach-Object { $script:Lines.Add($_) }
$fail = @($checks | Where-Object { $_.结果 -eq 'FAIL' })
if ($fail.Count -eq 0) {
    Out-Line '数据文件齐全，可以开始实验。'
} else {
    Out-Line ("有 {0} 项不达标，先检查对应数据集是否解压完整。" -f $fail.Count)
}
if ($cudaOk) {
    Out-Line "PyTorch 检测到 GPU：$($gpuText.Trim())"
} else {
    Out-Line 'PyTorch 未检测到 CUDA（CPU 版 torch 或没装驱动）。'
}

# ============================================================================
# 15. 落盘
# ============================================================================
Set-Content -LiteralPath $OutFile -Value $script:Lines -Encoding UTF8
Write-Host ''
Write-Host "报告已写入：$OutFile" -ForegroundColor Green

if ($Csv) {
    $csvPath = Join-Path $outDir 'inventory_files.csv'
    $files | Sort-Object Rel |
        Select-Object @{n = 'path'; e = { $_.Rel }},
                      @{n = 'bytes'; e = { $_.Length }},
                      @{n = 'modified'; e = { $_.MTime.ToString('yyyy-MM-dd HH:mm:ss') }} |
        Export-Csv -LiteralPath $csvPath -NoTypeInformation -Encoding UTF8
    Write-Host "文件清单已导出：$csvPath（$($files.Count) 行）" -ForegroundColor Green
}

if ($fail.Count -gt 0) { exit 1 }
exit 0
