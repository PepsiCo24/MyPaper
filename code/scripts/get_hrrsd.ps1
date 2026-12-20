#Requires -Version 5.1
<#
.SYNOPSIS
    HRRSD (TGRS-HRRSD) 数据集：Windows 下一键解压 / 归位 / 校验。

.DESCRIPTION
    适配“已经从百度网盘下好”的情况。脚本会自动判断 Source 目录里的内容：

      * 如果里面有 JpegImages / JPEGImages 文件夹（已解压的图）→ 直接复制这些 jpg
      * 否则自动找 *.rar / *.zip（如 JPEGImages-1.rar ~ -3.rar）→ 用 7-Zip 解压
      * 两者都没有，且没给 -Source → 从 Kaggle 公开镜像下载（9.33 GB，可断点续传）

    标注 XML / ImageSets / labels 从官方 GitHub 仓库补全（21,761 个 XML），
    已有则跳过。最后统一整理成：

      <Root>\OPT2017\JPEGImages\00001.jpg ...   (21,761)
      <Root>\OPT2017\Annotations\00001.xml ...  (21,761)
      <Root>\OPT2017\ImageSets\Main\*.txt
      <Root>\OPT2017\labels\00001.txt ...
      <Root>\hrrsd_report.txt

.PARAMETER Root
    组装后的目标目录，默认 %USERPROFILE%\Datasets\HRRSD。路径尽量短。

.PARAMETER Source
    百度网盘下载得到的那个文件夹（里面是 Dataset-OPT2017-JPEGImages 之类的内容）。

.PARAMETER ImagesArchive
    直接指定压缩包（.rar/.zip，可多个），优先于 -Source。

.PARAMETER Proxy
    HTTP 代理，例如 http://127.0.0.1:7890（只影响 GitHub/Kaggle 下载）。

.PARAMETER SkipImages / -SkipAnnotations
    只处理其中一半。

.PARAMETER Force
    跳过磁盘空间检查与字节数校验。

.EXAMPLE
    .\Get-HRRSD.ps1 -Root D:\Datasets\HRRSD -Source "D:\Baidu\Dataset-OPT2017-JPEGImages"

.EXAMPLE
    .\Get-HRRSD.ps1 -Root D:\Datasets\HRRSD -ImagesArchive "D:\dl\JPEGImages-1.rar","D:\dl\JPEGImages-2.rar","D:\dl\JPEGImages-3.rar"

.NOTES
    解压 RAR 需要 7-Zip（winget install --id 7zip.7zip -e）或已安装的 WinRAR。
    建议把目标目录加入 Windows Defender 排除项，2 万多个小文件会快很多。
#>
[CmdletBinding()]
param(
    [string]   $Root = (Join-Path -Path $env:USERPROFILE -ChildPath 'Datasets\HRRSD'),
    [string]   $Source,
    [string[]] $ImagesArchive = @(),
    [string]   $KaggleDataset = 'haashaatif/tgrshrrsd-dataset',
    [string]   $Repo = 'CrazyStoneonRoad/TGRS-HRRSD-Dataset',
    [string]   $RepoBranch = 'master',
    [string]   $Proxy,
    [switch]   $SkipImages,
    [switch]   $SkipAnnotations,
    [switch]   $KeepArchives,
    [switch]   $Force
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$global:LASTEXITCODE = 0

$script:ExpectImages   = 21761
$script:ExpectXml      = 21761
$script:ExpectTrain    = 5401
$script:ExpectVal      = 5417
$script:ExpectTest     = 10943
$script:ExpectTrainval = 10818
$script:ImageZipBytes  = 9328813741

$script:CurlExe  = $null
$script:TarExe   = $null
$script:SevenZip = $null
$script:UnRar    = $null

function Write-Step { param([string]$Text) Write-Host "`n==> $Text" -ForegroundColor Cyan }
function Write-Ok   { param([string]$Text) Write-Host "    [OK] $Text" -ForegroundColor Green }
function Write-Note { param([string]$Text) Write-Host "    [..] $Text" -ForegroundColor DarkGray }
function Write-Bad  { param([string]$Text) Write-Host "    [!!] $Text" -ForegroundColor Yellow }

function Get-FreeGB {
    param([string]$Path)
    try {
        $rootOfPath = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($Path))
        if ([string]::IsNullOrWhiteSpace($rootOfPath)) { return $null }
        return [math]::Round((New-Object System.IO.DriveInfo($rootOfPath)).AvailableFreeSpace / 1GB, 1)
    } catch { return $null }
}

# --------------------------------------------------------------- 下载（可续传）
function Get-RemoteFile {
    param([string]$Url, [string]$Path, [long]$Bytes = 0, [string]$Label = '')

    if ([string]::IsNullOrWhiteSpace($Label)) { $Label = Split-Path -Path $Path -Leaf }

    if ($Bytes -gt 0 -and (Test-Path -LiteralPath $Path)) {
        $have = (Get-Item -LiteralPath $Path).Length
        if ($have -eq $Bytes) { Write-Ok "$Label 已完整（$([math]::Round($have / 1GB, 2)) GB）"; return }
        if ($have -gt $Bytes) { Write-Bad "$Label 比预期大，删除重下"; Remove-Item -LiteralPath $Path -Force }
    }

    for ($attempt = 1; $attempt -le 3; $attempt++) {
        $curlArgs = @('--location', '--fail', '--progress-bar', '--retry', '5', '--retry-delay', '5',
                      '--retry-connrefused', '--connect-timeout', '30', '--output', $Path)
        if ($Proxy) { $curlArgs = @('--proxy', $Proxy) + $curlArgs }
        if (Test-Path -LiteralPath $Path) { $curlArgs = @('--continue-at', '-') + $curlArgs }
        $curlArgs += $Url

        & $script:CurlExe @curlArgs
        $code = $LASTEXITCODE
        if ($code -ne 0) { Write-Bad "curl 退出码 $code（第 $attempt 次）"; Start-Sleep -Seconds 5; continue }
        if ($Bytes -le 0) { Write-Ok "$Label 下载完成"; return }

        $have = (Get-Item -LiteralPath $Path).Length
        if ($have -eq $Bytes) { Write-Ok "$Label 下载完成（$([math]::Round($have / 1GB, 2)) GB）"; return }
        Write-Bad "大小不符：$have / $Bytes（第 $attempt 次），续传"
    }
    throw "下载失败：$Url`n  可以手动下载放到 $Path 后重跑本脚本。"
}

# ------------------------------------------------------------------- 解压辅助
function Expand-ZipFast {
    param([string]$Zip, [string]$Destination)
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    if ($script:TarExe) {
        & $script:TarExe '-xf' $Zip '-C' $Destination
        if ($LASTEXITCODE -ne 0) { throw "解压失败：$Zip" }
    } else {
        Expand-Archive -LiteralPath $Zip -DestinationPath $Destination -Force
    }
}

function Expand-Rar {
    param([string]$Archive, [string]$Destination)
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    if ($script:SevenZip) {
        & $script:SevenZip 'x' $Archive "-o$Destination" '-y' | Out-Null
        if ($LASTEXITCODE -ge 2) { throw "7-Zip 解压失败（$LASTEXITCODE）：$Archive" }
        return
    }
    if ($script:UnRar) {
        & $script:UnRar 'x' '-y' $Archive "$Destination\" | Out-Null
        if ($LASTEXITCODE -ge 2) { throw "UnRAR 解压失败（$LASTEXITCODE）：$Archive" }
        return
    }
    throw "解压 RAR 需要 7-Zip 或 WinRAR：winget install --id 7zip.7zip -e"
}

function Expand-AnyArchive {
    param([string]$Archive, [string]$Destination)
    $ext = [IO.Path]::GetExtension($Archive).ToLowerInvariant()
    if ($ext -eq '.zip') { Expand-ZipFast -Zip $Archive -Destination $Destination }
    else { Expand-Rar -Archive $Archive -Destination $Destination }
}

function Copy-JpgInto {
    param([string]$Source, [string]$Destination)
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    & robocopy $Source $Destination '*.jpg' /S /MT:16 /NFL /NDL /NJH /NJS /NP /R:2 /W:2 | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy 复制图像失败，退出码 $LASTEXITCODE" }
}

function Move-JpgInto {
    param([string]$Source, [string]$Destination)
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    & robocopy $Source $Destination '*.jpg' /MOV /S /MT:16 /NFL /NDL /NJH /NJS /NP /R:2 /W:2 | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy 移动图像失败，退出码 $LASTEXITCODE" }
}

function Find-JpgFolder {
    param([string]$Path)
    foreach ($name in @('JpegImages', 'JPEGImages', 'jpegimages', 'jpgimages')) {
        $d = Join-Path -Path $Path -ChildPath $name
        if (Test-Path -LiteralPath $d) {
            if (@(Get-ChildItem -LiteralPath $d -Filter '*.jpg' -File -ErrorAction SilentlyContinue).Count -gt 0) {
                return (Get-Item -LiteralPath $d).FullName
            }
        }
    }
    $hit = Get-ChildItem -LiteralPath $Path -Directory -Recurse -ErrorAction SilentlyContinue |
           Where-Object { $_.Name -match '^jpe?g_?images$' } |
           Select-Object -First 3
    foreach ($h in $hit) {
        if (@(Get-ChildItem -LiteralPath $h.FullName -Filter '*.jpg' -File -ErrorAction SilentlyContinue).Count -gt 0) {
            return $h.FullName
        }
    }
    return $null
}

# =============================================================================
#  0. 环境检查
# =============================================================================
if ($SkipImages -and $SkipAnnotations) { throw '不能同时 -SkipImages 和 -SkipAnnotations。' }

$Root = [IO.Path]::GetFullPath($Root)
Write-Step "目标目录：$Root"
New-Item -ItemType Directory -Force -Path $Root | Out-Null
if ($Root.Length -gt 120) { Write-Bad "路径长度 $($Root.Length)，建议换短路径（如 D:\Data\HRRSD）。" }

$curlCmd = Get-Command curl.exe -ErrorAction SilentlyContinue
if (-not $curlCmd) { throw '找不到 curl.exe（Windows 10 1803+ 自带）。' }
$script:CurlExe = $curlCmd.Source

$tarCmd = Get-Command tar.exe -ErrorAction SilentlyContinue
if ($tarCmd) { $script:TarExe = $tarCmd.Source }

$sevenZipCandidates = New-Object 'System.Collections.Generic.List[string]'
if ($env:ProgramFiles)        { $sevenZipCandidates.Add((Join-Path $env:ProgramFiles '7-Zip\7z.exe')) }
if (${env:ProgramFiles(x86)}) { $sevenZipCandidates.Add((Join-Path ${env:ProgramFiles(x86)} '7-Zip\7z.exe')) }
if ($env:LOCALAPPDATA)        { $sevenZipCandidates.Add((Join-Path $env:LOCALAPPDATA 'Programs\7-Zip\7z.exe')) }
foreach ($c in $sevenZipCandidates) { if (Test-Path -LiteralPath $c) { $script:SevenZip = $c; break } }
if (-not $script:SevenZip) {
    $z = Get-Command 7z.exe -ErrorAction SilentlyContinue
    if ($z) { $script:SevenZip = $z.Source }
}
if (-not $script:SevenZip) {
    foreach ($c in @("$env:ProgramFiles\WinRAR\UnRAR.exe", "${env:ProgramFiles(x86)}\WinRAR\UnRAR.exe", "$env:ProgramFiles\WinRAR\WinRAR.exe")) {
        if ($c -and (Test-Path -LiteralPath $c)) { $script:UnRar = $c; break }
    }
}

if ($Source -and -not (Test-Path -LiteralPath $Source)) { throw "找不到 -Source 目录：$Source" }
if (-not $Source -and $ImagesArchive.Count -eq 0 -and -not $SkipImages) {
    $freeGB = Get-FreeGB $Root
    if ($null -ne $freeGB) {
        Write-Note "可用空间：$freeGB GB（从 Kaggle 下载时峰值约需 19 GB）"
        if ($freeGB -lt 20 -and -not $Force) { throw "磁盘空间不足：$freeGB GB，至少预留 20 GB，或加 -Force。" }
    }
}

# ---- 已经完成的步骤直接跳过 -------------------------------------------------
$optDir = Join-Path $Root 'OPT2017'
$annDir = Join-Path $optDir 'Annotations'
$imgDir = Join-Path $optDir 'JPEGImages'
$annReady = (Test-Path -LiteralPath $annDir) -and (@(Get-ChildItem -LiteralPath $annDir -Filter '*.xml' -File).Count -eq $script:ExpectXml)
$imgReady = (Test-Path -LiteralPath $imgDir) -and (@(Get-ChildItem -LiteralPath $imgDir -Filter '*.jpg' -File).Count -eq $script:ExpectImages)
if ($annReady) { Write-Ok "已有 $($script:ExpectXml) 个 XML，跳过标注" }
if ($imgReady) { Write-Ok "已有 $($script:ExpectImages) 张 JPG，跳过图像" }

# =============================================================================
#  1. 标注 XML / ImageSets / labels（官方 GitHub 仓库）
# =============================================================================
if (-not $SkipAnnotations -and -not $annReady) {
    Write-Step '补齐标注（官方仓库，约 110 MB）'

    $repoZip = Join-Path $Root 'TGRS-HRRSD-Dataset.zip'
    if (Test-Path -LiteralPath $repoZip) { Remove-Item -LiteralPath $repoZip -Force }

    $urls = @("https://codeload.github.com/$Repo/zip/refs/heads/$RepoBranch",
              "https://codeload.github.com/$Repo/zip/HEAD")
    $ok = $false
    foreach ($url in $urls) {
        if (Test-Path -LiteralPath $repoZip) { Remove-Item -LiteralPath $repoZip -Force }
        try { Get-RemoteFile -Url $url -Path $repoZip -Label 'annotations.zip'; $ok = $true; break }
        catch { Write-Bad "下载失败：$url" }
    }
    if (-not $ok) { throw '标注仓库下载失败，请检查网络或用 -Proxy。' }

    $tmp = Join-Path $Root '_repo_tmp'
    if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force }
    Expand-ZipFast -Zip $repoZip -Destination $tmp

    $top = @(Get-ChildItem -LiteralPath $tmp -Directory)
    if ($top.Count -lt 1) { throw '仓库压缩包结构异常。' }
    $src = Join-Path $top[0].FullName 'OPT2017'
    if (-not (Test-Path -LiteralPath $src)) { throw '仓库里找不到 OPT2017。' }

    & robocopy $src $optDir /E /XF 'README.md' /NFL /NDL /NJH /NJS /NP /R:2 /W:2 | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "复制标注失败（robocopy $LASTEXITCODE）。" }

    Remove-Item -LiteralPath $tmp -Recurse -Force
    if (-not $KeepArchives) { Remove-Item -LiteralPath $repoZip -Force }
    Write-Ok "$((Get-ChildItem -LiteralPath $annDir -Filter '*.xml' -File).Count) 个 XML 就绪"
}

# =============================================================================
#  2. 图像：本地文件夹 / 压缩包 / Kaggle
# =============================================================================
if (-not $SkipImages -and -not $imgReady) {
    $imgTmp = Join-Path $Root '_images_tmp'
    if (Test-Path -LiteralPath $imgTmp) { Remove-Item -LiteralPath $imgTmp -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $imgTmp | Out-Null

    $usedFolder = $false

    if ($ImagesArchive.Count -gt 0) {
        Write-Step '解压指定压缩包'
        foreach ($a in $ImagesArchive) {
            if (-not (Test-Path -LiteralPath $a)) { throw "找不到压缩包：$a" }
            Write-Note "解压 $(Split-Path $a -Leaf)"
            Expand-AnyArchive -Archive $a -Destination $imgTmp
        }
    }
    elseif ($Source) {
        Write-Step "扫描本地文件夹：$Source"
        $found = Find-JpgFolder -Path $Source
        if ($found) {
            Write-Ok "发现已解压图像目录：$found"
            Write-Note "直接复制（不改动原文件）"
            Copy-JpgInto -Source $found -Destination $imgDir
            $usedFolder = $true
        }
        else {
            $archives = @(Get-ChildItem -LiteralPath $Source -File -ErrorAction SilentlyContinue |
                          Where-Object { $_.Extension -in '.rar', '.zip' } | Sort-Object Name)
            if ($archives.Count -eq 0) {
                $archives = @(Get-ChildItem -LiteralPath $Source -File -Recurse -Depth 1 -ErrorAction SilentlyContinue |
                              Where-Object { $_.Extension -in '.rar', '.zip' } | Sort-Object Name)
            }
            if ($archives.Count -eq 0) { throw "在 $Source 里既没找到 JpegImages 文件夹，也没找到 rar/zip。" }

            Write-Ok "找到 $($archives.Count) 个压缩包"
            foreach ($a in $archives) {
                Write-Note "解压 $($a.Name)"
                try { Expand-AnyArchive -Archive $a.FullName -Destination $imgTmp }
                catch {
                    if ($archives.Count -gt 1 -and $a.Name -match '\.part[2-9]\d*\.rar$|\.r\d\d$') {
                        Write-Bad "跳过 $($a.Name)（分卷后续部分）"
                    } else { throw }
                }
            }
        }
    }
    else {
        Write-Step '从 Kaggle 下载图像（约 9.33 GB，可续传）'
        $zip = Join-Path $Root 'hrrsd_images.zip'
        $expected = 0
        if (-not $Force) { $expected = $script:ImageZipBytes }
        Get-RemoteFile -Url "https://www.kaggle.com/api/v1/datasets/download/$KaggleDataset" -Path $zip -Bytes $expected -Label 'images.zip'
        Expand-ZipFast -Zip $zip -Destination $imgTmp
        if (-not $KeepArchives) { Remove-Item -LiteralPath $zip -Force; Write-Note '已删除 images.zip' }
    }

    if (-not $usedFolder) {
        $src = Find-JpgFolder -Path $imgTmp
        if (-not $src) { $src = $imgTmp }   # 扁平结构
        Write-Step "归位图像 → $imgDir"
        Move-JpgInto -Source $src -Destination $imgDir
        Remove-Item -LiteralPath $imgTmp -Recurse -Force -ErrorAction SilentlyContinue
    }
    else {
        Remove-Item -LiteralPath $imgTmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# =============================================================================
#  3. 校验
# =============================================================================
Write-Step '校验'

$setsDir = Join-Path $optDir 'ImageSets\Main'
$xml = @(Get-ChildItem -LiteralPath $annDir -Filter '*.xml' -File -ErrorAction SilentlyContinue)
$jpg = @(Get-ChildItem -LiteralPath $imgDir -Filter '*.jpg' -File -ErrorAction SilentlyContinue)

$imgIds = New-Object 'System.Collections.Generic.HashSet[string]'
foreach ($f in $jpg) { [void]$imgIds.Add($f.BaseName) }

$missing = New-Object 'System.Collections.Generic.List[string]'
if (-not $SkipImages) {
    foreach ($f in $xml) { if (-not $imgIds.Contains($f.BaseName)) { $missing.Add($f.BaseName) } }
}

$splits = @{}
foreach ($s in @('train', 'val', 'test', 'trainval')) {
    $f = Join-Path $setsDir "$s.txt"
    if (Test-Path -LiteralPath $f) { $splits[$s] = @(Get-Content -LiteralPath $f | Where-Object { $_.Trim() -ne '' }).Count }
    else { $splits[$s] = -1 }
}

$rows = New-Object 'System.Collections.Generic.List[object]'
function Add-Row {
    param([string]$Item, $Actual, $Expected)
    $status = 'FAIL'
    if ($Expected -lt 0) { $status = 'n/a' }
    elseif ($Actual -eq $Expected) { $status = 'OK' }
    $rows.Add([pscustomobject]@{ 项目 = $Item; 实际 = $Actual; 期望 = $Expected; 结果 = $status })
}
Add-Row 'JPEG 图像'     $jpg.Count            $(if ($SkipImages) { -1 } else { $script:ExpectImages })
Add-Row 'XML 标注'     $xml.Count            $(if ($SkipAnnotations) { -1 } else { $script:ExpectXml })
Add-Row 'train.txt'    $splits['train']      $(if ($SkipAnnotations) { -1 } else { $script:ExpectTrain })
Add-Row 'val.txt'      $splits['val']        $(if ($SkipAnnotations) { -1 } else { $script:ExpectVal })
Add-Row 'test.txt'     $splits['test']       $(if ($SkipAnnotations) { -1 } else { $script:ExpectTest })
Add-Row 'trainval.txt' $splits['trainval']   $(if ($SkipAnnotations) { -1 } else { $script:ExpectTrainval })

$report = Join-Path $Root 'hrrsd_report.txt'
$lines = New-Object 'System.Collections.Generic.List[string]'
$lines.Add("HRRSD 校验报告  $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')")
$lines.Add("目录: $Root")
$lines.Add('')
$table = $rows | Format-Table -AutoSize | Out-String
Write-Host $table
$lines.Add($table)

if ($SkipImages) {
    Write-Note '已跳过图像，未做 XML↔JPG 一致性检查'
    $lines.Add('已跳过图像，未做 XML↔JPG 一致性检查')
}
elseif ($missing.Count -gt 0) {
    Write-Bad "有 $($missing.Count) 个 XML 没有同名 JPG，例如：$($missing[0..([Math]::Min(4, $missing.Count - 1))] -join ', ')"
    $lines.Add("缺失图像：$($missing.Count) 个")
} else {
    Write-Ok '每个 XML 都有同名 JPG'
    $lines.Add('每个 XML 都有同名 JPG')
}

$failed = @($rows | Where-Object { $_.结果 -eq 'FAIL' })
if ($failed.Count -gt 0) { Write-Bad "校验未通过：$($failed.Count) 项" } else { Write-Ok '校验通过' }

$totalGB = [math]::Round(((Get-ChildItem -LiteralPath $Root -Recurse -File -ErrorAction SilentlyContinue |
            Measure-Object -Property Length -Sum).Sum) / 1GB, 2)
$lines.Add('')
$lines.Add("总大小: $totalGB GB")
Set-Content -LiteralPath $report -Value $lines -Encoding UTF8

Write-Host ''
Write-Host "完成。数据目录：$optDir" -ForegroundColor Green
Write-Host "校验报告：$report" -ForegroundColor Green

if ($failed.Count -gt 0) { exit 1 }
exit 0
