param(
    [string]$PackageRoot = "release\PDPL-FRD-github-clean",
    [string]$ZipPath = "release\PDPL-FRD-github-clean.zip"
)

$ErrorActionPreference = "Stop"

$repo = (Resolve-Path ".").Path
$packagePath = Join-Path $repo $PackageRoot
$zipFullPath = Join-Path $repo $ZipPath
$releaseDir = Split-Path -Parent $zipFullPath

if (-not (Test-Path $releaseDir)) {
    New-Item -ItemType Directory -Path $releaseDir | Out-Null
}

if (Test-Path $packagePath) {
    Remove-Item -LiteralPath $packagePath -Recurse -Force
}
New-Item -ItemType Directory -Path $packagePath | Out-Null

$rootFiles = @(
    "README.md",
    "requirements.txt",
    "requirements-server.txt",
    "SERVER_ENV_INSTALL_README.md",
    "train.py",
    "evaluate.py",
    "run_baselines.py"
)

foreach ($file in $rootFiles) {
    if (Test-Path $file) {
        Copy-Item -LiteralPath $file -Destination $packagePath
    }
}

$dirs = @(
    "pdpl_frd",
    "scripts"
)

foreach ($dir in $dirs) {
    if (Test-Path $dir) {
        Copy-Item -LiteralPath $dir -Destination $packagePath -Recurse
    }
}

if (Test-Path "experiments\configs") {
    New-Item -ItemType Directory -Path (Join-Path $packagePath "experiments") -Force | Out-Null
    Copy-Item -LiteralPath "experiments\configs" -Destination (Join-Path $packagePath "experiments") -Recurse
}

$gitignore = @"
# Python
__pycache__/
*.py[cod]
*.pyo
*.pyd
.pytest_cache/
.mypy_cache/
.ruff_cache/
.ipynb_checkpoints/

# Local environments
.venv/
venv/
env/
*.egg-info/

# Experiment artifacts
data/
outputs/
logs/
results/
figures/
experiments/splits/

# Large archives and checkpoints
*.zip
*.tar
*.tar.gz
*.pt
*.pth
*.ckpt
*.bin
*.safetensors

# OS / editor
.DS_Store
Thumbs.db
.idea/
.vscode/
"@
$gitignore | Set-Content -LiteralPath (Join-Path $packagePath ".gitignore") -Encoding UTF8

$contents = @"
# PDPL-FRD GitHub Clean Package

This package contains the runnable source code, experiment scripts, configuration files, and dependency files.

Excluded from this clean GitHub package:
- `data/`
- `outputs/`
- `logs/`
- `results/`
- `figures/`
- `experiments/splits/`
- local caches such as `__pycache__/`
- large archives/checkpoints

The full local experiment artifacts remain in the original project directory:
`$repo`

To reproduce experiments, restore/download datasets separately, then follow `README.md` and the scripts under `scripts/`.
"@
$contents | Set-Content -LiteralPath (Join-Path $packagePath "PACKAGE_CONTENTS.md") -Encoding UTF8

Get-ChildItem -Path $packagePath -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force

if (Test-Path $zipFullPath) {
    Remove-Item -LiteralPath $zipFullPath -Force
}
Compress-Archive -Path $packagePath -DestinationPath $zipFullPath -Force

$files = Get-ChildItem -Path $packagePath -Recurse -File
$size = ($files | Measure-Object Length -Sum).Sum

Write-Output "PackageFolder=$packagePath"
Write-Output "ZipPath=$zipFullPath"
Write-Output ("FileCount={0}" -f $files.Count)
Write-Output ("PackageSizeMB={0:N2}" -f ($size / 1MB))
Write-Output ("ZipSizeMB={0:N2}" -f ((Get-Item $zipFullPath).Length / 1MB))
