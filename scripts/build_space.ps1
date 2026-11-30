$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$BackendDir = Join-Path $RepoRoot "backend"
$ModelChempropDir = Join-Path $RepoRoot "model\chemprop"
$SpaceDir = Join-Path $RepoRoot "space_deploy"

# Recreate space_deploy/ from scratch
if (Test-Path $SpaceDir) {
    Remove-Item -Path $SpaceDir -Recurse -Force
}
New-Item -ItemType Directory -Path $SpaceDir | Out-Null

# Copy backend files into flat layout
foreach ($file in @("README.md", "main.py", "models.json", "requirements.txt")) {
    Copy-Item -Path (Join-Path $BackendDir $file) -Destination (Join-Path $SpaceDir $file) -Force
}

# Copy model/chemprop excluding __pycache__ and *.pyc
$DestChemprop = Join-Path $SpaceDir "chemprop"
Copy-Item -Path $ModelChempropDir -Destination $DestChemprop -Recurse -Force
Get-ChildItem -Path $DestChemprop -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
Get-ChildItem -Path $DestChemprop -Recurse -File -Filter "*.pyc" | Remove-Item -Force

# Transform backend/Dockerfile for flat layout + HF uid 1000 + HF_CACHE_DIR=/tmp/hf
$DockerfileSrc = Get-Content -Path (Join-Path $BackendDir "Dockerfile") -Raw
$DockerfileDst = $DockerfileSrc `
    -replace "COPY backend/requirements\.txt /app/requirements\.txt", "COPY requirements.txt /app/requirements.txt" `
    -replace "COPY model/chemprop /app/chemprop", "COPY chemprop /app/chemprop" `
    -replace "COPY backend /app", "COPY . /app" `
    -replace "HF_CACHE_DIR=/tmp/hf_cache", "HF_CACHE_DIR=/tmp/hf" `
    -replace "EXPOSE 7860", "RUN useradd -m -u 1000 user && chmod -R a+rX /app`n`nUSER user`n`nEXPOSE 7860"

Set-Content -Path (Join-Path $SpaceDir "Dockerfile") -Value $DockerfileDst -NoNewline

Write-Host "space_deploy/ built successfully at: $SpaceDir"
