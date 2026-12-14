#requires -Version 5.1
<#
.SYNOPSIS
    Sync this project into a Hugging Face Docker Space and push it.

.DESCRIPTION
    Clones the Space once, copies the project files into it (skipping secrets,
    virtualenvs, runtime storage and the project README so the Space keeps its
    own Docker metadata), then commits and pushes.

.EXAMPLE
    .\scripts\deploy_hf_space.ps1 -SpaceUrl https://huggingface.co/spaces/yourname/documind-rag
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$SpaceUrl,

    [string]$WorkDir = (Join-Path $env:TEMP "documind-hf-space"),

    # Delete the local clone first and start clean.
    [switch]$Fresh
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if ($Fresh -and (Test-Path -LiteralPath $WorkDir)) {
    Remove-Item -LiteralPath $WorkDir -Recurse -Force
}

if (-not (Test-Path (Join-Path $WorkDir ".git"))) {
    if (Test-Path -LiteralPath $WorkDir) {
        Remove-Item -LiteralPath $WorkDir -Recurse -Force
    }
    Write-Host "Cloning $SpaceUrl ..."
    git clone $SpaceUrl $WorkDir
    if ($LASTEXITCODE -ne 0) { throw "git clone failed. Check the Space URL." }
}

$excludeDirs = @(
    ".git", ".venv", "venv", "storage", "__pycache__",
    ".pytest_cache", ".ruff_cache", ".mypy_cache", ".streamlit", "scripts"
)
$excludeFiles = @(".env", "README.md")

Write-Host "Copying project files (the Space keeps its own README.md) ..."
$roboArgs = @($Root, $WorkDir, "/E", "/NFL", "/NDL", "/NJH", "/NJS", "/XD") +
    $excludeDirs + @("/XF") + $excludeFiles
& robocopy @roboArgs | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy failed with exit code $LASTEXITCODE" }

Push-Location $WorkDir
try {
    git add -A
    $staged = git diff --cached --name-only
    if (-not $staged) {
        Write-Host "Nothing to deploy - the Space is already up to date."
        return
    }
    git commit -m "Deploy DocuMind: FastAPI + Streamlit in one container"
    git push
    if ($LASTEXITCODE -ne 0) {
        throw "git push failed. Use your Hugging Face username and a WRITE access token as the password."
    }
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "Deployed. Open: $SpaceUrl"
