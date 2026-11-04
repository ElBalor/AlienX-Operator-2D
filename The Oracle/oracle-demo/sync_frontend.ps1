$ErrorActionPreference = "Stop"
$source = Join-Path $PSScriptRoot "web\public"
$destination = Join-Path $PSScriptRoot "public"
New-Item -ItemType Directory -Force -Path $destination | Out-Null
Copy-Item -Path (Join-Path $source "*") -Destination $destination -Recurse -Force
Write-Host "Synced editable frontend from web\public to public\."
