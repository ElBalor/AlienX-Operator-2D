$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$pythonCommand = Get-Command python -ErrorAction Stop
$pythonPath = $pythonCommand.Source
$gpuReport = & $pythonPath -c "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable'; p=torch.cuda.get_device_properties(0); print(f'{p.name} | {p.total_memory / (1024**3):.2f} GB VRAM | PyTorch {torch.__version__}')"
if ($LASTEXITCODE -ne 0) {
    throw "The selected Python does not have a working CUDA-enabled PyTorch install. Activate your Oracle CUDA environment, then run this launcher again."
}
Write-Host "Oracle local GPU: $gpuReport" -ForegroundColor Cyan

$env:PYTHONPATH = $PSScriptRoot
$serverLog = Join-Path $PSScriptRoot "oracle-local-server.log"
$serverErrorLog = Join-Path $PSScriptRoot "oracle-local-server-error.log"
$server = Start-Process -FilePath $pythonPath `
    -ArgumentList @("-u", "-m", "uvicorn", "api.app:app", "--host", "127.0.0.1", "--port", "7860") `
    -WorkingDirectory $PSScriptRoot `
    -RedirectStandardOutput $serverLog `
    -RedirectStandardError $serverErrorLog `
    -WindowStyle Hidden `
    -PassThru

try {
    $ready = $false
    for ($attempt = 0; $attempt -lt 90; $attempt++) {
        Start-Sleep -Seconds 1
        if ($server.HasExited) { break }
        try {
            $health = Invoke-RestMethod -Uri "http://127.0.0.1:7860/api/health" -TimeoutSec 2
            if ($health.status -eq "ready") { $ready = $true; break }
        } catch { }
    }
    if (-not $ready) {
        Get-Content -LiteralPath $serverErrorLog -Tail 35 -ErrorAction SilentlyContinue
        throw "Oracle did not become ready. Check oracle-local-server-error.log."
    }

    Write-Host "Loaded checkpoint epoch $($health.checkpoint_epoch) on $($health.gpu_name) ($($health.gpu_memory_gb) GB VRAM)." -ForegroundColor Green
    Write-Host "Opening http://127.0.0.1:7860 — leave this launcher open while you test." -ForegroundColor Green
    Start-Process "http://127.0.0.1:7860"
    Write-Host "Press Enter here to stop the local model server." -ForegroundColor Yellow
    [void](Read-Host)
}
finally {
    if (-not $server.HasExited) {
        Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue
    }
}
