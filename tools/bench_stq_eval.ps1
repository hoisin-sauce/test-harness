# STQ-converted vs baseline: quality (perplexity) + speed (llama-bench) on the RX 9060 XT.
# Runs INSIDE a gpuq job (GPU work). Usage:
#   gpuq run --name stq-eval --cwd Z:\ivy-harness\research\bench -- \
#     powershell -ExecutionPolicy Bypass -File whack-arch\tools\bench_stq_eval.ps1 \
#       -Baseline <base.gguf> -Stq <stq.gguf> -Out whack-arch\buildchain\stq_bench\eval.json
param(
    [Parameter(Mandatory = $true)][string]$Baseline,
    [Parameter(Mandatory = $true)][string]$Stq,
    [string]$Out = 'Z:\ivy-harness\research\bench\whack-arch\buildchain\stq_bench\eval.json',
    [string]$Wiki = 'Z:\ivy-harness\research\bench\whack-arch\models\eval\wikitext-2-raw\wiki.test.raw',
    [string]$Bundle = 'Z:\ivy-harness\research\bench\whack-arch\buildchain\build-hip-basalt-bundle',
    [int]$Chunks = 512
)
$ErrorActionPreference = 'Continue'
$root = 'Z:\ivy-harness\research\bench\whack-arch\buildchain\stq_bench'
New-Item -ItemType Directory -Force -Path $root | Out-Null
$result = [ordered]@{
    baseline = $Baseline; stq = $Stq; chunks = $Chunks; wiki = $Wiki
    ppl = @{}; bench = @{}
}

foreach ($pair in @(@('baseline', $Baseline), @('stq', $Stq))) {
    $name, $model = $pair
    Write-Host "=== $name : perplexity ($Chunks chunks) ==="
    $log = Join-Path $root "$name-ppl.log"
    $pplOut = & "$Bundle\llama-perplexity.exe" -m $model -ngl 99 -fa on -c 2048 -b 2048 `
        -t 8 --chunks $Chunks -f $Wiki 2>&1 | Tee-Object -FilePath $log
    $pplLine = ($pplOut | Select-String 'Estimated model perplexity').Line
    $kldLine = ($pplOut | Select-String 'KLD').Line
    Write-Host $pplLine
    Write-Host $kldLine
    $result.ppl[$name] = @{ raw = ($pplOut | Out-String) }

    Write-Host "=== $name : llama-bench ==="
    $blog = Join-Path $root "$name-bench.log"
    $benchOut = & "$Bundle\llama-bench.exe" -m $model -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 `
        -p 2048 -n 128 -r 2 2>&1 | Tee-Object -FilePath $blog
    Write-Host ($benchOut | Out-String)
    $result.bench[$name] = @{ raw = ($benchOut | Out-String) }
}

$json = $result | ConvertTo-Json -Depth 6
New-Item -ItemType Directory -Force -Path (Split-Path $Out) | Out-Null
$json | Out-File -FilePath $Out -Encoding utf8
Write-Host "WROTE $Out"
