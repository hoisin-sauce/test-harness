# Full STQ serving pipeline once the pack is on disk:
#   1. sha/structure sanity via the converter's --check-expert on real blobs
#   2. decode experts -> fp16 GGUF (~65 GB, streamed)
#   3. llama-quantize: experts -> baseline-identical types (IQ2_XXS gate/up, IQ2_XS down),
#      every other tensor passes through bit-identical
#   4. quality + speed A/B vs the IQ2_XXS baseline (bench_stq_eval.ps1, GPU job)
# Usage:
#   powershell -ExecutionPolicy Bypass -File whack-arch\tools\stq_serve_pipeline.ps1
param(
    [string]$Pack = 'Z:\ivy-harness\research\bench\whack-arch\models\qwen4-35b-a3b-iq2xxs\STQ\Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt',
    [string]$Work = 'Z:\ivy-harness\research\bench\whack-arch\buildchain\stq_bench',
    [string]$Python = 'Z:\ivy-harness\research\.venv314\Scripts\python.exe',
    [string]$Bundle = 'Z:\ivy-harness\research\bench\whack-arch\buildchain\build-hip-basalt-bundle',
    [string]$Converter = 'Z:\ivy-harness\research\bench\whack-arch\tools\basalt_stq_to_gguf.py',
    [string]$EvalScript = 'Z:\ivy-harness\research\bench\whack-arch\tools\bench_stq_eval.ps1',
    [string]$Baseline = 'Z:\ivy-harness\research\bench\whack-arch\models\qwen4-35b-a3b-iq2xxs\UD-IQ2_XXS\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf',
    [int]$Workers = 12
)
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force -Path $Work | Out-Null

Write-Host '=== 1. check-expert on real pack blobs (decode vs float64 oracle) ==='
& $Python $Converter --pack "$Pack" --check-expert "0:0,0:1,20:100,39:255"
if ($LASTEXITCODE -ne 0) { throw 'check-expert failed' }

Write-Host '=== 2. decode -> fp16 GGUF ==='
$fp16 = Join-Path $Work 'qwen4-35b-stq-fp16.gguf'
& $Python $Converter --pack "$Pack" --out "$fp16" --workers $Workers
if ($LASTEXITCODE -ne 0) { throw 'conversion failed' }

Write-Host '=== 3. llama-quantize (experts only; rest passes through) ==='
$quant = Join-Path $Work 'qwen4-35b-stq-iq2.gguf'
& "$Bundle\llama-quantize.exe" --allow-requantize `
    --tensor-type ffn_gate_exps=IQ2_XXS --tensor-type ffn_up_exps=IQ2_XXS --tensor-type ffn_down_exps=IQ2_XS `
    $fp16 $quant F32
if ($LASTEXITCODE -ne 0) { throw 'quantize failed' }
"quantized: {0:N2} GiB" -f ((Get-Item $quant).Length / 1GB) | Write-Host

Write-Host '=== 4. quality + speed A/B — submit as a gpuq job (GPU work stays in the queue) ==='
Write-Host "gpuq submit --notify --name stq-eval --timeout 10800 --cwd Z:\ivy-harness\research\bench -- powershell -ExecutionPolicy Bypass -File $EvalScript -Baseline $Baseline -Stq $quant -Out $Work\eval.json"
Write-Host 'PIPELINE_STEPS_1_3_DONE (submit the printed gpuq command next)'
