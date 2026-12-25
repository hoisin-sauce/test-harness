# Pin the running llama-quantize process (first found) to cores 0,1,2 (37.5% of 8 logical CPUs max).
$p = Get-Process llama-quantize -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $p) { Write-Host 'no llama-quantize process'; exit 1 }
$p.ProcessorAffinity = [IntPtr]7   # bits 0..2
Start-Sleep -Milliseconds 300
$p = Get-Process -Id $p.Id
Write-Host "PID $($p.Id) affinity = $($p.ProcessorAffinity) (cores 0,1,2), threads $($p.Threads.Count)"
