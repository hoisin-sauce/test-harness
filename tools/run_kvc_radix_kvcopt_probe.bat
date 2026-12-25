@echo off
setlocal
set ROOT=Z:\ivy-harness\research\bench\whack-arch
set KVC_PROBE_EXE=%ROOT%\buildchain\build-hip-kvc-opt\bin\llama-server.exe
set KVC_PROBE_OUT=%ROOT%\buildchain\kvc_radix_kvcopt_probe.json
set KVC_PROBE_LOG=%ROOT%\buildchain\kvc_radix_kvcopt_probe.log
set KVC_PROBE_KVC=1
Z:\ivy-harness\research\.venv314\Scripts\python.exe -X utf8 "%ROOT%\tools\_kvc_radix_server_probe.py"
