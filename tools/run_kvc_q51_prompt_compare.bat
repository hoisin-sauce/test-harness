@echo off
setlocal
set ROOT=Z:\ivy-harness\research\bench\whack-arch
set KVC_PROBE_EXE=%ROOT%\buildchain\build-hip-kvc-opt\bin\llama-server.exe
Z:\ivy-harness\research\.venv314\Scripts\python.exe -X utf8 "%ROOT%\tools\_kvc_q51_prompt_compare.py"
