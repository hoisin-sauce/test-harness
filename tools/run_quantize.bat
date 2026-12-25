@echo off
setlocal
set ROOT=Z:\ivy-harness\research\bench\whack-arch
set EXE=%ROOT%\buildchain\build-hip-basalt-bundle\llama-quantize.exe
set IMAT=%ROOT%\models\qwen4-35b-a3b-iq2xxs\imatrix_unsloth.gguf
set TYPES=%ROOT%\buildchain\stq_bench\stq_tensor_types.txt
set IN=%ROOT%\buildchain\stq_bench\qwen4-35b-stq-fp16.gguf
set OUT=%ROOT%\buildchain\stq_bench\qwen4-35b-stq-iq2.gguf
set LOG=%ROOT%\buildchain\stq_bench\quantize.log
"%EXE%" --allow-requantize --imatrix "%IMAT%" --tensor-type-file "%TYPES%" "%IN%" "%OUT%" IQ2_XXS > "%LOG%" 2>&1
echo QUANTIZE_EXIT=%ERRORLEVEL%>> "%LOG%"
