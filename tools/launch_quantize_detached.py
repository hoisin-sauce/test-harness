"""Launch llama-quantize fully detached (DETACHED_PROCESS) so opencode-shell or
scheduler restarts cannot kill it. Writes quantize.log in stq_bench.
Usage: python tools/launch_quantize_detached.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "buildchain" / "stq_bench"
EXE = ROOT / "buildchain" / "build-hip-basalt-bundle" / "llama-quantize.exe"
IMAT = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "imatrix_unsloth.gguf"
TYPES = BENCH / "stq_tensor_types.txt"
INP = BENCH / "qwen4-35b-stq-fp16.gguf"
OUT = BENCH / "qwen4-35b-stq-iq2.gguf"
LOG = BENCH / "quantize.log"


def main() -> None:
    if OUT.exists():
        OUT.unlink()
    nthreads = sys.argv[1] if len(sys.argv) > 1 else "3"
    cmd = [str(EXE), "--allow-requantize", "--imatrix", str(IMAT),
           "--tensor-type-file", str(TYPES), str(INP), str(OUT), "IQ2_XXS", nthreads]
    log = open(LOG, "w", encoding="utf-8", errors="replace")
    # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB
    # (breakaway so a shell/Job Object restart cannot kill the quantize)
    flags = 0x00000008 | 0x00000200 | 0x01000000
    try:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                             creationflags=flags, close_fds=True)
    except OSError:
        flags &= ~0x01000000
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                             creationflags=flags, close_fds=True)
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        # BELOW_NORMAL_PRIORITY_CLASS so the quantize does not throttle the machine
        k32.SetPriorityClass(ctypes.c_void_p(p._handle), 0x00004000)
        # cap at 3 cores (0,1,2): at most 37.5% CPU on an 8-logical-CPU box
        k32.SetProcessAffinityMask(ctypes.c_void_p(p._handle), ctypes.c_size_t(0x7))
    except Exception as exc:
        print("priority/affinity set failed:", exc)
    print("launched quantize PID", p.pid, "threads", nthreads, "(cores 0-2, below normal)")


if __name__ == "__main__":
    main()
