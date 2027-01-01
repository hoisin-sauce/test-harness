"""Apply the two local toolchain patches to a llama.cpp checkout (idempotent)."""
import re
import sys
from pathlib import Path

src = Path(sys.argv[1])
cmake_p = src / "ggml" / "src" / "ggml-hip" / "CMakeLists.txt"
value_p = src / "common" / "jinja" / "value.h"

block = (
    "if (WIN32 AND DEFINED ENV{ROCM_DEVICE_LIB_PATH})\n"
    '    add_compile_options("--rocm-device-lib-path=$ENV{ROCM_DEVICE_LIB_PATH}")\n'
    "endif()\n\n"
)

s = cmake_p.read_text(encoding="utf-8")
if "ROCM_DEVICE_LIB_PATH" not in s:
    needle = "ggml_add_backend_library(ggml-hip"
    if needle in s:
        s = s.replace(needle, block + needle, 1)
        cmake_p.write_text(s, encoding="utf-8")
        print("cmake: patched")
    else:
        print("cmake: needle missing -> manual check needed")
else:
    print("cmake: already patched")

if value_p.exists():
    v = value_p.read_text(encoding="utf-8")
    if "func_hptr_target" not in v:
        v = v.replace(
            "using func_hptr = value(const func_args &);",
            "using func_hptr = value(const func_args &);\n"
            "// clang rejects std::function<T>::target<U>() when U is a function type\n"
            "// (const is dropped from `const U*`). Query the decayed pointer instead.\n"
            "using func_hptr_target = value (*)(const func_args &);",
            1,
        )
        v = v.replace(".target<func_hptr>()", ".target<func_hptr_target>()")
        value_p.write_text(v, encoding="utf-8")
        print("jinja: patched")
    else:
        print("jinja: already patched")
else:
    print("jinja: value.h not present at this commit")
