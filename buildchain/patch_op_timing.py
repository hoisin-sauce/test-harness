"""Add per-op HIP event timing to ggml-cuda (diagnostic build only).

Enable with GGML_OP_TIMING=<path.csv>. Writes a per-op-type table sorted by
total GPU time at process exit. Charts events are recorded around each
ggml_cuda_compute_forward() dispatch and accumulated after a single stream
sync at graph end, so it does not serialise the ops.

Requires a build with -DGGML_HIP_GRAPHS=OFF: events cannot be recorded inside
a HIP graph capture, and with graphs on the ops are not dispatched
individually after the first capture.
"""
import sys
from pathlib import Path

src = Path(sys.argv[1]) / "ggml" / "src" / "ggml-cuda" / "ggml-cuda.cu"
s = src.read_text(encoding="utf-8")

MARK = "GGML_OP_TIMING_IMPL"
if MARK in s:
    print("already patched")
    raise SystemExit(0)

BLOCK = r'''
// ---------------------------------------------------------------------------
// GGML_OP_TIMING_IMPL: per-op GPU timing (diagnostic builds only)
// ---------------------------------------------------------------------------
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>

namespace ggml_cuda_op_timing {
struct state {
    bool enabled  = false;
    bool inited   = false;
    const char * path = nullptr;
    std::mutex mu;
    std::unordered_map<std::string, double>    total_ms;
    std::unordered_map<std::string, long long> calls;
    std::vector<cudaEvent_t> starts;
    std::vector<cudaEvent_t> stops;
    std::vector<std::string> names;
};

static state & get() {
    static state s;
    if (!s.inited) {
        s.inited = true;
        const char * p = getenv("GGML_OP_TIMING");
        if (p && p[0]) {
            s.enabled = true;
            s.path    = p;
            atexit([] {
                state & st = get();
                std::lock_guard<std::mutex> lk(st.mu);
                FILE * f = fopen(st.path, "w");
                if (!f) return;
                std::vector<std::pair<std::string, double>> v(st.total_ms.begin(), st.total_ms.end());
                std::sort(v.begin(), v.end(),
                          [](const auto & a, const auto & b) { return a.second > b.second; });
                double total = 0.0;
                for (const auto & kv : v) total += kv.second;
                fprintf(f, "op,total_ms,share_pct,calls\n");
                for (const auto & kv : v) {
                    fprintf(f, "%s,%.3f,%.2f,%lld\n", kv.first.c_str(), kv.second,
                            100.0 * kv.second / (total > 0.0 ? total : 1.0),
                            st.calls[kv.first]);
                }
                fclose(f);
            });
        }
    }
    return s;
}

static void begin(cudaStream_t stream, const struct ggml_tensor * node) {
    state & st = get();
    if (!st.enabled) return;
    cudaEvent_t a = nullptr, b = nullptr;
    if (cudaEventCreate(&a) != cudaSuccess || cudaEventCreate(&b) != cudaSuccess) return;
    if (cudaEventRecord(a, stream) != cudaSuccess) { cudaEventDestroy(a); cudaEventDestroy(b); return; }
    std::lock_guard<std::mutex> lk(st.mu);
    st.starts.push_back(a);
    st.stops.push_back(b);
    st.names.emplace_back(ggml_op_name(node->op));
}

static void end(cudaStream_t stream) {
    state & st = get();
    if (!st.enabled || st.starts.empty()) return;
    std::lock_guard<std::mutex> lk(st.mu);
    if (cudaEventRecord(st.stops.back(), stream) != cudaSuccess) {
        cudaEventDestroy(st.starts.back()); cudaEventDestroy(st.stops.back());
        st.starts.pop_back(); st.stops.pop_back(); st.names.pop_back();
    }
}

static void flush(cudaStream_t stream) {
    state & st = get();
    if (!st.enabled) return;
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.starts.empty()) return;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return;
    for (size_t i = 0; i < st.starts.size(); ++i) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, st.starts[i], st.stops[i]) == cudaSuccess) {
            st.total_ms[st.names[i]] += ms;
            st.calls[st.names[i]] += 1;
        }
        cudaEventDestroy(st.starts[i]);
        cudaEventDestroy(st.stops[i]);
    }
    st.starts.clear(); st.stops.clear(); st.names.clear();
}
} // namespace ggml_cuda_op_timing
// ---------------------------------------------------------------------------

'''

anchor1 = "static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {"
if anchor1 not in s:
    print("anchor1 missing")
    raise SystemExit(2)
s = s.replace(anchor1, BLOCK + anchor1, 1)

anchor2 = "            bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);"
if anchor2 not in s:
    print("anchor2 missing")
    raise SystemExit(3)
s = s.replace(
    anchor2,
    "            ggml_cuda_op_timing::begin(cuda_ctx->stream(), node);\n"
    "            bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);\n"
    "            ggml_cuda_op_timing::end(cuda_ctx->stream());",
    1,
)

anchor3 = ("    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, "
           "cuda_graph_update_required, graph_key);\n\n    return GGML_STATUS_SUCCESS;")
if anchor3 not in s:
    print("anchor3 missing")
    raise SystemExit(4)
s = s.replace(
    anchor3,
    "    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, "
    "cuda_graph_update_required, graph_key);\n\n"
    "    ggml_cuda_op_timing::flush(cuda_ctx->stream());\n\n    return GGML_STATUS_SUCCESS;",
    1,
)

src.write_text(s, encoding="utf-8")
print("patched", src)
