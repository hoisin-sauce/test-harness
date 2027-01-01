"""Instrumentation v2: per-op timing with an optional synchronous mode.

Set GGML_OP_TIMING=<csv> to enable. Add GGML_OP_TIMING_SYNC=1 to measure each
op by host clock around a forced stream sync: slower, but immune to event
mispairing across concurrent streams / graph replays. That is the validation
mode for the event-based numbers.
"""
import sys
from pathlib import Path

src = Path(sys.argv[1]) / "ggml" / "src" / "ggml-cuda" / "ggml-cuda.cu"
s = src.read_text(encoding="utf-8")

MARK = "// GGML_OP_TIMING_IMPL"
if MARK not in s:
    print("marker missing - apply patch_op_timing.py first")
    raise SystemExit(2)
sep = "\n// ---------------------------------------------------------------------------\n\n"
end = s.find(sep, s.find(MARK))
if end < 0:
    print("block end missing")
    raise SystemExit(3)
start = s.find(MARK)

BLOCK = r'''// GGML_OP_TIMING_IMPL: per-op GPU timing (diagnostic builds only)
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>

#if defined(GGML_USE_HIP)
#define OPM_EVENT_CREATE  hipEventCreate
#define OPM_EVENT_RECORD  hipEventRecord
#define OPM_EVENT_ELAPSED hipEventElapsedTime
#define OPM_EVENT_DESTROY hipEventDestroy
#define OPM_STREAM_SYNC   hipStreamSynchronize
#else
#define OPM_EVENT_CREATE  cudaEventCreate
#define OPM_EVENT_RECORD  cudaEventRecord
#define OPM_EVENT_ELAPSED cudaEventElapsedTime
#define OPM_EVENT_DESTROY cudaEventDestroy
#define OPM_STREAM_SYNC   cudaStreamSynchronize
#endif

namespace ggml_cuda_op_timing {
struct state {
    bool enabled   = false;
    bool sync_mode = false;
    bool inited    = false;
    const char * path = nullptr;
    std::mutex mu;
    std::unordered_map<std::string, double>    total_ms;
    std::unordered_map<std::string, long long> calls;
    std::vector<cudaEvent_t> starts;
    std::vector<cudaEvent_t> stops;
    std::vector<std::string> names;
    std::string cur;
    std::chrono::steady_clock::time_point t0;
};

static std::string label(const struct ggml_tensor * node) {
    char lbl[256];
    snprintf(lbl, sizeof(lbl), "%s|%s[%lld,%lld,%lld,%lld]",
             ggml_op_name(node->op), node->name ? node->name : "",
             (long long) node->ne[0], (long long) node->ne[1],
             (long long) node->ne[2], (long long) node->ne[3]);
    return std::string(lbl);
}

static void dump_locked(state & st) {
    FILE * f = fopen(st.path, "w");
    if (!f) return;
    std::vector<std::pair<std::string, double>> v(st.total_ms.begin(), st.total_ms.end());
    std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.second > b.second; });
    double total = 0.0;
    for (const auto & kv : v) total += kv.second;
    fprintf(f, "op,total_ms,share_pct,calls\n");
    for (const auto & kv : v) {
        fprintf(f, "%s,%.3f,%.2f,%lld\n", kv.first.c_str(), kv.second,
                100.0 * kv.second / (total > 0.0 ? total : 1.0), st.calls[kv.first]);
    }
    fclose(f);
}

static state & get() {
    static state s;
    if (!s.inited) {
        s.inited = true;
        const char * p = getenv("GGML_OP_TIMING");
        if (p && p[0]) {
            s.enabled = true;
            s.path    = p;
            const char * sy = getenv("GGML_OP_TIMING_SYNC");
            s.sync_mode = sy && sy[0] == '1';
            atexit([] {
                state & st = get();
                std::lock_guard<std::mutex> lk(st.mu);
                dump_locked(st);
            });
        }
    }
    return s;
}

static void begin(cudaStream_t stream, const struct ggml_tensor * node) {
    state & st = get();
    if (!st.enabled) return;
    if (st.sync_mode) {
        st.cur = label(node);
        st.t0  = std::chrono::steady_clock::now();
        return;
    }
    cudaEvent_t a = nullptr, b = nullptr;
    if (OPM_EVENT_CREATE(&a) != 0 || OPM_EVENT_CREATE(&b) != 0) return;
    if (OPM_EVENT_RECORD(a, stream) != 0) { OPM_EVENT_DESTROY(a); OPM_EVENT_DESTROY(b); return; }
    std::lock_guard<std::mutex> lk(st.mu);
    st.starts.push_back(a);
    st.stops.push_back(b);
    st.names.push_back(st.cur.empty() ? label(node) : st.cur);
}

static void end(cudaStream_t stream) {
    state & st = get();
    if (!st.enabled) return;
    if (st.sync_mode) {
        OPM_STREAM_SYNC(stream);
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - st.t0).count();
        std::lock_guard<std::mutex> lk(st.mu);
        st.total_ms[st.cur] += ms;
        st.calls[st.cur]    += 1;
        dump_locked(st);
        return;
    }
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.starts.empty()) return;
    if (OPM_EVENT_RECORD(st.stops.back(), stream) != 0) {
        OPM_EVENT_DESTROY(st.starts.back());
        OPM_EVENT_DESTROY(st.stops.back());
        st.starts.pop_back(); st.stops.pop_back(); st.names.pop_back();
    }
}

static void flush(cudaStream_t stream) {
    state & st = get();
    if (!st.enabled) return;
    if (st.sync_mode) return;
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.starts.empty()) return;
    if (OPM_STREAM_SYNC(stream) != 0) return;
    for (size_t i = 0; i < st.starts.size(); ++i) {
        float ms = 0.0f;
        if (OPM_EVENT_ELAPSED(&ms, st.starts[i], st.stops[i]) == 0) {
            st.total_ms[st.names[i]] += ms;
            st.calls[st.names[i]] += 1;
        }
        OPM_EVENT_DESTROY(st.starts[i]);
        OPM_EVENT_DESTROY(st.stops[i]);
    }
    st.starts.clear(); st.stops.clear(); st.names.clear();
    dump_locked(st);
}
} // namespace ggml_cuda_op_timing
'''

s = s[:start] + BLOCK + s[end:]
src.write_text(s, encoding="utf-8")
print("installed sync-mode instrumentation")
