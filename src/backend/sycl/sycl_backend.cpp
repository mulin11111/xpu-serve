#include "backend/sycl/sycl_backend.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include "backend/sycl/attention/sycl_attention_paths.h"
#include "backend/sycl/attention/sycl_qsa.h"
#include "backend/sycl/attention/sycl_qsa_index.h"
#include "backend/sycl/core/sycl_elementwise.h"
#include "backend/sycl/core/sycl_replay.h"
#include "backend/sycl/encoder/sycl_conv.h"
#include "backend/sycl/gemm/block/sycl_block_kernels.h"
#include "backend/sycl/gemm/sycl_matmul.h"
#include "backend/sycl/moe/sycl_expert_matmul.h"
#include "backend/sycl/sycl_kernels.h"
#include "graph/elementwise_groups.h"
#include "quant/quant.h"
#include "util/error.h"
#include "util/half.h"
#include "util/log.h"

namespace xs {

namespace {

using graph::kL;
using graph::kT;
using graph::Node;
using graph::OpKind;
using graph::Value;
using sycl_be::half;

constexpr size_t kAlign = 256;

size_t align_up(size_t n) {
    return (n + kAlign - 1) & ~(kAlign - 1);
}

// XS_SYCL_TIMELINE=<file>: every run but a program's first appends the device start and end of each op's last kernel
// to <file> (tools/sycl_timeline.py reads it); the queues then record timestamps. Empty: off.
std::string timeline_path() {
    const char* v = std::getenv("XS_SYCL_TIMELINE");
    return v != nullptr ? std::string(v) : std::string();
}

std::vector<sycl::device> gpu_devices() {
    // A timeline takes an event of every op from queues that record timestamps. Over oneAPI 2026.2's Level Zero V2
    // adapter that lost the device within a few timed steps (Qwen3.8-27B on two Arc Pro B60s, every run; the process
    // then spun in the driver's free at exit); over the legacy adapter the same runs complete. The runtime picks its
    // adapter when it first lists the platforms, here, unless the environment names one already.
    if (!timeline_path().empty() && std::getenv("SYCL_UR_USE_LEVEL_ZERO_V2") == nullptr) {
        ::setenv("SYCL_UR_USE_LEVEL_ZERO_V2", "0", 0);
        log::info("sycl: XS_SYCL_TIMELINE runs over the legacy Level Zero adapter (SYCL_UR_USE_LEVEL_ZERO_V2=0)");
    }
    std::vector<sycl::device> out;
    for (const sycl::platform& p : sycl::platform::get_platforms()) {
        if (p.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        log::debug("sycl: platform ", p.get_info<sycl::info::platform::name>());
        for (const sycl::device& d : p.get_devices(sycl::info::device_type::gpu))
            out.push_back(d);
    }
    return out;
}

bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && *v != '\0' && std::string(v) != "0";
}

// Live USM device allocations of this process (all sessions), for out-of-memory reports.
std::atomic<size_t> g_device_bytes{0};  // sycl_device_bytes()

// Bytes as GiB with one decimal, for messages.
std::string gib(int64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f", static_cast<double>(bytes) / static_cast<double>(int64_t{1} << 30));
    return buf;
}
std::atomic<size_t> g_device_buffers{0};

// Bytes as MiB with one decimal, for messages.
std::string mib(int64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f", static_cast<double>(bytes) / static_cast<double>(int64_t{1} << 20));
    return buf;
}

// This process's live allocations on one device, against what the device holds. Level Zero hands out more device
// memory than there is and then loses the device (UR_RESULT_ERROR_DEVICE_LOST, every session on it gone) at the
// first kernel that touches memory it cannot place: an allocation past the limit is refused here instead.
struct DeviceTally {
    std::atomic<size_t> bytes{0};
    std::atomic<size_t> buffers{0};
    size_t limit = 0;  // global_mem_size less 1/128 for the driver's own (kernels, command lists)
    std::string name;
};

DeviceTally& tally(const sycl::device& d) {
    static std::mutex mutex;
    static std::unordered_map<sycl::device, std::unique_ptr<DeviceTally>> all;
    const std::lock_guard lock(mutex);
    std::unique_ptr<DeviceTally>& t = all[d];
    if (t == nullptr) {
        t = std::make_unique<DeviceTally>();
        const size_t total = d.get_info<sycl::info::device::global_mem_size>();
        t->limit = total - total / 128;
        t->name = d.get_info<sycl::info::device::name>();
    }
    return *t;
}

// One USM device allocation. The owner makes sure the queue no longer uses it before it goes away.
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(sycl::queue& q, size_t bytes) : q_(&q), bytes_(bytes) {
        if (bytes == 0) return;
        DeviceTally& t = tally(q.get_device());
        XS_CHECK(t.bytes.load() + bytes <= t.limit, "sycl: out of device memory: ", bytes >> 20, " MiB more on ",
                 t.name, " than the ", t.limit >> 20, " MiB it holds (", t.bytes.load() >> 20, " MiB already in ",
                 t.buffers.load(), " buffers)");
        ptr_ = sycl::malloc_device(bytes, q);
        XS_CHECK(ptr_ != nullptr, "sycl: out of device memory allocating ", bytes, " bytes (", t.bytes.load() >> 20,
                 " MiB already in ", t.buffers.load(), " buffers)");
        tally_ = &t;
        t.bytes += bytes;
        ++t.buffers;
        g_device_bytes += bytes;
        ++g_device_buffers;
        if (bytes >= (size_t{64} << 20)) {
            log::debug("sycl: allocated ", bytes >> 20, " MiB (", t.bytes.load() >> 20, " MiB in ", t.buffers.load(),
                       " buffers on ", t.name, ")");
        }
    }
    DeviceBuffer(DeviceBuffer&& o) noexcept
        : q_(o.q_), tally_(o.tally_), ptr_(std::exchange(o.ptr_, nullptr)), bytes_(std::exchange(o.bytes_, 0)) {}
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) {
            release();
            q_ = o.q_;
            tally_ = o.tally_;
            ptr_ = std::exchange(o.ptr_, nullptr);
            bytes_ = std::exchange(o.bytes_, 0);
        }
        return *this;
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { release(); }

    char* get() const { return static_cast<char*>(ptr_); }
    size_t bytes() const { return bytes_; }

private:
    void release() {
        if (ptr_ != nullptr) {
            sycl::free(ptr_, *q_);
            tally_->bytes -= bytes_;
            --tally_->buffers;
            g_device_bytes -= bytes_;
            --g_device_buffers;
        }
        ptr_ = nullptr;
        bytes_ = 0;
    }
    sycl::queue* q_ = nullptr;
    DeviceTally* tally_ = nullptr;
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

// A segment's rows of a step over several sequences (SyclProgram::run_segments): the first, and how many.
struct Rows {
    int64_t first = 0;
    int64_t count = 0;
};

// Sizes of the symbolic dims in one run.
struct Step {
    int64_t tokens = 0;  // kT
    int64_t kv_len = 0;  // kL
    bool segmented = false;  // a step of several sequences' segments (run_segments): a plan of its own
};

// Where a value lives on the device: an offset in the step's arena, inside a weight or constant (Leaf, by node), or
// in a KV slot's k or v buffer.
enum class Store : uint8_t { Arena, Leaf, KvK, KvV };
struct Loc {
    Store store = Store::Arena;
    int32_t index = 0;  // arena block while planning, leaf node, or KV slot
    int64_t offset = 0;
};

// Memory plan of one step shape: every value's resolved shape and location, and the arena size.
struct Plan {
    std::vector<std::vector<Dims>> shapes;
    std::vector<std::vector<Loc>> locs;
    std::vector<uint8_t> alias;     // the node only names memory another value owns: nothing to run
    std::vector<uint8_t> in_place;  // a fused residual GEMM (mm_add_) writing into its residual's memory
    // a gated residual's normed streams and their flat view, kept in f16 at this step (SyclProgram::half_normed_)
    std::vector<uint8_t> half_normed;
    // ops another op's launch does at this step (a Gated DeltaNet layer's conv and recurrence in its core at the gated
    // norm: SyclProgram::plan_gdn_core)
    std::vector<uint8_t> skip;
    size_t arena_bytes = 0;
    DeviceBuffer ew_programs;  // the elementwise programs (sycl_be::EwProgram) at this plan's shapes, by group
};

// The dtype a plan gives the k and v of a KV slot stored in the session's quantized formats (SessionOptions::kv):
// bytes only the attention kernels read.
constexpr DType kKvCodes = DType::U8;

struct KvBuffers {
    DeviceBuffer k, v;              // the values, or a quantized format's codes
    DeviceBuffer k_scale, v_scale;  // a quantized format's scales (quant::kv_row_bytes)
    int64_t capacity = 0;  // tokens
    int64_t heads = 0;
    int64_t row = 0;       // elements per token: heads * head_dim
    DType dtype = DType::F16;  // F16, F32 or kKvCodes
    // A sparse attention indexer's slot: each complete group's key, f16 [capacity / group, 2 row] (SharedKv::keyed)
    DeviceBuffer group_keys;
};

// A scratch buffer that grows on demand (sycl_be::Scratch).
class GrowingScratch final : public sycl_be::Scratch {
public:
    explicit GrowingScratch(sycl::queue& q) : q_(q) {}
    // What get allocates for a request of `bytes` (its headroom): what a bill counts.
    static size_t allocation(size_t bytes) { return bytes > 0 ? bytes + std::min(bytes / 4, kHeadroom) : 0; }
    void* get(size_t bytes) override {
        if (bytes > buf_.bytes()) {
            q_.wait();
            buf_ = DeviceBuffer();  // freed first: the old and the new never stand together
            buf_ = DeviceBuffer(q_, allocation(bytes));
        }
        return buf_.get();
    }
    void* get_host(size_t) override { fail("sycl: this scratch has no host memory"); }
    void release() {
        q_.wait();
        buf_ = DeviceBuffer();
    }

private:
    static constexpr size_t kHeadroom = size_t{64} << 20;  // a cache that grows a step at a time regrows it seldom
    sycl::queue& q_;
    DeviceBuffer buf_;
};

// Conv and recurrent state: the step reads buf[cur] and writes buf[1 - cur]; a successful step flips cur, so a
// failed one leaves the state as it was.
struct StateBuffers {
    DeviceBuffer buf[2];
    int cur = 0;
    size_t bytes = 0;
};

// How many elements of `out` each element of b is held across, when b has out's shape but for trailing dims of 1;
// 0 when it has not.
int64_t broadcast_block(const Dims& b, const Dims& out) {
    if (b.size() != out.size()) return 0;
    int64_t block = 1;
    size_t d = out.size();
    for (; d > 0 && b[d - 1] == 1; --d) block *= out[d - 1];
    return block > 1 && std::equal(b.begin(), b.begin() + static_cast<std::ptrdiff_t>(d), out.begin()) ? block : 0;
}

bool is_suffix_broadcast(const Dims& b, const Dims& out) {
    if (b.size() > out.size()) return false;
    const size_t pad = out.size() - b.size();
    bool body = false;
    for (size_t d = 0; d < out.size(); ++d) {
        const int64_t bd = d < pad ? 1 : b[d - pad];
        if (!body && bd == 1 && out[d] != 1) continue;
        body = true;
        if (bd != out[d]) return false;
    }
    return true;
}

// An integrated GPU (it shares the system's memory, so streaming weights bounds its small matmuls).
bool integrated_gpu(const sycl::device& d) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    return d.get_info<sycl::info::device::host_unified_memory>();
#pragma clang diagnostic pop
}

// How quantized matmuls run on a device. Up to kQuantGemmMaxRows rows quant_gemm, which dequantizes on the way, wins
// everywhere (Arc Pro B60, 0.9 GB of q4 MLP weights: 5.7 to 10.6 ms at 9 to 64 rows against 17 to 19 dequantized).
// Past them, on an integrated GPU (system memory) quant_gemm_tiled up to kTiledMaxRows (512: one row block per
// work-group, Arc B390 17408 x 5120 q4 at 512 rows 3.1 ms against 4.0 for dequantize + GEMM), then oneMKL's GEMM,
// which amortizes the f16 copy of the weight and avoids quant_gemm_tiled's multi-block (m > 512) slowdown on unified
// memory (on Qwen4 at 1,024 rows, quant_gemm_tiled on 2048 x 4096 hit 2,047 ms per chunk = 380 tok/s, while
// dequantize + oneMKL holds a steady 1,515 tok/s). On a discrete card's faster memory dequantize + GEMM wins from 128
// rows.
constexpr int64_t kTiledMaxRows = 512;
constexpr int64_t kTiledLongKRows = 512;
// GEMM-path attention on an integrated GPU: a chunk of queries whose scores and probabilities fit here stays in the
// GPU's cache between its three launches instead of streaming through system memory (Arc B390, pi05's prefix of 928
// tokens, 18 layers: 225.4 ms a call in one chunk, 226.2 with 2 MiB chunks, 221.3 with 4, 221.6 with 6). On a discrete
// card the scores stream fast enough that the chunks gain nothing (Arc Pro B60: within its run-to-run spread).
constexpr int64_t kScoreCacheBytes = int64_t{4} << 20;
// What a reservation that takes what the device has left (reserve_run) leaves of it for what later runs allocate on
// their own: a new step shape's elementwise programs, a verify's kept conv and recurrent inputs.
constexpr int64_t kLaterBytes = int64_t{64} << 20;
// From how many rows the GEMV's matrix-engine version (gemv_quant_xmx) wins: its cost is about flat in the rows, the
// GEMV's grows with them, and one row is the only count at which the GEMV streams the weight faster.
constexpr int64_t kXmxGemvRows = 2;
// The same for q8, whose GEMV keeps up with the matrix engines for a row more than q4's does.
constexpr int64_t kXmxQ8Rows = 3;
// Weight elements (N x K over a launch's parts) from which the matrix-engine GEMV runs at 256 registers up to 8 rows
// on a discrete card (QuantMatmulPlan::xmx_wide_from); an integrated GPU runs every weight there.
constexpr int64_t kXmxWideFrom = int64_t{32} << 20;
// The same for the GGUF block formats (gemv_block_xmx), whose GEMV costs more with every row than the q4 one.
constexpr int64_t kXmxBlockRows = 2;
// A step of up to this many tokens (a decode step, a speculative verify, a drafter's block) is profiled kind by kind
// (SyclProgram::profile_kinds): its ops are too small to time one by one.
constexpr int64_t kFewTokens = 8;
// From how many rows a step of a Gated DeltaNet layer on the fused path runs its whole 64-row chunks on the chunked
// scan (sycl_be::gdn_scan) in place of the lanes kernel (--backend-opt gdn=scan: from one chunk; gdn=rows: never).
constexpr int64_t kGdnScanRows = 128;
// An integrated GPU runs the scan for layers of at most this many value heads (Arc B390, 2,048 rows: Qwen4's and
// Qwen3.5-4B's 32 heads 1.23 times as fast as the lanes kernel, Qwen3.8-27B's 48 heads 0.94 times); a discrete card
// for any (Arc Pro B60: 1.97 and 1.45 times).
constexpr int64_t kGdnScanHeadsIgpu = 32;
// The rows a step of a GDN layer runs in one launch on an integrated GPU (gdn_core_rows_option).
constexpr int64_t kGdnCoreRowsIgpu = 2;

// How quantized matmuls run (the GEMV option: auto, vector = the GEMV only, xmx = its matrix-engine version from one
// row, where it fits; xmx_rows: the most rows that version takes, xmx_wide: the weight elements from which it runs at
// 256 registers up to 8 rows (0: every weight), few_rows: the most rows quant_gemm takes past those, tiled_rows: the
// most quant_gemm_tiled takes past them, each the device's own choice when negative; moe: auto, block =
// sycl_be::moe_block wherever it fits, ops = the graph's ops). moe_block needs the matrix engines and an f16 session,
// and runs by default on both discrete cards and integrated GPUs.
sycl_be::QuantMatmulPlan quant_plan(const sycl::device& d, const sycl_be::AttentionPlan& attention, DType precision,
                                    const std::string& gemv, int64_t xmx_rows, int64_t xmx_wide, int64_t few_rows,
                                    int64_t tiled_rows, bool block_float, const std::string& moe, bool w4a8) {
    sycl_be::QuantMatmulPlan p;
    p.f32 = precision == DType::F32;
    p.block_float = block_float;
    p.compute_units = attention.compute_units;
    p.moe_block = attention.xmx && !p.f32 && moe != "ops";
    p.w4a8 = attention.xmx && !p.f32 && w4a8;
    if (attention.xmx && !p.f32 && gemv != "vector") {
        p.xmx_gemv_rows = gemv == "xmx" ? 1 : kXmxGemvRows;
        p.xmx_q8_rows = gemv == "xmx" ? 1 : kXmxQ8Rows;
        p.xmx_block_rows = gemv == "xmx" ? 1 : kXmxBlockRows;
        // past 8 rows too (against quant_gemm: Arc Pro B60 1.03 to 1.9 times its speed at 9 to 16 rows, 1.0 to 1.6 at
        // 17 to 32 where xmx_gemv takes them; Arc B390 1.0 to 1.4 and 1.0 to 1.8)
        p.xmx_max_rows = xmx_rows >= 0 ? xmx_rows : sycl_be::kXmxMaxRows;
        // up to 8 rows large weights at 256 registers on a discrete card (Arc Pro B60, q4 g32: 17408 x 5120, 5120 x
        // 17408, the 248,320 x 2048 lm_head, 9216 x 5120 and a Qwen3.5-4B gate | up 0.94 to 0.99 of the 128-register
        // kernel's time; 6144 x 5120 and smaller 1.05 to 1.3), every weight on an integrated GPU (Arc B390: as fast or
        // faster at every shape)
        p.xmx_wide_from = xmx_wide >= 0 ? xmx_wide : integrated_gpu(d) ? 0 : kXmxWideFrom;
    }
    if (attention.xmx) {
        p.few_rows = few_rows >= 0 ? few_rows : sycl_be::kQuantGemmMaxRows;
        p.tiled_rows = tiled_rows >= 0 ? tiled_rows : integrated_gpu(d) ? kTiledMaxRows : 0;
        p.tiled_rows_long_k = tiled_rows >= 0 ? tiled_rows : integrated_gpu(d) ? kTiledLongKRows : 0;
    }
    return p;
}

// What the programs of one session share (backend.h): the queue, the weights uploaded so far (by name and device
// dtype), the state slots (by label) with their token counts, and the step memory (programs run one at a time).
struct SharedKv {
    graph::KvSlot spec;  // its sliding window: what every program that declares the slot never reads past (0: all)
    KvBuffers buf;
    int64_t len = 0;
    // The first token the buffers hold. 0 unless the slot keeps only its sliding window (SyclProgram::keeps_window):
    // its rows are then the tokens from `base` on, and the kernels, which measure a window back from the newest
    // key, read them as a cache of len - base tokens.
    int64_t base = 0;
    bool typed = false;  // a writing program has set buf.dtype
    bool attention_only = true;  // every program reads the slot as attention's keys and values and nothing else
    // An indexer's slot: buf.group_keys holds the group keys of its tokens [0, keyed) (whole groups), kept from step
    // to step (SyclProgram::sparse_attention). Never past len once a step is done; lowered where rows below it change.
    int64_t keyed = 0;
};
struct SharedFixed {  // a conv or recurrent slot
    bool conv = false;
    std::string label;
    StateBuffers state;
    int64_t tokens = 0;
    // The last step began at `base` tokens (-1: none since a reset); the state before it is the other buffer
    // (state.buf[1 - state.cur]), so truncate can undo it whole. When it had at most rewind_tokens tokens (`replay`),
    // its op's per-token inputs are kept here too, replayed by truncate for a count inside the step (conv: x;
    // recurrent: k, v, g, beta).
    int64_t base = -1;
    bool replay = false;
    std::vector<DeviceBuffer> inputs;
    std::vector<int64_t> input_row;  // floats per token of each kept input
    int64_t channels = 0, kernel = 0;                                     // conv
    int64_t k_heads = 0, v_heads = 0, key_dim = 0, value_dim = 0;         // recurrent
    float eps = 0.0f;
    // The fused Gated DeltaNet path (plan_gdn) replays a cut at the next step instead (Xenithium's pending log): a
    // step of at most rewind_tokens tokens keeps its rows in `logs` (two sets, `log_cur` the newest; the conv its input
    // rows, the recurrence gdn_conv_prep's rows and the raw a and b, whose gates are formed again from the program's
    // leaves below) and writes the state before them (GdnLog::hold); the state buffer then holds the sequence `pending`
    // rows short, which the next step runs first. A truncate inside such a step (`held`) sets `pending` alone; undoing
    // a step that did not hold brings back `prev_pending`, the rows its state buffer still lacks.
    bool fused = false;
    bool tiled = false;  // GdnShape::tiled
    const float* dt_bias = nullptr;
    const float* neg_a = nullptr;
    std::vector<DeviceBuffer> logs[2];
    std::vector<int64_t> log_row;  // floats per token of each logged input
    int log_cur = 0;
    int64_t pending = 0, prev_pending = 0;
    bool held = false;
};
struct SharedLeaf {
    char* ptr = nullptr;
    sycl_be::QuantWeight quant;
};

// A weight the device keeps quantized: a pack's q8 / q4, or a GGUF block format (unless the session decodes those
// to floats as it uploads them, in which case no value has the dtype).
bool device_quantized(DType t) {
    return is_quantized(t) || t == DType::Block;
}

// The step memory of the sessions a backend compiles on one device: the arena a run's values live in and the scratch
// its kernels take. Nothing in either outlives a run (a run's outputs go to the host, state lives in the slots and
// buffers), and a backend's sessions on one device share its one in-order queue, so one workspace serves them all
// and the device holds the largest step any of them takes, not the sum: an engine's media encoders beside its
// decoder. Sessions sharing it run one at a time (`lock`).
class SyclWorkspace {
public:
    explicit SyclWorkspace(sycl::queue queue) : q_(std::move(queue)) {}
    ~SyclWorkspace() {
        try {
            q_.wait();
        } catch (...) {
        }
    }
    SyclWorkspace(const SyclWorkspace&) = delete;
    SyclWorkspace& operator=(const SyclWorkspace&) = delete;

    // What ensure_arena and scratch allocate for a request of `bytes` (their slack): what a bill counts.
    static size_t arena_allocation(size_t bytes) { return bytes > 0 ? align_up(bytes + bytes / 8) : 0; }
    static size_t scratch_allocation(size_t bytes) { return bytes > 0 ? align_up(bytes + bytes / 4) : 0; }

    void ensure_arena(size_t bytes) {
        if (bytes <= arena_.bytes()) return;
        q_.wait();
        arena_ = DeviceBuffer();  // freed first: the old and the new never stand together
        arena_ = DeviceBuffer(q_, arena_allocation(bytes));
    }
    char* arena() const { return arena_.get(); }
    size_t arena_bytes() const { return arena_.bytes(); }

    void* scratch(size_t bytes) {
        if (bytes > scratch_.bytes()) {
            q_.wait();
            scratch_ = DeviceBuffer();  // freed first
            scratch_ = DeviceBuffer(q_, scratch_allocation(bytes));
        }
        return scratch_.get();
    }
    size_t scratch_bytes() const { return scratch_.bytes(); }

    // Device memory held now.
    int64_t bytes() const { return static_cast<int64_t>(arena_.bytes() + scratch_.bytes()); }
    // What it holds once it takes an arena of `arena` and a scratch of `scratch` bytes too (requests, before slack).
    int64_t bytes_with(size_t arena, size_t scratch) const {
        return static_cast<int64_t>(std::max(arena_.bytes(), arena_allocation(arena)) +
                                    std::max(scratch_.bytes(), scratch_allocation(scratch)));
    }

    void release() {
        q_.wait();
        arena_ = DeviceBuffer();
        scratch_ = DeviceBuffer();
    }

    // Held by a session for whatever it does with the workspace: a run, a cut that replays a step, a reservation.
    // Each is a use (uses()): what a run left in the arena stands until the next use.
    std::unique_lock<std::mutex> lock() {
        std::unique_lock<std::mutex> held(mutex_);
        ++uses_;
        return held;
    }
    // Held to read what the last use left (a run's outputs it did not bring back): not a use.
    std::unique_lock<std::mutex> lock_reading() { return std::unique_lock<std::mutex>(mutex_); }
    uint64_t uses() const { return uses_; }

private:
    sycl::queue q_;
    DeviceBuffer arena_;
    DeviceBuffer scratch_;
    std::mutex mutex_;
    uint64_t uses_ = 0;
};

// A run's inputs and outputs of up to these many bytes go through the session's pinned staging (HostStaging); larger
// ones are copied from and to the host tensors themselves: on a discrete card the driver moves a large one between
// the device and pageable memory as fast as through pinned memory and one more copy on the host; on an integrated GPU
// pinned memory wins at every size (docs/decisions/0047, round 2).
// A q8 head's two-stage copy (sycl_two_stage_head.cpp) is made by default only where it leaves this much of the
// device free beside the session's reservation (what media encoders' runs and other sessions take later).
constexpr int64_t kHeadReserveBytes = int64_t{1} << 30;

constexpr size_t kStagedInputBytes = size_t{64} << 10;
constexpr size_t kStagedOutputBytes = size_t{4} << 20;
constexpr size_t kStagedIgpuBytes = size_t{64} << 20;  // either way, on an integrated GPU

// What a transfer of `bytes` takes of the staging, by the most a staged one has: 0 when it goes direct.
size_t staged_bytes(size_t bytes, size_t most) {
    return bytes > 0 && bytes <= most ? align_up(bytes) : 0;
}

// Pinned host memory (USM host) that a session's runs stage their inputs and outputs through (and a program's runs
// over segments their tables, segment_tables): a copy between a discrete card and pageable memory costs a fixed
// fraction of a millisecond however few its bytes, one with pinned memory a few microseconds. Sized at load for the
// largest step (SyclSession::reserve), or grown before a run that needs more, as the arena is. A run's copies read and
// write it until the run waits for them, which every run does before it returns (for its outputs, or for the queue
// when it fails), so a run never writes it while a copy of the run before still reads it.
class HostStaging {
public:
    explicit HostStaging(sycl::queue queue)
        : q_(std::move(queue)),
          most_in_(integrated_gpu(q_.get_device()) ? kStagedIgpuBytes : kStagedInputBytes),
          most_out_(integrated_gpu(q_.get_device()) ? kStagedIgpuBytes : kStagedOutputBytes) {}
    ~HostStaging() { release(); }
    HostStaging(const HostStaging&) = delete;
    HostStaging& operator=(const HostStaging&) = delete;

    void ensure(size_t bytes) {
        if (bytes <= bytes_) return;
        release();
        ptr_ = static_cast<char*>(sycl::malloc_host(bytes, q_));
        XS_CHECK(ptr_ != nullptr, "sycl: out of pinned host memory allocating ", bytes, " bytes to stage a step's ",
                 "inputs and outputs");
        bytes_ = bytes;
    }
    char* get() const { return ptr_; }
    size_t bytes() const { return bytes_; }
    // The most bytes of a staged input and of a staged output (kStaged*Bytes by the device).
    size_t most_in() const { return most_in_; }
    size_t most_out() const { return most_out_; }

private:
    void release() {
        if (ptr_ == nullptr) return;
        try {
            q_.wait();
        } catch (...) {
        }
        sycl::free(ptr_, q_);
        ptr_ = nullptr;
        bytes_ = 0;
    }
    sycl::queue q_;
    size_t most_in_, most_out_;
    char* ptr_ = nullptr;
    size_t bytes_ = 0;
};

class SyclShared final : public sycl_be::Scratch {
public:
    SyclShared(sycl::queue queue, std::shared_ptr<SyclWorkspace> workspace, int64_t max_context, int64_t rewind_tokens)
        : q(std::move(queue)),
          workspace(std::move(workspace)),
          max_context(max_context),
          rewind_tokens(rewind_tokens),
          staging(q) {}
    ~SyclShared() override {
        try {
            q.wait();
        } catch (...) {
        }
        if (host_ != nullptr) sycl::free(host_, q);
        if (head_ok_host != nullptr) sycl::free(head_ok_host, q);
    }

    void* get(size_t bytes) override { return workspace->scratch(bytes); }
    void* get_host(size_t bytes) override {
        sycl_be::refuse_recording(q);  // the caller fills it for the launches it is about to make
        if (bytes > host_bytes_) {
            q.wait();
            if (host_ != nullptr) sycl::free(host_, q);
            host_bytes_ = align_up(bytes);
            host_ = sycl::malloc_host(host_bytes_, q);
            XS_CHECK(host_ != nullptr, "sycl: out of pinned host memory allocating ", host_bytes_, " bytes");
        }
        return host_;
    }

    void ensure_arena(size_t bytes) { workspace->ensure_arena(bytes); }
    char* arena() const { return workspace->arena(); }

    // Two-stage heads (sycl_two_stage_head.cpp): the q4 copies of q8 heads, by the head's codes, made once a
    // session's reservation leaves room for them (SyclSession::make_heads), shared by its programs; and a run's
    // certified rows, copied to pinned host memory with its outputs.
    struct HeadCopy {
        DeviceBuffer mem;
        sycl_be::TwoStageHead head;
    };
    std::map<const uint8_t*, HeadCopy> heads;
    DeviceBuffer head_ok;
    int32_t* head_ok_host = nullptr;
    int32_t* head_flags() {
        if (head_ok_host == nullptr) {
            head_ok = DeviceBuffer(q, sizeof(int32_t) * sycl_be::kTwoStageMaxRows);
            head_ok_host = sycl::malloc_host<int32_t>(sycl_be::kTwoStageMaxRows, q);
            XS_CHECK(head_ok_host != nullptr, "sycl: out of pinned host memory for a head's flags");
        }
        return reinterpret_cast<int32_t*>(head_ok.get());
    }

    void release_scratch() {
        q.wait();
        workspace->release();
        kv_scratch.release();
        for (auto it = buffers.begin(); it != buffers.end();) {
            it = it->second.persistent ? std::next(it) : buffers.erase(it);
        }
    }

    // graph.h's buffer `b` stored as `dtype` (zeros when new). Row-indexed buffers (`persistent`) keep their exact
    // dtype (f32), survive release_scratch, and are billed in reserve().
    struct SharedBuffer {
        DeviceBuffer mem;
        DType dtype = DType::F32;
        Dims shape;
        int axis = 0;
        bool persistent = false;
    };
    SharedBuffer& buffer(const graph::BufferAttrs& b, DType dtype, bool persistent) {
        auto [it, fresh] = buffers.try_emplace(b.label);
        SharedBuffer& s = it->second;
        if (fresh) {
            s.dtype = dtype;
            s.shape = b.shape;
            s.axis = b.axis;
            s.persistent = persistent;
            const size_t bytes = static_cast<size_t>(numel(b.shape)) * dtype_size(dtype);
            s.mem = DeviceBuffer(q, bytes);
            q.memset(s.mem.get(), 0, bytes);
        }
        XS_CHECK(s.shape == b.shape && s.axis == b.axis && s.dtype == dtype && s.persistent == persistent,
                 "sycl: buffer '", b.label, "' is ", dims_to_string(s.shape), " along axis ", s.axis, " in ",
                 dtype_name(s.dtype), "; a node takes it as ", dims_to_string(b.shape), " along axis ", b.axis, " in ",
                 dtype_name(dtype));
        return s;
    }

    void reset() {
        for (SharedKv& k : kv) k.len = k.base = k.keyed = 0;
        for (SharedFixed& f : fixed) {
            q.memset(f.state.buf[f.state.cur].get(), 0, f.state.bytes);
            f.tokens = 0;
            f.base = -1;
            f.pending = f.prev_pending = 0;
            f.held = false;
        }
        q.wait();
    }

    // Makes `sequence` the one whose slots kv and fixed hold (SessionOptions::sequences); the others wait in stored.
    void use(int64_t sequence) {
        XS_CHECK(sequence >= 0 && sequence < static_cast<int64_t>(stored.size()), "sycl: no sequence ", sequence, " (",
                 stored.size(), " held)");
        if (sequence == current) return;
        stored[static_cast<size_t>(current)] = {std::move(kv), std::move(fixed)};
        kv = std::move(stored[static_cast<size_t>(sequence)].kv);
        fixed = std::move(stored[static_cast<size_t>(sequence)].fixed);
        current = sequence;
    }

    sycl::queue q;
    const std::shared_ptr<SyclWorkspace> workspace;  // the arena and scratch, shared with the device's other sessions
    const int64_t max_context;
    const int64_t rewind_tokens;
    std::vector<SharedKv> kv;        // the current sequence's slots
    std::vector<SharedFixed> fixed;  // the current sequence's
    struct Slots {
        std::vector<SharedKv> kv;
        std::vector<SharedFixed> fixed;
    };
    std::vector<Slots> stored;  // by sequence; the current one's moved into kv and fixed
    int64_t current = 0;
    std::map<std::pair<std::string, DType>, SharedLeaf> weights;  // uploaded weights by name and device dtype
    std::vector<DeviceBuffer> weight_buffers;
    std::vector<std::unique_ptr<sycl_be::BlockWeight>> block_weights;  // what a QuantWeight::block points at
    std::map<BlockFormat, const uint32_t*> block_grids;                // codebook tables, uploaded once each
    GrowingScratch kv_scratch{q};  // a quantized KV cache decoded for the matrix attention paths
    std::map<std::string, SharedBuffer> buffers;  // graph.h's buffers, by label (release_scratch frees them)
    HostStaging staging;  // a run's inputs and outputs on their way (the session's programs run one at a time)

private:
    void* host_ = nullptr;
    size_t host_bytes_ = 0;
};

// Backend option gdn_core: auto (the device's bound: on an integrated GPU 2 rows, where the core gained 2 to 5 % at
// 1 and 2 rows and lost from 3 on the Arc B390; else sycl_be::gdn_core_rows), off, or the most rows a step it takes.
int64_t gdn_core_rows_option(const SessionOptions& options, bool integrated) {
    const auto it = options.extra.find("gdn_core");
    if (it == options.extra.end() || it->second == "auto") return integrated ? kGdnCoreRowsIgpu : -1;
    if (it->second == "off") return 0;
    return std::stoll(it->second);
}

// One program (graph) of a session: its plans, fusions and launches over the shared state.
class SyclProgram final : private sycl_be::Scratch {
public:
    SyclProgram(const graph::Graph& graph, const WeightStore& weights, const SessionOptions& options, SyclShared& shared,
                const sycl_be::AttentionPlan& attention, const sycl_be::QuantMatmulPlan& quant)
        : graph_(graph),
          shared_(shared),
          q_(shared.q),
          attention_(attention),
          quant_(quant),
          precision_(options.precision),
          kv_format_(options.kv),
          max_context_(options.max_context),
          window_kv_(options.window_kv),
          conv_band_(options.extra.count("conv_band") != 0 ? std::stoll(options.extra.at("conv_band"))
                                                           : sycl_be::kConvBandBytes),
          gdn_scan_(options.precision == DType::F16 && attention.xmx &&
                    (options.extra.count("gdn") == 0 || options.extra.at("gdn") != "rows")),
          gdn_scan_rows_(options.extra.count("gdn") != 0 && options.extra.at("gdn") == "scan" ? 64 : kGdnScanRows),
          gdn_scan_heads_((options.extra.count("gdn") == 0 || options.extra.at("gdn") == "auto") &&
                                  integrated_gpu(shared.q.get_device())
                              ? kGdnScanHeadsIgpu
                              : INT64_MAX),
          gdn_core_rows_(gdn_core_rows_option(options, integrated_gpu(shared.q.get_device()))),
          profiling_(env_flag("XS_SYCL_PROFILE")),
          timeline_(timeline_path()),
          sync_(env_flag("XS_SYCL_SYNC")),
          trace_(env_flag("XS_SYCL_TRACE")) {
        // Plans are cached per T. They depend on L too when anything but a KvCache op makes an L-long value or
        // anything but Attention or SparseAttention reads one; otherwise L only reaches those (and outputs), resolved
        // per run (a plan per L would be built again at every decode step).
        const auto has_l = [](const Dims& d) { return std::find(d.begin(), d.end(), kL) != d.end(); };
        kv_written_.assign(graph_.kv_slots().size(), 0);
        for (const Node& n : graph_.nodes()) {
            if (n.kind == OpKind::KvCache) {
                kv_written_[static_cast<size_t>(std::get<graph::KvCacheAttrs>(n.attrs).slot)] = 1;
                writes_kv_ = true;
            } else if (n.kind == OpKind::KvRead) {
                reads_kv_ = true;
            }
            if (n.kind != OpKind::KvCache && n.kind != OpKind::KvRead) {
                for (const auto& t : n.outputs)
                    l_dependent_ |= has_l(t.shape);
            }
            if (n.kind != OpKind::Attention && n.kind != OpKind::SparseAttention) {
                for (const Value& in : n.inputs)
                    l_dependent_ |= has_l(graph_.type(in).shape);
            }
        }
        for (const graph::KvSlot& k : graph_.kv_slots()) kv_slot_.push_back(shared_kv(k));
        keyed_group_.assign(kv_slot_.size(), 0);
        for (const Node& n : graph_.nodes()) {  // an indexer's slot keeps its group keys (sparse_attention)
            if (n.kind != OpKind::SparseAttention) continue;
            const int slot = std::get<graph::KvCacheAttrs>(graph_.node(n.inputs[4]).attrs).slot;
            keyed_group_[static_cast<size_t>(slot)] = std::get<graph::SparseAttentionAttrs>(n.attrs).group;
        }
        for (const graph::ConvSlot& c : graph_.conv_slots()) {
            fixed_slot_.push_back(shared_fixed(true, c.label, static_cast<size_t>((c.kernel - 1) * c.channels)));
        }
        conv_states_ = fixed_slot_.size();
        for (const graph::RecurrentSlot& r : graph_.recurrent_slots()) {
            fixed_slot_.push_back(
                shared_fixed(false, r.label, static_cast<size_t>(r.heads * r.key_dim * r.value_dim)));
        }
        infer_dtypes();
        check_ops();
        scatter_read_.assign(graph_.nodes().size(), 0);
        for (const Node& n : graph_.nodes()) {
            for (const Value& in : n.inputs) {
                if (graph_.nodes()[static_cast<size_t>(in.node)].kind == OpKind::BufferScatter) {
                    scatter_read_[static_cast<size_t>(in.node)] = 1;
                }
            }
        }
        for (const auto& o : graph_.outputs()) {
            if (graph_.nodes()[static_cast<size_t>(o.value.node)].kind == OpKind::BufferScatter) {
                scatter_read_[static_cast<size_t>(o.value.node)] = 1;
            }
        }
        plan_fusions(weights);
        plan_conv_xmx();
        plan_half_values();
        finish_packed();
        upload_leaves(weights);
        finish_mm_parts();
        plan_heads();
        size_t fresh = 0, quantized = 0, windowed = 0;  // slots this program is the first to write
        int64_t token_bytes = 0;  // what the cache grows by a token: a slot that keeps its window alone does not
        for (size_t i = 0; i < graph_.nodes().size(); ++i) {
            const Node& n = graph_.nodes()[i];
            if (n.kind != OpKind::KvCache) continue;
            const auto j = static_cast<size_t>(std::get<graph::KvCacheAttrs>(n.attrs).slot);
            SharedKv& slot = shared_.kv[kv_slot_[j]];
            XS_CHECK(!slot.typed || slot.buf.dtype == dtype_[i][0], "sycl: kv slot '", slot.spec.label,
                     "' is written in two dtypes by two programs");
            if (slot.typed) continue;
            slot.buf.dtype = dtype_[i][0];
            slot.typed = true;
            ++fresh;
            quantized += slot.buf.dtype == kKvCodes ? 1 : 0;
            if (keeps_window(slot)) {
                ++windowed;
                continue;
            }
            const KvTokenBytes bytes = kv_token_bytes(slot.buf);
            token_bytes += bytes.k + bytes.k_scale + bytes.v + bytes.v_scale;
            if (keyed_group_[j] > 0) token_bytes += group_key_bytes(j, slot, keyed_group_[j]) / keyed_group_[j];
        }
        if (fresh > 0) {
            log::info("sycl: KV cache of ", token_bytes, " bytes a token in ", fresh - windowed, " slots",
                      windowed > 0 ? str_cat(" and ", windowed, " that keep their sliding window alone") : "",
                      quantized > 0 ? str_cat(", ", quantized, " of them in ", quant::kv_formats_name(kv_format_)) : "");
        }
    }

    ~SyclProgram() override {
        if (profiling_) report_profile();
        if (head_rows_ > 0) {
            log::info("sycl: two-stage head: ", head_rows_ - head_misses_, " of ", head_rows_,
                      " rows certified, the others ran the q8 head");
        }
    }

    void run(const TensorMap& inputs, TensorMap& outputs, std::span<const std::string> only) {
        const Step step = check_inputs(inputs);
        XS_CHECK(step.kv_len <= max_context_, "sycl: ", step.kv_len, " tokens exceed max_context ", max_context_);
        const std::vector<char>* live = only.empty() ? nullptr : &live_for(only);
        live_now_ = live;
        heads_ran_.clear();
        std::vector<HostTensor> keep_alive;  // host sources of pending copies
        rewinding_ = step.tokens <= shared_.rewind_tokens;
        try {
            if (writes_kv_) ensure_kv_capacity(step.kv_len);
            const Plan& plan = plan_for(step);
            shared_.ensure_arena(plan.arena_bytes);
            shared_.staging.ensure(staging_bytes(plan, step));
            const size_t outputs_at = upload_inputs(plan, inputs, keep_alive);
            const auto& nodes = graph_.nodes();
            const auto submit_start = std::chrono::steady_clock::now();
            // The first run of a step shape compiles kernels (JIT, oneMKL): not part of the profile. A step of a few
            // tokens is profiled kind by kind once it has run (profile_kinds), a longer one op by op as it runs.
            const bool profile_step = profiling_ && !profiled_shapes_.insert(step.tokens).second;
            const bool few = step.tokens <= kFewTokens;
            const bool timed = profile_step && !few;
            const bool on_timeline = !timeline_.empty() && runs_++ > 0;
            std::vector<std::pair<size_t, sycl::event>> kernels;  // an op's last kernel (on_timeline)
            for (size_t i = 0; i < nodes.size(); ++i) {
                if (!launches(i, plan, live)) continue;
                if (on_timeline) {
                    launch(i, plan, step);
                    const std::optional<sycl::event> last = q_.ext_oneapi_get_last_event();
                    if (last && (kernels.empty() || *last != kernels.back().second)) kernels.emplace_back(i, *last);
                } else if (timed) {  // the op and a wait for it: the round trip is small beside an op over many tokens
                    const auto start = std::chrono::steady_clock::now();
                    launch(i, plan, step);
                    q_.wait();
                    Profiled& kind = prefill_profile_.kinds[profile_key(i, plan, step)];
                    const auto took = std::chrono::steady_clock::now() - start;
                    kind.ms += std::chrono::duration<double, std::milli>(took).count();
                    ++kind.launches;
                } else if (sync_) {
                    try {
                        if (trace_) std::fprintf(stderr, "%s T=%lld L=%lld\n", where(i).c_str(),
                                                 static_cast<long long>(step.tokens), static_cast<long long>(step.kv_len));
                        launch(i, plan, step);
                        q_.wait_and_throw();
                    } catch (const std::exception& e) {
                        fail(where(i), " failed: ", e.what());
                    }
                } else {
                    launch(i, plan, step);
                }
            }
            if (on_timeline) write_timeline(plan, step, kernels);
            if (profile_step) {
                if (few) profile_kinds(plan, step, live);
                ++(few ? decode_profile_ : prefill_profile_).steps;
            }
            if (log::level() <= log::Level::Debug) log_submitted(step, submit_start, 1);
            download_outputs(plan, step, only, outputs_at, outputs);
            if (settle_heads(plan, step)) download_outputs(plan, step, only, outputs_at, outputs);
            last_ = LastRun{&plan, step, live, outputs_at, shared_.workspace->uses()};
        } catch (...) {
            last_ = LastRun{};
            try {
                q_.wait();
            } catch (...) {
            }
            throw;
        }
        commit(step);
    }

    // Outputs of the last run it computed but did not bring back (Session::fetch): in the arena until the workspace's
    // next use, every graph output's memory live to the end of its step (build_plan).
    void fetch(std::span<const std::string> names, TensorMap& outputs) {
        XS_CHECK(last_.plan != nullptr && last_.use == shared_.workspace->uses(), "sycl: no run's outputs to fetch (",
                 "another run, or anything else on the device, came after it)");
        for (const std::string& name : names) {
            const auto out = std::find_if(graph_.outputs().begin(), graph_.outputs().end(),
                                          [&](const auto& o) { return o.name == name; });
            XS_CHECK(out != graph_.outputs().end(), "sycl: the program has no output '", name, "'");
            const auto node = static_cast<size_t>(out->value.node);
            XS_CHECK(graph_.nodes()[node].kind != OpKind::Input && (last_.live == nullptr || (*last_.live)[node] != 0),
                     "sycl: the last run did not compute output '", name, "'");
        }
        download_outputs(*last_.plan, last_.step, names, last_.staged_at, outputs);
    }

    // One step over the segments of several sequences (Session::run_segments): every op once over all the rows, but
    // the stateful ones (the KV caches, attention over them, convolutions, the gated delta rule), which run a segment
    // at a time over its rows (rows_) and its sequence's state.
    void run_segments(std::span<const Segment> segments, const TensorMap& inputs, TensorMap& outputs,
                      std::span<const std::string> only) {
        XS_CHECK(graph_.segmented(), "sycl: the program does not allow segments");
        const int64_t current = shared_.current;
        std::vector<Step> steps;  // each segment's: its tokens, its sequence's tokens after it
        int64_t rows = 0, longest = 0;
        try {
            for (const Segment& s : segments) {
                shared_.use(s.sequence);
                steps.push_back(Step{s.tokens, cached() + s.tokens});
                const int64_t len = steps.back().kv_len;
                XS_CHECK(len <= max_context_, "sycl: ", len, " tokens exceed max_context ", max_context_);
                steps.back().segmented = true;
                rows += s.tokens;
                longest = std::max(longest, steps.back().kv_len);
            }
        } catch (...) {
            shared_.use(current);
            throw;
        }
        shared_.use(current);
        Step step = check_inputs(inputs);
        XS_CHECK(step.tokens == rows, "sycl: the inputs have ", step.tokens, " rows; the segments have ", rows);
        step.kv_len = longest;  // what the plan bills: no step of a segment reads more
        step.segmented = true;
        const std::vector<char>* live = only.empty() ? nullptr : &live_for(only);
        live_now_ = live;
        heads_ran_.clear();
        std::vector<HostTensor> keep_alive;
        try {
            for (size_t j = 0; j < segments.size(); ++j) {
                shared_.use(segments[j].sequence);
                ensure_kv_capacity(steps[j].kv_len);
            }
            shared_.use(current);
            segment_tables(segments, steps, current);
            const Plan& plan = plan_for(step);
            shared_.ensure_arena(plan.arena_bytes);
            shared_.staging.ensure(staging_bytes(plan, step));
            const size_t outputs_at = upload_inputs(plan, inputs, keep_alive);
            const auto& nodes = graph_.nodes();
            const auto submit_start = std::chrono::steady_clock::now();
            for (size_t i = 0; i < nodes.size(); ++i) {
                if (!launches(i, plan, live)) continue;
                const OpKind kind = nodes[i].kind;
                if (kind != OpKind::KvCache && kind != OpKind::Attention && kind != OpKind::CausalConv &&
                    kind != OpKind::DynamicConv && kind != OpKind::GatedDelta && kind != OpKind::SparseAttention) {
                    launch(i, plan, step);
                    continue;
                }
                if (seg_state_at_[i] >= 0 || seg_kv_at_[i] >= 0 || seg_attn_at_[i] >= 0) {  // one launch over all
                    rewinding_ = false;
                    seg_state_ = seg_state_at_[i] >= 0 ? seg_states_dev_ + seg_state_at_[i] : nullptr;
                    seg_kv_ = seg_kv_at_[i] >= 0 ? seg_kv_dev_ + seg_kv_at_[i] : nullptr;
                    seg_attn_ = seg_attn_at_[i] >= 0 ? seg_attn_dev_ + seg_attn_at_[i] : nullptr;
                    launch(i, plan, step);
                    seg_state_ = nullptr;
                    seg_kv_ = nullptr;
                    seg_attn_ = nullptr;
                    continue;
                }
                Rows r;
                for (size_t j = 0; j < segments.size(); ++j) {
                    shared_.use(segments[j].sequence);
                    rewinding_ = steps[j].tokens <= shared_.rewind_tokens;
                    r.count = steps[j].tokens;
                    segment_shapes(i, plan, r);
                    rows_ = &r;
                    launch(i, plan, steps[j]);
                    rows_ = nullptr;
                    r.first += r.count;
                }
                shared_.use(current);
            }
            if (log::level() <= log::Level::Debug) log_submitted(step, submit_start, segments.size());
            download_outputs(plan, step, only, outputs_at, outputs);
            if (settle_heads(plan, step)) download_outputs(plan, step, only, outputs_at, outputs);
            last_ = LastRun{&plan, step, live, outputs_at, shared_.workspace->uses()};
        } catch (...) {
            last_ = LastRun{};
            rows_ = nullptr;
            seg_state_ = nullptr;
            seg_kv_ = nullptr;
            seg_attn_ = nullptr;
            shared_.use(current);
            try {
                q_.wait();
            } catch (...) {
            }
            throw;
        }
        for (size_t j = 0; j < segments.size(); ++j) {
            shared_.use(segments[j].sequence);
            rewinding_ = steps[j].tokens <= shared_.rewind_tokens;
            commit(steps[j]);
        }
        shared_.use(current);
    }

    // How long submitting a step's launches took beside the step: host-bound when about as long.
    void log_submitted(const Step& step, std::chrono::steady_clock::time_point start, size_t segments) {
        const auto submitted = std::chrono::steady_clock::now();
        q_.wait();
        const auto ms = [&](auto end) { return std::chrono::duration<double, std::milli>(end - start).count(); };
        log::debug("sycl: T=", step.tokens, segments > 1 ? str_cat(" in ", segments, " segments") : "",
                   " ops submitted in ", ms(submitted), " ms, done after ", ms(std::chrono::steady_clock::now()), " ms");
    }

    // The bytes of value v at a step: its elements in its device dtype.
    size_t value_bytes(const Plan& p, const Value& v, const Step& step) const {
        const Dims& d = p.shapes[static_cast<size_t>(v.node)][static_cast<size_t>(v.index)];
        return static_cast<size_t>(numel(resolve(d, step))) * dtype_size(dt(v));
    }

    // The session's staging a step takes: its staged inputs, then its staged outputs (all of them: a run may ask for
    // every one). `any_smaller`: the most any step of up to these tokens and keys takes, where a value too large to
    // stage at this step may be staged at a smaller one.
    size_t staging_bytes(const Plan& p, const Step& step, bool any_smaller = false) const {
        const auto part = [&](const Value& v, size_t most) {
            const size_t bytes = value_bytes(p, v, step);
            return any_smaller ? staged_bytes(std::min(bytes, most), most) : staged_bytes(bytes, most);
        };
        size_t n = 0;
        for (const Value& v : graph_.inputs())
            n += part(v, shared_.staging.most_in());
        for (const auto& out : graph_.outputs())
            n += part(out.value, shared_.staging.most_out());
        return n;
    }

    // The graph's inputs into the plan's memory, each as the device stores it (a float input narrower than that
    // widened): a small one through the session's staging, a large one from its host tensor (`keep_alive`: those, or
    // their widened copies, until the copies are done). Returns where in the staging the outputs' part starts.
    size_t upload_inputs(const Plan& plan, const TensorMap& inputs, std::vector<HostTensor>& keep_alive) {
        size_t at = 0;
        for (const Value& v : graph_.inputs()) {
            const HostTensor& t = inputs.at(input_name(v));
            const DType device = dt(v);
            const size_t bytes = static_cast<size_t>(t.numel()) * dtype_size(device);
            XS_CHECK(t.dtype() == device || (is_float(t.dtype()) && device == DType::F32), "sycl: input ",
                     input_name(v), " is ", dtype_name(t.dtype()), "; the device stores it as ", dtype_name(device));
            const void* src = nullptr;
            const size_t room = staged_bytes(bytes, shared_.staging.most_in());
            if (room > 0) {
                char* staged = shared_.staging.get() + at;
                if (t.dtype() == device) {
                    std::memcpy(staged, t.raw(), bytes);
                } else if (t.dtype() == DType::F16) {
                    convert_f16_to_f32(t.data<uint16_t>(), reinterpret_cast<float*>(staged),
                                       static_cast<size_t>(t.numel()));
                } else {
                    convert_bf16_to_f32(t.data<uint16_t>(), reinterpret_cast<float*>(staged),
                                        static_cast<size_t>(t.numel()));
                }
                src = staged;
                at += room;
            } else {
                const bool narrow = t.dtype() != device;
                src = keep_alive.emplace_back(narrow ? HostTensor::from_vector(DType::F32, t.shape(), t.to_f32()) : t)
                          .raw();
            }
            q_.memcpy(ptr(plan, v), src, bytes);
            if (trace_) {
                const Loc& l = plan.locs[static_cast<size_t>(v.node)][static_cast<size_t>(v.index)];
                std::fprintf(stderr, "sycl: input %s %zu bytes at arena offset %lld of %zu (store %d)%s\n",
                             input_name(v).c_str(), bytes, static_cast<long long>(l.offset),
                             shared_.workspace->arena_bytes(), static_cast<int>(l.store), room > 0 ? ", staged" : "");
                q_.wait_and_throw();
            }
        }
        return at;
    }

    // The outputs a run asked for (all of them when `only` is empty), waiting for the step: a small one through the
    // session's staging from `staged_at` on, a large one into its host tensor.
    void download_outputs(const Plan& plan, const Step& step, std::span<const std::string> only, size_t staged_at,
                          TensorMap& outputs) {
        struct Result {
            const std::string* name;
            HostTensor t;
            const char* staged;  // where its bytes wait in the staging, or null
        };
        std::vector<Result> results;
        for (const auto& out : graph_.outputs()) {
            if (!only.empty() && std::find(only.begin(), only.end(), out.name) == only.end()) continue;
            const Value v = out.value;
            const DType dt = dtype_[static_cast<size_t>(v.node)][static_cast<size_t>(v.index)];
            HostTensor t(dt, resolve(plan.shapes[static_cast<size_t>(v.node)][static_cast<size_t>(v.index)], step));
            const char* staged = nullptr;
            if (const size_t room = staged_bytes(t.nbytes(), shared_.staging.most_out()); room > 0) {
                char* to = shared_.staging.get() + staged_at;
                q_.memcpy(to, ptr(plan, v), t.nbytes());
                staged = to;
                staged_at += room;
            } else {
                q_.memcpy(t.raw(), ptr(plan, v), t.nbytes());
            }
            results.push_back({&out.name, std::move(t), staged});
        }
        q_.wait_and_throw();
        for (Result& r : results) {
            if (r.staged != nullptr) std::memcpy(r.t.raw(), r.staged, r.t.nbytes());
            outputs[*r.name] = std::move(r.t);
        }
    }

    // The current sequence's slots after a step of `step` that succeeded.
    void commit(const Step& step) {
        if (writes_kv_) {
            for (size_t j = 0; j < kv_slot_.size(); ++j) {
                if (kv_written_[j]) shared_.kv[kv_slot_[j]].len = step.kv_len;
            }
        }
        for (size_t k = 0; k < fixed_slot_.size(); ++k) {
            SharedFixed& st = shared_.fixed[fixed_slot_[k]];
            st.state.cur = 1 - st.state.cur;
            st.base = st.tokens;
            st.replay = rewinding_;  // the step's inputs went to st.inputs (or its logs)
            st.tokens += step.tokens;
            if (fixed_fused_[k] != 0) {  // the fused path ran the pending rows first; a short step holds its own
                st.prev_pending = st.pending;
                st.held = rewinding_;
                st.pending = rewinding_ ? step.tokens : 0;
                if (rewinding_) st.log_cur = 1 - st.log_cur;
            }
        }
    }

    // The per-segment state of each stateful node that runs as one launch over a step's segments (seg_state_at_,
    // seg_kv_at_, seg_attn_at_: where its entries start, -1 for a node that runs a segment at a time): the
    // convolutions, the gated delta rule where its lanes kernel takes the shape, the KV appends of an f16 or a
    // quantized cache, and attention where the per-row kernel takes a segment (decode). Each entry holds its
    // sequence's buffers (read with that sequence current), and the tables reach the device in one copy. A segment of
    // up to rewind_tokens tokens (a verify) also keeps its conv and recurrent inputs in its sequence's slot, for a
    // truncate inside it (StateSegment::keep).
    void segment_tables(std::span<const Segment> segments, std::span<const Step> steps, int64_t current) {
        const auto& nodes = graph_.nodes();
        const auto count = static_cast<int64_t>(segments.size());
        seg_state_at_.assign(nodes.size(), -1);
        seg_kv_at_.assign(nodes.size(), -1);
        seg_attn_at_.assign(nodes.size(), -1);
        seg_count_ = count;
        seg_max_tokens_ = 0;
        seg_keeps_ = false;
        for (const Step& s : steps) {
            seg_max_tokens_ = std::max(seg_max_tokens_, s.tokens);
            seg_keeps_ = seg_keeps_ || s.tokens <= shared_.rewind_tokens;
        }
        int64_t states = 0, kvs = 0, attns = 0;
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& n = nodes[i];
            const auto dims = [&](size_t k) -> const Dims& { return graph_.type(n.inputs[k]).shape; };
            const bool lanes = n.kind == OpKind::GatedDelta && dims(2).back() % 16 == 0 &&
                               (dims(0).back() == 64 || dims(0).back() == 128 || gdn_[i] >= 0);
            if (n.kind == OpKind::CausalConv || n.kind == OpKind::DynamicConv || lanes) {
                seg_state_at_[i] = states;
                states += count;
            } else if (n.kind == OpKind::KvCache &&
                       kv_buffers(std::get<graph::KvCacheAttrs>(n.attrs).slot).dtype != DType::F32) {
                seg_kv_at_[i] = kvs;
                kvs += count;
            } else if (n.kind == OpKind::Attention && attn_split_[i] < 0) {
                // the shape of a segment of the most tokens, its keys as many (the kernels' choice by the keys falls
                // at run time, between kernels that both take segments)
                sycl_be::AttentionShape s = attention_shape(i, dims(0), dims(1), 0);
                s.tokens = s.kv_len = seg_max_tokens_;
                if (sycl_be::attention_segments_fit(s, attention_, dt(n.inputs[1]), kv_format_)) {
                    seg_attn_at_[i] = attns;
                    attns += count;
                }
            }
        }
        seg_states_host_.assign(static_cast<size_t>(states), {});
        seg_kv_host_.assign(static_cast<size_t>(kvs), {});
        seg_attn_host_.assign(static_cast<size_t>(attns), {});
        int64_t first = 0;
        for (int64_t j = 0; j < count; ++j) {
            shared_.use(segments[static_cast<size_t>(j)].sequence);
            const Step& st = steps[static_cast<size_t>(j)];
            for (size_t i = 0; i < nodes.size(); ++i) {
                const Node& n = nodes[i];
                if (seg_state_at_[i] >= 0) {
                    const auto& a = std::get<graph::StateAttrs>(n.attrs);
                    const size_t slot = n.kind == OpKind::GatedDelta ? conv_states_ + static_cast<size_t>(a.slot)
                                                                     : static_cast<size_t>(a.slot);
                    SharedFixed& f = shared_.fixed[fixed_slot_[slot]];
                    StateBuffers& b = f.state;
                    sycl_be::StateSegment& e = seg_states_host_[static_cast<size_t>(seg_state_at_[i] + j)];
                    e = {reinterpret_cast<const float*>(b.buf[b.cur].get()),
                         reinterpret_cast<float*>(b.buf[1 - b.cur].get()), first, st.tokens};
                    const bool hold = st.tokens <= shared_.rewind_tokens;
                    if (gdn_conv_[i] >= 0 || gdn_[i] >= 0) {  // the fused path: pending rows, a held step's log
                        keep_place(i, f, e);
                        const sycl_be::GdnLog log = gdn_log(f, hold);
                        for (size_t k = 0; k < 3; ++k) {
                            e.log[k] = log.log[k];
                            e.keep[k] = log.keep[k];
                        }
                        e.pending = log.pending;
                        e.hold = hold;
                    } else {
                        settle(f);
                        if (hold) keep_place(i, f, e);
                    }
                }
                if (seg_attn_at_[i] >= 0) {  // its keys and values: the cache of the KvCache its inputs are
                    const Value cache = n.inputs[1];
                    const KvBuffers& b = kv_buffers(std::get<graph::KvCacheAttrs>(graph_.node(cache).attrs).slot);
                    sycl_be::AttentionSegment& e = seg_attn_host_[static_cast<size_t>(seg_attn_at_[i] + j)];
                    if (b.dtype == kKvCodes) {
                        const sycl_be::KvQuantized kv = kv_streams(b, 0);
                        e = {kv.k.codes, kv.k.scales, kv.v.codes, kv.v.scales, first, st.tokens, 0};
                    } else {
                        e = {b.k.get(), nullptr, b.v.get(), nullptr, first, st.tokens, 0};
                    }
                    e.kv_len = st.kv_len - kv_base(cache);
                }
                if (seg_kv_at_[i] >= 0) {
                    const KvBuffers& b = kv_buffers(std::get<graph::KvCacheAttrs>(n.attrs).slot);
                    const int64_t held = st.kv_len - st.tokens - kv_base(Value{static_cast<int32_t>(i), 0});
                    sycl_be::KvSegment& e = seg_kv_host_[static_cast<size_t>(seg_kv_at_[i] + j)];
                    if (b.dtype == kKvCodes) {
                        const auto [kc, ks] = kv_codes_at(b, false, held * b.heads);
                        const auto [vc, vs] = kv_codes_at(b, true, held * b.heads);
                        e = {kc, vc, ks, vs, first, st.tokens};
                    } else {
                        e = {reinterpret_cast<half*>(b.k.get()) + held * b.row,
                             reinterpret_cast<half*>(b.v.get()) + held * b.row, nullptr, nullptr, first, st.tokens};
                    }
                }
            }
            first += st.tokens;
        }
        shared_.use(current);
        const size_t state_bytes = seg_states_host_.size() * sizeof(sycl_be::StateSegment);
        const size_t kv_bytes = seg_kv_host_.size() * sizeof(sycl_be::KvSegment);
        const size_t attn_bytes = seg_attn_host_.size() * sizeof(sycl_be::AttentionSegment);
        const size_t total = state_bytes + kv_bytes + attn_bytes;
        if (total == 0) return;
        if (seg_tables_.bytes() < total) seg_tables_ = DeviceBuffer(q_, total);
        char* at = seg_tables_.get();
        seg_states_dev_ = reinterpret_cast<const sycl_be::StateSegment*>(at);
        seg_kv_dev_ = reinterpret_cast<const sycl_be::KvSegment*>(at + state_bytes);
        seg_attn_dev_ = reinterpret_cast<const sycl_be::AttentionSegment*>(at + state_bytes + kv_bytes);
        // One copy from pinned memory (from pageable memory a copy costs a fixed fraction of a millisecond on a
        // discrete card); the run waits for it before it returns, so the next one may write the staging again.
        seg_staging_.ensure(total);
        char* staged = seg_staging_.get();
        if (state_bytes > 0) std::memcpy(staged, seg_states_host_.data(), state_bytes);
        if (kv_bytes > 0) std::memcpy(staged + state_bytes, seg_kv_host_.data(), kv_bytes);
        if (attn_bytes > 0) std::memcpy(staged + state_bytes + kv_bytes, seg_attn_host_.data(), attn_bytes);
        q_.memcpy(at, staged, total);
    }

    // The shapes node i's launch reads over a segment's rows `r` (launch with rows_): each value with the token axis
    // first, `r.count` rows of it.
    void segment_shapes(size_t i, const Plan& p, const Rows& r) {
        const Node& n = graph_.nodes()[i];
        const auto rows_of = [&](const Value& v) {
            Dims d = p.shapes[static_cast<size_t>(v.node)][static_cast<size_t>(v.index)];
            if (graph_.type(v).shape[0] == kT) d[0] = r.count;
            return d;
        };
        seg_in_.clear();
        for (const Value& v : n.inputs) seg_in_.push_back(rows_of(v));
        seg_out_ = rows_of(Value{static_cast<int32_t>(i), 0});
    }

    // Where a value's rows start in a launch over a segment (rows_): a value with the token axis first, at the
    // segment's first row.
    char* at_rows(const Plan& p, const Value& v) const {
        char* base = ptr(p, v);
        if (graph_.type(v).shape.empty() || graph_.type(v).shape[0] != kT) return base;
        const Dims& d = p.shapes[static_cast<size_t>(v.node)][static_cast<size_t>(v.index)];
        return base + rows_->first * (numel(d) / d[0]) * static_cast<int64_t>(dtype_size(dt(v)));
    }

    // The nodes a run asked for the outputs `only` launches: what those outputs and the state slots read, and every
    // matmul of a sibling launch one of them is in.
    const std::vector<char>& live_for(std::span<const std::string> only) {
        std::string key;
        for (const std::string& name : only) key += name + '\n';
        const auto it = live_.find(key);
        if (it != live_.end()) return it->second;
        const auto& nodes = graph_.nodes();
        std::vector<char> live(nodes.size(), 0);
        std::vector<size_t> stack;
        const auto need = [&](size_t i) {
            if (live[i] == 0) {
                live[i] = 1;
                stack.push_back(i);
            }
        };
        for (const std::string& name : only) {
            const auto out = std::find_if(graph_.outputs().begin(), graph_.outputs().end(),
                                          [&](const auto& o) { return o.name == name; });
            XS_CHECK(out != graph_.outputs().end(), "sycl: the program has no output '", name, "'");
            need(static_cast<size_t>(out->value.node));
        }
        for (size_t i = 0; i < nodes.size(); ++i) {
            const OpKind kind = nodes[i].kind;
            if (kind == OpKind::KvCache || kind == OpKind::CausalConv || kind == OpKind::DynamicConv ||
                kind == OpKind::GatedDelta || kind == OpKind::BufferWrite || kind == OpKind::BufferScatter) {
                need(i);
            }
        }
        while (!stack.empty()) {
            const size_t i = stack.back();
            stack.pop_back();
            for (const Value& in : nodes[i].inputs) need(static_cast<size_t>(in.node));
            const auto leader = static_cast<size_t>(mm_leader_[i] >= 0 ? mm_leader_[i] : static_cast<int32_t>(i));
            for (const int32_t part : mm_parts_[leader]) need(static_cast<size_t>(part));
            if (gated_lead_[i] >= 0) need(static_cast<size_t>(gated_lead_[i]));    // a gated residual's down launch
            if (gated_dense_[i] >= 0) need(static_cast<size_t>(gated_dense_[i]));  // writes both
            if (pk_of_[i] >= 0) {  // a packed GEMM writes all its outputs at once
                for (const PackedMember& part : pk_groups_[static_cast<size_t>(pk_of_[i])].parts)
                    need(static_cast<size_t>(part.out));
            }
        }
        for (const HeadPlan& h : heads_) {  // a head's MatMul its TopK alone reads (and no output asked for)
            const auto mm = static_cast<size_t>(h.mm);
            const bool asked = std::any_of(only.begin(), only.end(), [&](const std::string& name) {
                const auto out = std::find_if(graph_.outputs().begin(), graph_.outputs().end(),
                                              [&](const auto& o) { return o.name == name; });
                return out->value.node == h.mm;
            });
            const bool read = std::any_of(h.readers.begin(), h.readers.end(),
                                          [&](int32_t c) { return live[static_cast<size_t>(c)] != 0; });
            if (live[mm] != 0 && live[static_cast<size_t>(h.topk)] != 0 && !asked && !read) live[mm] = kHeadMatMul;
        }
        return live_.emplace(std::move(key), std::move(live)).first->second;
    }

    // What a context of `context` tokens and a step of up to `step` tokens need of the device for this program: per KV
    // slot it writes, its bytes at its largest (the whole context; a slot that keeps its window alone, the window and
    // a step) and whether that grows with the context; and the arena of such a step over a full cache.
    struct Need {
        std::map<size_t, std::pair<int64_t, bool>> slots;   // shared slot -> (bytes, grows with the context)
        std::map<std::string, graph::BufferAttrs> buffers;  // persistent row-indexed buffers (exact f32)
        size_t arena = 0;
        size_t scratch = 0;     // the most one launch of the step takes of the session's scratch (scratch_need)
        size_t kv_scratch = 0;  // and of its kv_scratch: a quantized cache decoded for the matrix paths
        size_t staging = 0;     // of the session's pinned host staging, at any step up to this one (staging_bytes)
    };
    Need need(int64_t step, int64_t context) {
        Need n;
        if (!reads_kv_) {
            for (size_t j = 0; j < kv_slot_.size(); ++j) {
                const SharedKv& kv = shared_.kv[kv_slot_[j]];
                const KvTokenBytes b = kv_token_bytes(kv.buf);
                const int64_t per_token = b.k + b.v + b.k_scale + b.v_scale, cap = kv_capacity(kv, step, context);
                n.slots[kv_slot_[j]] = {cap * per_token + group_key_bytes(j, kv, cap), !keeps_window(kv)};
            }
        }
        for (const Node& node : graph_.nodes()) {
            if (node.kind != OpKind::BufferScatter && node.kind != OpKind::BufferGather) continue;
            const auto& b = std::get<graph::BufferAttrs>(node.attrs);
            n.buffers.emplace(b.label, b);
        }
        const int64_t tokens = std::min(step, context);
        const Plan& plan = plan_for(Step{tokens, context});
        n.arena = plan.arena_bytes;
        const sycl_be::AttentionScratch r = scratch_need(plan, tokens, context);
        n.scratch = r.scratch;
        n.kv_scratch = r.kv_scratch;
        n.staging = staging_bytes(plan, Step{tokens, context}, /*any_smaller=*/true);
        return n;
    }
    // The most one launch of a step of `tokens` over `context` keys takes of the session's scratch, for the ops that
    // take much of it: an expert bank's grouping and gathered rows, sparse attention's group keys and choices, a
    // matmul's x converted to f16 and its quantized weight dequantized for a GEMM, attention's scores (the GEMM path)
    // or partial rows; and of its kv_scratch, a quantized cache's keys and values decoded. Not counted: attention
    // after a cache, convolutions (conv_band).
    sycl_be::AttentionScratch scratch_need(const Plan& p, int64_t tokens, int64_t context) const {
        const auto shape = [&](const Value& v) -> const Dims& {
            return p.shapes[static_cast<size_t>(v.node)][static_cast<size_t>(v.index)];
        };
        const auto matmul = [&](const Value& x, const Value& w) {  // x [..., k] @ w [n, k]^T
            const Dims& ws = shape(w);
            if (ws.size() != 2) return size_t{0};
            const int64_t k = ws[1], m = numel(shape(x)) / k;
            const bool quantized = device_quantized(dt(w));
            return sycl_be::matmul_scratch_bytes(m, ws[0], k, quantized ? &leaf_quant_[static_cast<size_t>(w.node)]
                                                                        : nullptr,
                                                 dt(w) == DType::F16, dt(x) == DType::F16, quant_);
        };
        // The keys a cache holds at the most in such a step: the context, or a window kept alone and the step.
        const auto cache_keys = [&](const Value& cache) {
            const Node& c = graph_.node(cache);
            if (c.kind != OpKind::KvCache && c.kind != OpKind::KvRead) return context;
            const auto slot = static_cast<size_t>(std::get<graph::KvCacheAttrs>(c.attrs).slot);
            return kv_capacity(shared_.kv[kv_slot_[slot]], tokens, context);
        };
        size_t most = 0, kv_most = 0;
        for (size_t i = 0; i < graph_.nodes().size(); ++i) {
            const Node& n = graph_.nodes()[i];
            if (p.alias[i] != 0) continue;
            if (n.kind == OpKind::Attention && dt(n.inputs[1]) == kKvCodes) {
                const Dims& qs = shape(n.inputs[0]);
                const sycl_be::AttentionScratch a = sycl_be::attention_quantized_scratch_bytes(
                    attention_shape(i, qs, shape(n.inputs[1]), cache_keys(n.inputs[1])), attention_, kv_format_,
                    precision_ == DType::F16);
                most = std::max(most, a.scratch);
                kv_most = std::max(kv_most, a.kv_scratch);
            } else if (n.kind == OpKind::MatMul && gather_dot_[i] == 0) {
                const size_t lead = mm_leader_[i] >= 0   ? static_cast<size_t>(mm_leader_[i])
                                    : gated_lead_[i] >= 0 ? static_cast<size_t>(gated_lead_[i])
                                                          : i;
                if (const GatedDown g = gated_down_group(lead, p, false); g.count > 0) {  // a gated residual's down
                    if (lead == i) {
                        const int64_t k = shape(n.inputs[1])[1], m = numel(shape(n.inputs[0])) / k;
                        most = std::max(most, sycl_be::gated_down_scratch(g.parts, g.count, g.dense_ptr(), m, k,
                                                                          quant_.compute_units));
                    }
                } else {
                    most = std::max(most, matmul(n.inputs[0], n.inputs[1]));
                }
            } else if (n.kind == OpKind::GatedStreamRead && up_mix_[i] >= 0) {  // silu's output in f16
                const int64_t rank = graph_.type(gated_reads_[static_cast<size_t>(up_mix_[i])].up).shape[1];
                const int64_t rows = numel(p.shapes[i][0]) / p.shapes[i][0].back();
                most = std::max(most, sycl_be::gated_up_mix_scratch(rows, rank));
            } else if (n.kind == OpKind::Add && mm_add_[i] >= 0) {  // a residual GEMM: x and w are its reads 1 and 2
                most = std::max(most, matmul(reads_[i][1], reads_[i][2]));
            } else if (n.kind == OpKind::Attention && !std::get<graph::AttentionAttrs>(n.attrs).after_cache &&
                       dt(n.inputs[1]) != kKvCodes) {
                const Dims& qs = shape(n.inputs[0]);
                const Dims& ks = shape(n.inputs[1]);
                const sycl_be::AttentionShape s =
                    attention_shape(i, qs, ks, graph_.type(n.inputs[1]).shape[0] == kL && qs.size() != 4
                                                   ? cache_keys(n.inputs[1])
                                                   : ks[0]);
                const Value k = attn_split_[i] >= 0 ? reads_[i][1] : n.inputs[1];
                most = std::max(most, sycl_be::attention_scratch_bytes(
                                          s, attention_, dt(k) == DType::F16, dt(n.inputs[0]) == DType::F16,
                                          dt(Value{static_cast<int32_t>(i), 0}) == DType::F16, attn_split_[i] >= 0));
            } else if (n.kind == OpKind::GatedDelta && gdn_[i] >= 0) {  // the chunked scan's operands
                const GdnPlan& g = gdns_[static_cast<size_t>(gdn_[i])];
                if (gdn_scan_ && sycl_be::gdn_scan_fits(g.shape) && tokens >= gdn_scan_rows_)
                    most = std::max(most, sycl_be::gdn_scan_scratch_bytes(g.shape, tokens / 64));
            } else if (moe_[i] >= 0) {  // a MoE block's launches (plan_moe)
                const MoePlan& m = moes_[static_cast<size_t>(moe_[i])];
                most = std::max(most,
                                sycl_be::moe_block_scratch(moe_weights(m), numel(shape(m.x)) / m.hidden, quant_.w4a8));
            } else if (n.kind == OpKind::ExpertMatMul && device_quantized(dt(n.inputs[1]))) {
                const Dims& ws = shape(n.inputs[1]);
                const Dims& is = shape(n.inputs[2]);
                most = std::max(most, sycl_be::expert_matmul_bank_scratch(
                                          leaf_quant_[static_cast<size_t>(n.inputs[1].node)], is[0] * is[1], ws[0],
                                          ws[1], ws[2], quant_));
            } else if (n.kind == OpKind::Candidates) {
                const Dims& ls = shape(n.inputs[0]);
                most = std::max(most, sycl_be::candidates_scratch(ls[0], ls[1]));
            } else if (n.kind == OpKind::TopK) {
                const Dims& xs = shape(n.inputs[0]);
                most = std::max(most, sycl_be::topk_scratch(numel(xs) / xs.back(), xs.back(),
                                                            std::get<graph::TopKAttrs>(n.attrs).k));
                if (head_of_[i] >= 0) {  // its two stages (head_runs)
                    const HeadPlan& h = heads_[static_cast<size_t>(head_of_[i])];
                    const int64_t m = numel(shape(h.x)) / h.k;
                    if (m <= sycl_be::kTwoStageMaxRows) {
                        most = std::max(most, sycl_be::two_stage_head_scratch(m, h.n, h.k));
                    }
                }
            } else if (n.kind == OpKind::SparseAttention) {
                most = std::max(most, sparse_attention_scratch(i, tokens, context).total());
                const auto& a = std::get<graph::SparseAttentionAttrs>(n.attrs);
                const sycl_be::AttentionShape s =
                    sparse_dense_shape(i, tokens, std::min(context, a.budget + a.group - 1));
                if (sycl_be::attention_paged_runs(s, attention_, dt(n.inputs[1]), kv_format_)) {
                    most = std::max(most, sycl_be::paged_attention_scratch_bytes(s, tokens));
                } else if (sycl_be::attention_esimd_runs(s, attention_, dt(n.inputs[1]), kv_format_)) {
                    most = std::max(most, sycl_be::flash256_attention_scratch_bytes(s));
                }
            }
        }
        return {most, kv_most};
    }
    // The KV slots this program writes at the capacity need() bills (no slot holds anything yet).
    void reserve_kv(int64_t step) {
        if (!writes_kv_) return;
        for (size_t j = 0; j < kv_slot_.size(); ++j) {
            if (!kv_written_[j]) continue;
            SharedKv& kv = shared_.kv[kv_slot_[j]];
            KvBuffers& b = kv.buf;
            const int64_t cap = kv_capacity(kv, step, max_context_);
            if (b.capacity >= cap) continue;
            const KvTokenBytes bytes = kv_token_bytes(b);
            b.k = DeviceBuffer(q_, static_cast<size_t>(cap * bytes.k));
            b.v = DeviceBuffer(q_, static_cast<size_t>(cap * bytes.v));
            b.k_scale = DeviceBuffer(q_, static_cast<size_t>(cap * bytes.k_scale));
            b.v_scale = DeviceBuffer(q_, static_cast<size_t>(cap * bytes.v_scale));
            b.group_keys = DeviceBuffer(q_, static_cast<size_t>(group_key_bytes(j, kv, cap)));
            b.capacity = cap;
            kv.base = kv.keyed = 0;
        }
    }

    // No KV, conv or recurrent slot: every run stands alone.
    bool stateless() const { return kv_slot_.empty() && fixed_slot_.empty(); }

    // Tokens in the slots this program writes (they agree after every run and truncate).
    int64_t cached() const {
        for (size_t j = 0; j < kv_slot_.size(); ++j) {
            if (kv_written_[j]) return shared_.kv[kv_slot_[j]].len;
        }
        if (!fixed_slot_.empty()) return shared_.fixed[fixed_slot_[0]].tokens;
        return 0;
    }

    void truncate(int64_t n) {
        const int64_t have = cached();
        XS_CHECK(n >= 0 && n <= have, "cannot truncate to ", n, " tokens; ", have, " are cached");
        for (size_t i : fixed_slot_) {  // checked first: a refusal changes nothing
            const SharedFixed& f = shared_.fixed[i];
            XS_CHECK(n == f.tokens || n == 0 || (f.base >= 0 && (n == f.base || (f.replay && n > f.base))),
                     "cannot truncate to ", n, " tokens: conv and recurrent state summarize the whole sequence (the ",
                     "last step can be undone whole; a count inside it only when it had up to rewind_tokens tokens)");
        }
        if (writes_kv_) {
            for (size_t j = 0; j < kv_slot_.size(); ++j) {
                if (!kv_written_[j]) continue;
                const SharedKv& s = shared_.kv[kv_slot_[j]];
                XS_CHECK(n == 0 || s.base == 0 || n - s.spec.sliding_window >= s.base, "cannot truncate to ", n,
                         " tokens: kv slot '", s.spec.label, "' keeps the ", s.spec.sliding_window,
                         " tokens before its last step and holds none before token ", s.base);
            }
            for (size_t j = 0; j < kv_slot_.size(); ++j) {
                if (!kv_written_[j]) continue;
                shared_.kv[kv_slot_[j]].len = n;
                shared_.kv[kv_slot_[j]].keyed = std::min(shared_.kv[kv_slot_[j]].keyed, n);
                if (n == 0) shared_.kv[kv_slot_[j]].base = 0;
            }
        }
        for (size_t f : fixed_slot_) rewind(shared_.fixed[f], n);
        q_.wait_and_throw();
    }

    // Session::save_state: each conv and recurrent slot's state, then each KV slot's part (empty unless it keeps only
    // its window: the rows of that window it holds, after their count, stream by stream).
    StateSnapshot save_state() const {
        StateSnapshot s;
        s.tokens = cached();
        for (size_t f : fixed_slot_) {
            const SharedFixed& slot = shared_.fixed[f];
            const StateBuffers& st = slot.state;
            std::vector<uint8_t>& part = s.parts.emplace_back(st.bytes);
            const void* src = st.buf[st.cur].get();
            if (slot.pending > 0) {  // the state with its pending rows run, the slot as it was
                auto* tmp = static_cast<float*>(shared_.get(st.bytes));
                settle_into(slot, tmp);
                src = tmp;
            }
            q_.memcpy(part.data(), src, st.bytes).wait();
        }
        if (!reads_kv_) {
            for (size_t k : kv_slot_) {
                const SharedKv& kv = shared_.kv[k];
                std::vector<uint8_t>& part = s.parts.emplace_back();
                if (!keeps_window(kv)) continue;
                const int64_t rows = std::min(kv.len - kv.base, kv.spec.sliding_window);
                part.resize(sizeof rows + static_cast<size_t>(rows * kv_token_bytes(kv.buf).total()));
                std::memcpy(part.data(), &rows, sizeof rows);
                size_t at = sizeof rows;
                for_each_stream(kv.buf, [&](const DeviceBuffer& buf, int64_t per_token) {
                    const int64_t first = kv.len - rows - kv.base;  // the window's first row in the buffers
                    q_.memcpy(part.data() + at, buf.get() + first * per_token, static_cast<size_t>(rows * per_token));
                    at += static_cast<size_t>(rows * per_token);
                });
            }
        }
        q_.wait_and_throw();
        return s;
    }

    // Session::copy_prefix: `from` is the source sequence's slots; its full KV slots' first `tokens` rows, stream by
    // stream (a slot that keeps only its window takes its rows from restore_state).
    void copy_prefix(const std::vector<SharedKv>& from, int64_t tokens) {
        if (reads_kv_) return;
        for (size_t k : kv_slot_) {
            XS_CHECK(from[k].len >= tokens && (keeps_window(shared_.kv[k]) || from[k].base == 0), "sycl: kv slot '",
                     from[k].spec.label, "' of the source holds tokens ", from[k].base, " to ", from[k].len,
                     ", not its first ", tokens);
        }
        // A full slot emptied first, so growing it moves nothing; a windowed one holds none.
        for (size_t k : kv_slot_) {
            SharedKv& d = shared_.kv[k];
            d.len = keeps_window(d) ? tokens : 0;
            d.base = d.len;
            d.keyed = 0;  // the rows change: the group keys are made again from the copy
        }
        ensure_kv_capacity(tokens);
        for (size_t k : kv_slot_) {
            SharedKv& d = shared_.kv[k];
            if (!keeps_window(d)) {
                const KvBuffers& s = from[k].buf;
                const KvTokenBytes bytes = kv_token_bytes(d.buf);
                const auto copy = [&](DeviceBuffer& dst, const DeviceBuffer& src, int64_t per_token) {
                    if (per_token > 0) q_.memcpy(dst.get(), src.get(), static_cast<size_t>(tokens * per_token));
                };
                copy(d.buf.k, s.k, bytes.k);
                copy(d.buf.v, s.v, bytes.v);
                copy(d.buf.k_scale, s.k_scale, bytes.k_scale);
                copy(d.buf.v_scale, s.v_scale, bytes.v_scale);
            }
            d.len = tokens;
        }
        q_.wait_and_throw();
    }

    void restore_state(const StateSnapshot& s) {
        const size_t kvs = reads_kv_ ? 0 : kv_slot_.size();
        XS_CHECK(s.parts.size() == fixed_slot_.size() + kvs, "sycl: a snapshot of ", s.parts.size(),
                 " slots for a program of ", fixed_slot_.size() + kvs);
        for (size_t i = 0; i < fixed_slot_.size(); ++i) {  // checked first: a refusal changes nothing
            XS_CHECK(s.parts[i].size() == shared_.fixed[fixed_slot_[i]].state.bytes,
                     "sycl: a snapshot of another program's slots");
        }
        const auto window_rows = [&](size_t j) {
            int64_t rows = 0;
            std::memcpy(&rows, s.parts[fixed_slot_.size() + j].data(), sizeof rows);
            return rows;
        };
        for (size_t j = 0; j < kvs; ++j) {
            const SharedKv& kv = shared_.kv[kv_slot_[j]];
            const std::vector<uint8_t>& part = s.parts[fixed_slot_.size() + j];
            if (keeps_window(kv)) {
                XS_CHECK(part.size() >= sizeof(int64_t) && part.size() == sizeof(int64_t) +
                             static_cast<size_t>(window_rows(j) * kv_token_bytes(kv.buf).total()),
                         "sycl: kv slot '", kv.spec.label, "' is not the snapshot's");
            } else {
                XS_CHECK(part.empty() && kv.len >= s.tokens, "sycl: kv slot '", kv.spec.label, "' holds ", kv.len,
                         " tokens, the snapshot ", s.tokens);
            }
        }
        for (size_t i = 0; i < fixed_slot_.size(); ++i) {
            SharedFixed& f = shared_.fixed[fixed_slot_[i]];
            q_.memcpy(f.state.buf[f.state.cur].get(), s.parts[i].data(), f.state.bytes);
            f.tokens = s.tokens;
            f.base = -1;
            f.replay = false;
            f.pending = f.prev_pending = 0;
            f.held = false;
        }
        for (size_t j = 0; j < kvs; ++j) {  // a windowed slot holds the snapshot's rows, from its buffers' start
            SharedKv& kv = shared_.kv[kv_slot_[j]];
            kv.len = s.tokens;
            kv.keyed = std::min(kv.keyed, s.tokens);
            if (keeps_window(kv)) kv.base = s.tokens - window_rows(j);
        }
        ensure_kv_capacity(s.tokens);
        for (size_t j = 0; j < kvs; ++j) {
            SharedKv& kv = shared_.kv[kv_slot_[j]];
            if (!keeps_window(kv)) continue;
            const int64_t rows = window_rows(j);
            size_t at = sizeof rows;
            for_each_stream(kv.buf, [&](const DeviceBuffer& buf, int64_t per_token) {
                q_.memcpy(buf.get(), s.parts[fixed_slot_.size() + j].data() + at,
                          static_cast<size_t>(rows * per_token));
                at += static_cast<size_t>(rows * per_token);
            });
        }
        q_.wait_and_throw();
    }

    // The q4 copies of this program's heads (SyclSession::make_heads), into the session's shared ones.
    void make_heads(int64_t& free_bytes, bool on) {
        for (const HeadPlan& h : heads_) {
            const sycl_be::QuantWeight& w8 = leaf_quant_[static_cast<size_t>(h.w.node)];
            if (shared_.heads.count(w8.codes) != 0) continue;
            const auto bytes = static_cast<int64_t>(sycl_be::two_stage_head_bytes(h.n, h.k));
            const std::string& name = std::get<graph::WeightAttrs>(graph_.node(h.w).attrs).name;
            if (!on && free_bytes - bytes < kHeadReserveBytes) {
                log::info("sycl: no two-stage head for ", name, ": its q4 copy (", bytes >> 20, " MiB) would leave ",
                          (free_bytes - bytes) >> 20, " MiB of the device");
                continue;
            }
            SyclShared::HeadCopy& c = shared_.heads[w8.codes];
            c.mem = DeviceBuffer(q_, static_cast<size_t>(bytes));
            sycl_be::two_stage_head_make(q_, w8, h.n, h.k, c.mem.get(), c.head);
            q_.wait_and_throw();
            free_bytes -= bytes;
            log::info("sycl: a two-stage head for ", name, " (", h.n, " x ", h.k, "): its q4 copy, ", bytes >> 20,
                      " MiB");
        }
    }

private:
    // Brings a conv or recurrent slot to `n` tokens: kept, zeroed, or replayed from the state before the last step
    // (the other buffer) through the kept inputs, into the current buffer.
    void rewind(SharedFixed& f, int64_t n) {
        StateBuffers& st = f.state;
        if (n == f.tokens) return;
        if (n == 0) {
            q_.memset(st.buf[st.cur].get(), 0, st.bytes);
            f.tokens = 0;
            f.base = -1;
            f.pending = f.prev_pending = 0;
            f.held = false;
            return;
        }
        const int64_t m = n - f.base;  // truncate checked base <= n
        if (f.held) {  // the state buffer holds the state before the step: its first m rows wait in the log
            f.pending = m;
            f.tokens = n;
            return;
        }
        const auto* before = reinterpret_cast<const float*>(st.buf[1 - st.cur].get());
        auto* now = reinterpret_cast<float*>(st.buf[st.cur].get());
        const auto in = [&](size_t i) { return reinterpret_cast<const float*>(f.inputs[i].get()); };
        if (m == 0) {
            q_.memcpy(now, before, st.bytes);
            f.pending = f.prev_pending;  // what the undone step ran first, still in the log it read
        } else if (f.conv) {
            // the window is the last kernel - 1 rows of [before; x[0, m)]
            const int64_t past = f.kernel - 1;
            const int64_t from_before = std::max<int64_t>(0, past - m);
            const auto row = static_cast<size_t>(f.channels) * sizeof(float);
            if (from_before > 0) q_.memcpy(now, before + (past - from_before) * f.channels, from_before * row);
            if (past - from_before > 0) {
                q_.memcpy(now + from_before * f.channels, in(0) + (m - (past - from_before)) * f.channels,
                          (past - from_before) * row);
            }
        } else {
            auto* out = static_cast<float*>(get(static_cast<size_t>(m * f.v_heads * f.value_dim) * sizeof(float)));
            sycl_be::gated_delta(q_, in(0), in(0), in(1), in(2), in(3), before, now, out, m, f.k_heads, f.v_heads,
                                 f.key_dim, f.value_dim, f.eps);
        }
        f.tokens = n;
    }

    // A fused slot's state with its pending rows run, into `dst` (the state buffer itself, through scratch, or another
    // buffer): the conv's window after them, or gated_delta_rows over them (a step of no rows of its own).
    void settle_into(const SharedFixed& f, float* dst) const {
        const StateBuffers& st = f.state;
        const auto* now = reinterpret_cast<const float*>(st.buf[st.cur].get());
        const auto logged = [&](size_t i) { return reinterpret_cast<const float*>(f.logs[f.log_cur][i].get()); };
        if (f.conv) {  // the last kernel - 1 rows of [window; pending rows]
            const int64_t past = f.kernel - 1;
            sycl_be::CopyPart parts[sycl_be::kCopyParts];
            int count = 0;
            for (int64_t j = 0; j < past; ++j) {
                const int64_t r = f.pending + j;
                const float* src = r < past ? now + r * f.channels : logged(0) + (r - past) * f.channels;
                parts[count++] = {src, dst + j * f.channels, f.channels};
            }
            sycl_be::copy_parts(q_, parts, count);
            return;
        }
        sycl_be::GdnLog log;
        for (size_t k = 0; k < 3; ++k) log.log[k] = logged(k);
        log.pending = f.pending;
        const sycl_be::GdnShape shape{f.k_heads, f.v_heads, f.key_dim, f.value_dim, f.kernel, f.tiled};
        const sycl_be::GdnGates gates{nullptr, nullptr, f.v_heads, f.dt_bias, f.neg_a};
        sycl_be::gated_delta_rows(q_, shape, nullptr, gates, now, dst, nullptr, 0, log);
    }
    // A slot an op off the fused path reads, or one about to be saved whole: its pending rows run into its state buffer
    // (no step to undo into after that).
    void settle(SharedFixed& f) {
        if (f.pending == 0) return;
        StateBuffers& st = f.state;
        auto* tmp = static_cast<float*>(get(st.bytes));
        settle_into(f, tmp);
        q_.memcpy(st.buf[st.cur].get(), tmp, st.bytes);
        f.pending = f.prev_pending = 0;
        f.held = false;
        f.base = -1;
    }

    // Room in `f` for a short step's rows of the fused path, `rows` values each per token, in both logs.
    void hold_logs(SharedFixed& f, const std::vector<int64_t>& rows) {
        if (f.log_row == rows) return;
        XS_CHECK(f.pending == 0, "sycl: slot '", f.label, "' changes its log with rows pending");
        for (auto& set : f.logs) {
            set.clear();
            for (const int64_t row : rows) {
                const int64_t tokens = std::max<int64_t>(shared_.rewind_tokens, 1);
                set.emplace_back(q_, static_cast<size_t>(tokens * row) * sizeof(float));
            }
        }
        f.log_row = rows;
    }
    // What a fused launch over the current sequence's slot `f` reads and writes of its logs: the pending rows the
    // newest log holds, and with `hold` (a step that may be cut back inside) the other log for its own rows.
    sycl_be::GdnLog gdn_log(SharedFixed& f, bool hold) const {
        sycl_be::GdnLog log;
        log.pending = f.pending;
        log.hold = hold;
        for (size_t k = 0; k < f.log_row.size() && k < 3; ++k) {
            if (f.pending > 0) log.log[k] = reinterpret_cast<const float*>(f.logs[f.log_cur][k].get());
            if (hold) log.keep[k] = reinterpret_cast<float*>(f.logs[1 - f.log_cur][k].get());
        }
        return log;
    }

    // Keeps a short step's per-token inputs of a conv or recurrent op for rewind (SharedFixed).
    void keep_inputs(SharedFixed& f, std::initializer_list<std::pair<const float*, int64_t>> inputs, int64_t tokens) {
        std::vector<int64_t> rows;
        for (const auto& [ptr, row] : inputs) rows.push_back(row);
        hold_inputs(f, rows);
        sycl_be::CopyPart parts[sycl_be::kCopyParts];
        int count = 0;
        for (const auto& [ptr, row] : inputs) {
            parts[count] = {ptr, reinterpret_cast<float*>(f.inputs[static_cast<size_t>(count)].get()), tokens * row};
            ++count;
        }
        sycl_be::copy_parts(q_, parts, count);  // one launch a slot: a verify step keeps the inputs of every layer
    }

    // Room in `f` for a short step's per-token inputs of `rows` values each.
    void hold_inputs(SharedFixed& f, const std::vector<int64_t>& rows) {
        if (f.input_row == rows) return;
        f.inputs.clear();
        for (const int64_t row : rows) {
            f.inputs.emplace_back(q_, static_cast<size_t>(shared_.rewind_tokens * row) * sizeof(float));
        }
        f.input_row = rows;
    }

    // A segment that may be cut back inside: what its sequence's slot `f` needs to replay node `n` (the op's sizes,
    // room for its inputs), and where in it the segment's inputs go (e.keep), as the launch's keep_inputs would.
    void keep_place(size_t i, SharedFixed& f, sycl_be::StateSegment& e) {
        const Node& n = graph_.nodes()[i];
        const auto dims = [&](size_t k) -> const Dims& { return graph_.type(n.inputs[k]).shape; };
        if (n.kind == OpKind::GatedDelta && gdn_[i] >= 0) {  // the fused path's rows (run_gdn_delta)
            const GdnPlan& g = gdns_[static_cast<size_t>(gdn_[i])];
            fused_keep(f, g, sycl_be::GdnGates{nullptr, nullptr, 0, leaf_f32(g.dt_bias), leaf_f32(g.neg_a)});
            return;
        } else if (n.kind == OpKind::CausalConv && gdn_conv_[i] >= 0) {
            fused_conv_keep(f, gdns_[static_cast<size_t>(gdn_conv_[i])]);
            return;
        } else if (n.kind == OpKind::GatedDelta) {
            f.fused = false;
            f.k_heads = dims(0)[1];
            f.v_heads = dims(2)[1];
            f.key_dim = dims(0)[2];
            f.value_dim = dims(2)[2];
            f.eps = std::get<graph::StateAttrs>(n.attrs).qk_l2norm_eps;
            hold_inputs(f, {f.k_heads * f.key_dim, f.v_heads * f.value_dim, f.v_heads, f.v_heads});
        } else {
            f.channels = dims(0)[1];
            f.kernel = n.kind == OpKind::CausalConv ? dims(1)[1] : dims(2)[2];
            hold_inputs(f, {f.channels});
        }
        for (size_t t = 0; t < f.inputs.size(); ++t) e.keep[t] = reinterpret_cast<float*>(f.inputs[t].get());
    }

    // After a stateful node's launch over the segments: the inputs of those that may be cut back (keep_place).
    void keep_segment_inputs(std::initializer_list<std::pair<const float*, int64_t>> inputs) {
        if (!seg_keeps_) return;
        sycl_be::SegmentInputs in;
        for (const auto& [ptr, row] : inputs) {
            in.src[in.count] = ptr;
            in.row[in.count++] = row;
        }
        sycl_be::keep_segment_inputs(q_, in, seg_state_, seg_count_, seg_max_tokens_);
    }

    size_t shared_kv(const graph::KvSlot& spec) {
        for (size_t i = 0; i < shared_.kv.size(); ++i) {
            graph::KvSlot& s = shared_.kv[i].spec;
            if (s.label != spec.label) continue;
            XS_CHECK(s.num_kv_heads == spec.num_kv_heads && s.head_dim == spec.head_dim, "sycl: kv slot '",
                     spec.label, "' is declared with two shapes");
            // the widest window of the programs that share it; all of it when one of them reads all
            s.sliding_window =
                s.sliding_window == 0 || spec.sliding_window == 0 ? 0 : std::max(s.sliding_window, spec.sliding_window);
            return i;
        }
        SharedKv k;
        k.spec = spec;
        k.buf.heads = spec.num_kv_heads;
        k.buf.row = spec.num_kv_heads * spec.head_dim;
        shared_.kv.push_back(std::move(k));
        return shared_.kv.size() - 1;
    }

    size_t shared_fixed(bool conv, const std::string& label, size_t elements) {
        const size_t bytes = elements * sizeof(float);
        for (size_t i = 0; i < shared_.fixed.size(); ++i) {
            const SharedFixed& f = shared_.fixed[i];
            if (f.conv != conv || f.label != label) continue;
            XS_CHECK(f.state.bytes == bytes, "sycl: state slot '", label, "' is declared with two sizes");
            return i;
        }
        SharedFixed f;
        f.conv = conv;
        f.label = label;
        f.state = make_state(bytes);
        q_.memset(f.state.buf[0].get(), 0, bytes);
        q_.wait();
        shared_.fixed.push_back(std::move(f));
        return shared_.fixed.size() - 1;
    }

    KvBuffers& kv_buffers(int64_t slot) const { return shared_.kv[kv_slot_[static_cast<size_t>(slot)]].buf; }
    // The first token the buffers of the slot behind `v` hold (0 for a value that is not a KV slot's).
    int64_t kv_base(Value v) const {
        const Node& n = graph_.node(v);
        if (n.kind != OpKind::KvCache && n.kind != OpKind::KvRead) return 0;
        return shared_.kv[kv_slot_[static_cast<size_t>(std::get<graph::KvCacheAttrs>(n.attrs).slot)]].base;
    }
    // Whether a slot keeps only its sliding window: one that attention alone reads, in a session whose conv or
    // recurrent state already rules out cutting the sequence back before its last step (truncate), or that was asked
    // to (SessionOptions::window_kv), so no later step reads the keys before that window.
    bool keeps_window(const SharedKv& s) const {
        return s.spec.sliding_window > 0 && s.attention_only && (window_kv_ || !shared_.fixed.empty());
    }
    // Rows a slot that keeps its window alone holds past its window and a step: it moves its window back to the front
    // of its buffers once in so many tokens, not at every step.
    static constexpr int64_t kWindowSlack = 256;
    // A slot's capacity at its largest: the context, or its window, a step of `step` tokens and kWindowSlack.
    int64_t kv_capacity(const SharedKv& s, int64_t step, int64_t context) const {
        return keeps_window(s) ? std::min(context, s.spec.sliding_window + step + kWindowSlack) : context;
    }
    // The bytes of the group keys program slot j keeps for `tokens` tokens: an indexer's slot (keyed_group_), f16 keys
    // of 2 row values a group of keyed_group_[j] tokens; 0 for any other slot.
    int64_t group_key_bytes(size_t j, const SharedKv& s, int64_t tokens) const {
        const int64_t g = keyed_group_[j];
        return g > 0 ? (tokens + g - 1) / g * 2 * s.buf.row * static_cast<int64_t>(sizeof(half)) : 0;
    }

    // Bytes a token takes in each buffer of a slot.
    struct KvTokenBytes {
        int64_t k = 0, v = 0, k_scale = 0, v_scale = 0;
        int64_t total() const { return k + v + k_scale + v_scale; }
    };
    // f(buffer, bytes a token) for each of a slot's streams that holds anything: keys, values, their scales.
    template <typename F>
    void for_each_stream(const KvBuffers& b, F f) const {
        const KvTokenBytes bytes = kv_token_bytes(b);
        if (bytes.k > 0) f(b.k, bytes.k);
        if (bytes.v > 0) f(b.v, bytes.v);
        if (bytes.k_scale > 0) f(b.k_scale, bytes.k_scale);
        if (bytes.v_scale > 0) f(b.v_scale, bytes.v_scale);
    }
    KvTokenBytes kv_token_bytes(const KvBuffers& b) const {
        if (b.dtype != kKvCodes) {
            const int64_t values = b.row * static_cast<int64_t>(dtype_size(b.dtype));
            return {values, values, 0, 0};
        }
        const quant::KvRowBytes k = quant::kv_row_bytes(kv_format_.k, b.row / b.heads);
        const quant::KvRowBytes v = quant::kv_row_bytes(kv_format_.v, b.row / b.heads);
        return {b.heads * k.codes, b.heads * v.codes, b.heads * k.scales, b.heads * v.scales};
    }
    // A quantized slot's keys and values from row `first` (a token's head) on.
    sycl_be::KvQuantized kv_streams(const KvBuffers& b, int64_t first) const {
        const auto [kc, ks] = kv_codes_at(b, false, first);
        const auto [vc, vs] = kv_codes_at(b, true, first);
        return {{kv_format_.k, kc, ks}, {kv_format_.v, vc, vs}};
    }
    // Where row `first` of a quantized slot's keys (`values`: its values) sits: its codes and its scales.
    std::pair<uint8_t*, uint8_t*> kv_codes_at(const KvBuffers& b, bool values, int64_t first) const {
        const quant::KvRowBytes bytes = quant::kv_row_bytes(values ? kv_format_.v : kv_format_.k, b.row / b.heads);
        return {reinterpret_cast<uint8_t*>((values ? b.v : b.k).get()) + first * bytes.codes,
                reinterpret_cast<uint8_t*>((values ? b.v_scale : b.k_scale).get()) + first * bytes.scales};
    }
    StateBuffers& fixed_state(size_t index) { return shared_.fixed[fixed_slot_[index]].state; }

    // sycl_be::Scratch: the session's
    void* get(size_t bytes) override { return shared_.get(bytes); }
    void* get_host(size_t bytes) override { return shared_.get_host(bytes); }

    std::string where(size_t i) const {
        const Node& n = graph_.nodes()[i];
        return str_cat("sycl: node ", i, " (", n.label, ": ", graph::op_name(n.kind), ")");
    }

    DType dt(const Value& v) const { return dtype_[static_cast<size_t>(v.node)][static_cast<size_t>(v.index)]; }

    const std::string& input_name(Value v) const { return std::get<graph::InputAttrs>(graph_.node(v).attrs).name; }

    // A weight stays f16 when every op that reads it (through reshapes, slices and transposes) is a matmul weight or
    // a gather table, a KV slot when only attention reads it as k or v; anything else reads f32.
    bool f16_readers_only(size_t node, const std::vector<std::vector<std::pair<size_t, size_t>>>& consumers) const {
        const auto& nodes = graph_.nodes();
        for (const auto& out : graph_.outputs()) {
            if (static_cast<size_t>(out.value.node) == node) return false;
        }
        bool any = false;
        std::vector<size_t> stack{node};
        while (!stack.empty()) {
            const size_t p = stack.back();
            stack.pop_back();
            for (const auto& [c, k] : consumers[p]) {
                const OpKind kind = nodes[c].kind;
                if (kind == OpKind::Reshape || kind == OpKind::Slice || kind == OpKind::Transpose) {
                    stack.push_back(c);
                    continue;
                }
                if (!((kind == OpKind::MatMul && k == 1) || (kind == OpKind::Gather && k == 0) ||
                      (kind == OpKind::ExpertMatMul && k == 1) || (kind == OpKind::Attention && k > 0) ||
                      (kind == OpKind::SparseAttention && (k == 1 || k == 2 || k == 4 || k == 5)) ||
                      (kind == OpKind::Conv2d && k == 1) ||
                      (kind == OpKind::BiLstm && (k == 1 || k == 2 || k == 5 || k == 6)))) {
                    return false;
                }
                any = true;
            }
        }
        return any;
    }

    // A quantized KV slot needs every reader of its k / v to be an Attention (or a SparseAttention's attention, not its
    // indexer) reading them directly (it decodes them).
    bool attention_reads_only(size_t node, const std::vector<std::vector<std::pair<size_t, size_t>>>& consumers) const {
        for (const auto& out : graph_.outputs()) {
            if (static_cast<size_t>(out.value.node) == node) return false;
        }
        const auto& nodes = graph_.nodes();
        for (const auto& [c, k] : consumers[node]) {
            const int index = nodes[c].inputs[k].index;
            const OpKind kind = nodes[c].kind;
            if ((kind != OpKind::Attention && kind != OpKind::SparseAttention) || static_cast<int>(k) != index + 1) {
                return false;
            }
        }
        return !consumers[node].empty();
    }

    void infer_dtypes() {
        const auto& nodes = graph_.nodes();
        std::vector<std::vector<std::pair<size_t, size_t>>> consumers(nodes.size());
        for (size_t i = 0; i < nodes.size(); ++i) {
            for (size_t k = 0; k < nodes[i].inputs.size(); ++k)
                consumers[static_cast<size_t>(nodes[i].inputs[k].node)].emplace_back(i, k);
        }
        const auto device_type = [&](size_t i, DType t) {
            if (t == DType::Block && quant_.block_float) return DType::F32;  // decoded as it is uploaded
            if (device_quantized(t)) return t;  // check_ops makes sure only matmuls and gathers read it
            if (is_float(t) || is_float_codes(t)) return DType::F32;  // float codes are decoded as they are uploaded
            XS_CHECK(t == DType::I32 || t == DType::I64, where(i), ": dtype ", dtype_name(t), " is not supported");
            return t;
        };
        dtype_.resize(nodes.size());
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& n = nodes[i];
            dtype_[i].assign(n.outputs.size(), DType::F32);
            switch (n.kind) {
                case OpKind::Input:
                case OpKind::Constant:
                case OpKind::Weight:
                    dtype_[i][0] = device_type(i, n.outputs[0].dtype);
                    if (dtype_[i][0] == DType::F32 && precision_ == DType::F16 && f16_readers_only(i, consumers)) {
                        dtype_[i][0] = DType::F16;
                    }
                    break;
                case OpKind::Reshape:
                case OpKind::Slice:
                case OpKind::Transpose:
                    dtype_[i][0] = dt(n.inputs[0]);
                    break;
                case OpKind::KvCache: {
                    // A slot this program only appends to is read by another one (a block drafter's context, written
                    // by its target's programs): it takes the dtype that program gave it, or the one attention reads.
                    const bool unread = consumers[i].empty() &&
                                        std::none_of(graph_.outputs().begin(), graph_.outputs().end(), [&](const auto& o) {
                                            return static_cast<size_t>(o.value.node) == i;
                                        });
                    SharedKv& slot = shared_.kv[kv_slot_[static_cast<size_t>(
                        std::get<graph::KvCacheAttrs>(n.attrs).slot)]];
                    slot.attention_only = slot.attention_only && (unread || attention_reads_only(i, consumers));
                    if (unread && slot.typed) {
                        dtype_[i][0] = dtype_[i][1] = slot.buf.dtype;
                    } else if (kv_format_.k != quant::KvFormat::Float && (unread || attention_reads_only(i, consumers))) {
                        for (const quant::KvFormat f : {kv_format_.k, kv_format_.v}) {
                            XS_CHECK(quant::kv_format_fits(f, slot.spec.head_dim), "sycl: KV format ",
                                     quant::kv_format_name(f), " needs a head_dim that is a multiple of 128; kv slot '",
                                     slot.spec.label, "' has ", slot.spec.head_dim);
                        }
                        dtype_[i][0] = dtype_[i][1] = kKvCodes;
                    } else {
                        dtype_[i][0] = dtype_[i][1] = precision_ == DType::F16 && (unread || f16_readers_only(i, consumers))
                                                          ? DType::F16
                                                          : DType::F32;
                    }
                    break;
                }
                case OpKind::KvRead: {  // in the dtype its writer stores (a program compiled before this one)
                    SharedKv& slot = shared_.kv[kv_slot_[static_cast<size_t>(
                        std::get<graph::KvCacheAttrs>(n.attrs).slot)]];
                    slot.attention_only = slot.attention_only && attention_reads_only(i, consumers);
                    XS_CHECK(slot.typed, "sycl: kv slot '", slot.spec.label, "' is read before a program writes it; ",
                             "compile the writer first");
                    dtype_[i][0] = dtype_[i][1] = slot.buf.dtype;
                    break;
                }
                case OpKind::TopK:
                    dtype_[i][1] = DType::I32;
                    break;
                case OpKind::Sample:
                    dtype_[i][0] = DType::I32;
                    break;
                case OpKind::Candidates:
                    dtype_[i][1] = dtype_[i][3] = DType::I32;
                    break;
                case OpKind::BufferWrite:  // its output holds nothing: a value for the node
                case OpKind::BufferScatter:
                    dtype_[i][0] = DType::I32;
                    break;
                case OpKind::Gather:
                    if (dt(n.inputs[0]) == DType::I32) dtype_[i][0] = DType::I32;
                    break;
                case OpKind::Concat:
                    dtype_[i][0] = dt(n.inputs[0]);
                    break;
                default:
                    break;
            }
        }
    }

    // Operand dtypes and the shapes the kernels support.
    void check_ops() const {
        const auto& nodes = graph_.nodes();
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& n = nodes[i];
            const auto need = [&](size_t k, bool ok, const char* what) {
                XS_CHECK(ok, where(i), ": input ", k, " is ", dtype_name(dt(n.inputs[k])), " on the device; needs ", what);
            };
            const auto is_int = [&](size_t k) { return dt(n.inputs[k]) == DType::I32 || dt(n.inputs[k]) == DType::I64; };
            const auto is_f32 = [&](size_t k) { return dt(n.inputs[k]) == DType::F32; };
            const auto is_fp = [&](size_t k) { return dt(n.inputs[k]) == DType::F32 || dt(n.inputs[k]) == DType::F16; };
            // A quantized weight is read straight from its Weight node (no views) by a matmul or a gather.
            const auto is_packed = [&](size_t k) {
                return device_quantized(dt(n.inputs[k])) && graph_.node(n.inputs[k]).kind == OpKind::Weight;
            };
            switch (n.kind) {
                case OpKind::Input:
                case OpKind::Weight:
                case OpKind::Constant:
                    break;
                case OpKind::BufferWrite:
                case OpKind::BufferScatter:
                    need(0, is_f32(0), "f32");
                    need(1, dt(n.inputs[1]) == DType::I32, "i32");
                    break;
                case OpKind::BufferRead:
                case OpKind::BufferGather:
                    need(0, dt(n.inputs[0]) == DType::I32, "i32");
                    break;
                case OpKind::Reshape:
                case OpKind::Slice:
                case OpKind::Transpose:
                    need(0, !device_quantized(dt(n.inputs[0])), "an unquantized tensor");
                    break;
                case OpKind::Gather:
                    need(0, is_fp(0) || is_packed(0) || dt(n.inputs[0]) == DType::I32,
                         "f16, f32, q8, q4, a GGUF block format or i32");
                    need(1, is_int(1), "i32 or i64");
                    break;
                case OpKind::MatMul: {
                    need(0, is_f32(0), "f32");
                    need(1, is_fp(1) || is_packed(1), "f16, f32, q8, q4 or a GGUF block format");
                    const int64_t k = graph_.type(n.inputs[1]).shape[1];
                    XS_CHECK(!is_packed(1) || k % 32 == 0, where(i), ": a quantized weight needs a multiple of 32 "
                             "columns, got ", k);
                    break;
                }
                case OpKind::Concat:
                    for (size_t k = 1; k < n.inputs.size(); ++k)
                        need(k, dt(n.inputs[k]) == dt(n.inputs[0]), "the dtype of input 0");
                    need(0, !device_quantized(dt(n.inputs[0])), "an unquantized tensor");
                    break;
                case OpKind::ExpertMatMul: {
                    need(0, is_f32(0), "f32");
                    need(1, is_fp(1) || is_packed(1), "f16, f32, q8, q4 or a GGUF block format");
                    need(2, is_int(2), "i32 or i64");
                    const int64_t k = graph_.type(n.inputs[1]).shape[2];
                    XS_CHECK(!is_packed(1) || k % 32 == 0, where(i), ": a quantized expert bank needs a multiple of 32 "
                             "columns, got ", k);
                    break;
                }
                case OpKind::SignMatMul:
                    need(0, is_f32(0), "f32");
                    need(1, dt(n.inputs[1]) == DType::I32, "i32");
                    need(2, is_f32(2), "f32");
                    break;
                case OpKind::PrevRow:
                    need(0, is_f32(0), "f32");
                    break;
                case OpKind::Conv2d:
                    need(0, is_f32(0), "f32");
                    need(1, is_fp(1), "f16 or f32");
                    if (n.inputs.size() == 3) need(2, is_f32(2), "f32");
                    break;
                case OpKind::BiLstm:
                    need(0, is_f32(0), "f32");
                    for (size_t k : {1u, 2u, 5u, 6u}) need(k, is_fp(k), "f16 or f32");
                    for (size_t k : {3u, 4u, 7u, 8u}) need(k, is_f32(k), "f32");
                    XS_CHECK(dt(n.inputs[1]) == dt(n.inputs[2]) && dt(n.inputs[1]) == dt(n.inputs[5]) &&
                                 dt(n.inputs[1]) == dt(n.inputs[6]),
                             where(i), ": bilstm weight dtypes must agree");
                    break;
                case OpKind::GroupNorm:
                    need(0, is_f32(0), "f32");
                    need(1, is_f32(1), "f32");
                    need(2, is_f32(2), "f32");
                    break;
                case OpKind::MhcRoute: {
                    const int64_t s = std::get<graph::MhcRouteAttrs>(n.attrs).streams;
                    XS_CHECK(s == 2 || s == 4, where(i), ": ", s, " streams (the kernel takes 2 or 4)");
                    for (size_t k = 0; k < n.inputs.size(); ++k)
                        need(k, is_f32(k), "f32");
                    break;
                }
                case OpKind::StreamMix:
                case OpKind::GatedStreamRead:
                case OpKind::GatedStreamWrite:
                    for (size_t k = 0; k < n.inputs.size(); ++k)
                        need(k, is_f32(k), "f32");
                    break;
                case OpKind::Rope:
                    need(0, is_f32(0), "f32");
                    need(1, is_int(1), "i32 or i64");
                    need(2, is_f32(2), "f32");
                    if (n.inputs.size() == 4) need(3, dt(n.inputs[3]) == DType::I32, "i32");
                    break;
                case OpKind::Attention: {
                    need(0, is_f32(0), "f32");
                    need(1, is_fp(1) || dt(n.inputs[1]) == kKvCodes, "f16, f32 or a quantized KV slot");
                    need(2, dt(n.inputs[2]) == dt(n.inputs[1]), "the dtype of k");
                    const int64_t d = graph_.type(n.inputs[0]).shape.back();
                    // Past 512 only the GEMM path runs it (a VAE's single head over its channels): not over a
                    // quantized cache, whose kernels read at most 512.
                    XS_CHECK(d % 8 == 0 && (d <= 512 || is_fp(1)), where(i), ": head_dim ", d,
                             " is not supported (a multiple of 8, at most 512 over a quantized KV cache)");
                    const auto& attrs = std::get<graph::AttentionAttrs>(n.attrs);
                    if (attrs.after_cache) {  // the cache's k and v, then the step's, and the cache's bias
                        need(1, is_fp(1), "f16 or f32 (a quantized KV cache is not read after a cache)");
                        need(3, is_f32(3), "f32");
                        need(4, is_f32(4), "f32");
                        if (n.inputs.size() == 6) need(5, is_f32(5), "f32");
                    } else if (attrs.grouped || attrs.reaching) {
                        need(3, dt(n.inputs[3]) == DType::I32, "i32");
                    } else {  // a key bias, or a relative bias and a sink
                        for (size_t k = 3; k < n.inputs.size(); ++k)
                            need(k, is_f32(k), "f32");
                    }
                    break;
                }
                case OpKind::SparseAttention: {
                    need(0, is_f32(0), "f32");
                    need(1, dt(n.inputs[1]) == DType::F16 || dt(n.inputs[1]) == kKvCodes,
                         "an f16 or i8 KV cache (an f32 one, --precision f32, is cpu-ref's)");
                    need(2, dt(n.inputs[2]) == dt(n.inputs[1]), "the dtype of k");
                    need(3, is_f32(3), "f32");
                    need(4, is_fp(4), "f16 or f32");
                    need(5, dt(n.inputs[5]) == dt(n.inputs[4]), "the dtype of the indexer's keys");
                    need(6, is_f32(6), "f32");
                    need(7, is_f32(7), "f32");
                    if (n.inputs.size() == 10) {  // the rows' positions on several axes, and each frequency's axis
                        need(8, is_f32(8), "f32");
                        need(9, dt(n.inputs[9]) == DType::I32, "i32");
                    }
                    check_sparse_attention(i);
                    break;
                }
                case OpKind::Sample: {
                    need(0, is_f32(0), "f32");
                    need(1, is_f32(1), "f32");
                    const int64_t width = graph_.type(n.inputs[0]).shape[1];
                    XS_CHECK(width <= sycl_be::kSampleMaxWidth, where(i), ": rows of ", width, " logits; the device ",
                             "samples rows of at most ", sycl_be::kSampleMaxWidth);
                    break;
                }
                case OpKind::Candidates: {
                    need(0, is_f32(0), "f32");
                    need(1, is_f32(1), "f32");
                    const int64_t width = graph_.type(n.inputs[0]).shape[1];
                    const int64_t k = std::get<graph::TopKAttrs>(n.attrs).k;
                    XS_CHECK(sycl_be::candidates_fit(width, k), where(i), ": ", k, " candidates of rows of ", width,
                             " logits; the device takes up to ", sycl_be::kCandidatesMaxK,
                             " of rows of up to 2,097,152");
                    break;
                }
                case OpKind::GatedDelta: {
                    for (size_t k = 0; k < n.inputs.size(); ++k)
                        need(k, is_f32(k), "f32");
                    const int64_t dk = graph_.type(n.inputs[0]).shape.back();
                    const int64_t dv = graph_.type(n.inputs[2]).shape.back();
                    XS_CHECK(dk % 32 == 0 && dk <= 512 && ((dk / 32) & (dk / 32 - 1)) == 0, where(i), ": key dim ", dk,
                             " is not supported (32 times a power of two, up to 512)");
                    XS_CHECK(dv % 16 == 0 && dv * (dk / 32) <= 1024, where(i), ": value dim ", dv, " with key dim ", dk,
                             " is not supported (value dim a multiple of 16, value dim * key dim / 32 <= 1024)");
                    break;
                }
                default:
                    for (size_t k = 0; k < n.inputs.size(); ++k)
                        need(k, is_f32(k), "f32");
                    break;
            }
        }
        for (const auto& out : graph_.outputs()) {
            const DType d = dt(out.value);
            XS_CHECK(d == DType::F32 || d == DType::I32 || d == DType::I64, "sycl: graph output '", out.name,
                     "' would be ", dtype_name(d), " on the device");
        }
    }

    // Mul(act(x), b) with act in {Silu, GeluTanh, Sigmoid} read only by that Mul and all shapes equal runs as one
    // act_mul; Silu(CausalConv) with the conv read only by the Silu runs inside the conv.
    void plan_fusions(const WeightStore& weights) {
        const auto& nodes = graph_.nodes();
        std::vector<int> readers(nodes.size(), 0);
        for (const Node& n : nodes) {
            for (const Value& in : n.inputs)
                ++readers[static_cast<size_t>(in.node)];
        }
        for (const auto& out : graph_.outputs())
            readers[static_cast<size_t>(out.value.node)] += 2;  // never fuse away a graph output
        fused_.assign(nodes.size(), Fused::No);
        act_mul_.assign(nodes.size(), -1);
        geglu_.assign(nodes.size(), 0);
        packed_only_.assign(nodes.size(), 0);
        packed_mm_.assign(nodes.size(), 0);
        conv_silu_.assign(nodes.size(), 0);
        norm_bias_.assign(nodes.size(), -1);
        norm_shift_.assign(nodes.size(), 0);
        attn_split_.assign(nodes.size(), -1);
        mm_add_.assign(nodes.size(), -1);
        reads_.resize(nodes.size());
        for (size_t i = 0; i < nodes.size(); ++i)
            reads_[i] = nodes[i].inputs;
        plan_moe(readers, weights);
        const auto act_of = [](OpKind k) -> int {
            switch (k) {
                case OpKind::Silu: return static_cast<int>(sycl_be::UnaryOp::Silu);
                case OpKind::GeluTanh: return static_cast<int>(sycl_be::UnaryOp::GeluTanh);
                case OpKind::Sigmoid: return static_cast<int>(sycl_be::UnaryOp::Sigmoid);
                default: return -1;
            }
        };
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& n = nodes[i];
            if (n.kind == OpKind::Mul) {
                const Dims& out = n.outputs[0].shape;
                for (size_t k = 0; k < 2; ++k) {
                    const Value a = n.inputs[k];
                    const Value b = n.inputs[1 - k];
                    const Node& an = graph_.node(a);
                    const int act = act_of(an.kind);
                    const auto u = static_cast<size_t>(a.node);
                    if (act < 0 || readers[u] != 1 || fused_[u] != Fused::No) continue;
                    if (graph_.type(an.inputs[0]).shape != out || graph_.type(b).shape != out) continue;
                    fused_[u] = Fused::Skip;
                    act_mul_[i] = static_cast<int8_t>(act);
                    reads_[i] = {an.inputs[0], b};
                    reads_[u].clear();
                    break;
                }
            } else if (n.kind == OpKind::Silu && fused_[i] == Fused::No) {
                const auto c = static_cast<size_t>(n.inputs[0].node);
                if (nodes[c].kind == OpKind::CausalConv && readers[c] == 1) {
                    conv_silu_[c] = 1;
                    fused_[i] = Fused::Alias;
                }
            }
        }
        plan_gdn(readers);
        plan_norm_gate(readers);
        core_.assign(nodes.size(), -1);
        plan_gdn_core(readers);
        plan_geglu(readers);
        plan_gated_residual(readers, weights);
        // Add(RmsNorm(x, w), c) with c a row vector: one norm with a bias (adaptive norms' shift).
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& n = nodes[i];
            if (n.kind != OpKind::Add || fused_[i] != Fused::No || moe_[i] >= 0) continue;
            const Dims& out = n.outputs[0].shape;
            for (size_t k = 0; k < 2; ++k) {
                const Value x = n.inputs[k];
                const Value other = n.inputs[1 - k];
                const auto u = static_cast<size_t>(x.node);
                const Dims& os = graph_.type(other).shape;
                if (readers[u] != 1 || fused_[u] != Fused::No || graph_.type(x).shape != out ||
                    nodes[u].kind != OpKind::RmsNorm || std::get<graph::NormAttrs>(nodes[u].attrs).axis >= 0 ||
                    (nodes[u].inputs.size() == 2 && graph_.type(nodes[u].inputs[1]).shape.size() != 1) ||
                    os.size() != 1 || out.empty() || os[0] != out.back())
                    continue;
                fused_[u] = Fused::Skip;
                norm_bias_[i] = static_cast<int32_t>(u);
                reads_[i] = nodes[u].inputs;
                reads_[i].push_back(other);
                reads_[u].clear();
                break;
            }
        }
        // LayerNorm(Add(x, c)) with c a row vector and the Add read only by the norm: one norm of x + c (a residual
        // stream whose biases are added where it is read). reads_: x, w, b, c.
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& n = nodes[i];
            if (n.kind != OpKind::LayerNorm || n.inputs.size() != 3) continue;
            const auto u = static_cast<size_t>(n.inputs[0].node);
            const Node& add = nodes[u];
            if (add.kind != OpKind::Add || readers[u] != 1 || fused_[u] != Fused::No || norm_bias_[u] >= 0) continue;
            const Dims& out = n.outputs[0].shape;
            for (size_t k = 0; k < 2; ++k) {
                const Dims& cs = graph_.type(add.inputs[1 - k]).shape;
                if (graph_.type(add.inputs[k]).shape != out || cs.size() != 1 || cs[0] != out.back()) continue;
                fused_[u] = Fused::Skip;
                norm_shift_[i] = 1;
                reads_[i] = {add.inputs[k], n.inputs[1], n.inputs[2], add.inputs[1 - k]};
                reads_[u].clear();
                break;
            }
        }
        // Add(a, MatMul(x, w)) with an f16 or quantized weight past the GEMV and the matmul read only here: one GEMM
        // adding into the output (beta 1, or a quantized kernel's adding epilogue), which the plan puts in a's memory
        // when nothing reads a afterwards: a residual stream's update without the add's three passes over [T, width].
        // reads_: a, x, w.
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& n = nodes[i];
            if (n.kind != OpKind::Add || fused_[i] != Fused::No || norm_bias_[i] >= 0 || moe_[i] >= 0) continue;
            const Dims& out = n.outputs[0].shape;
            for (size_t k = 0; k < 2; ++k) {
                const auto mm = static_cast<size_t>(n.inputs[1 - k].node);
                const Node& m = nodes[mm];
                if (m.kind != OpKind::MatMul || readers[mm] != 1 || fused_[mm] != Fused::No) continue;
                const DType wt = dt(m.inputs[1]);
                if ((wt != DType::F16 && !device_quantized(wt)) || graph_.type(n.inputs[k]).shape != out) continue;
                const Dims& x = graph_.type(m.inputs[0]).shape;
                if (std::any_of(x.begin(), x.end(), [](int64_t v) { return v == kT || v == kL; }) ||
                    numel(x) / x.back() <= sycl_be::kGemvMaxRows)
                    continue;
                fused_[mm] = Fused::Skip;
                mm_add_[i] = static_cast<int32_t>(mm);
                reads_[i] = {n.inputs[k], m.inputs[0], m.inputs[1]};
                reads_[mm].clear();
                break;
            }
        }
        // Attention(q, Concat(k1, k2), Concat(v1, v2)) on the GEMM path (head_dim past the fused kernel's, more
        // queries than the per-row kernel takes): its GEMMs read the two parts in place, so the concat copies go (a
        // policy's action expert attends to the prefix's keys and its own, every flow step). reads_: q, k1, v1,
        // [bias], k2, v2.
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& n = nodes[i];
            if (n.kind != OpKind::Attention || fused_[i] != Fused::No) continue;
            const auto kc = static_cast<size_t>(n.inputs[1].node);
            const auto vc = static_cast<size_t>(n.inputs[2].node);
            const auto two_parts = [&](size_t c) {
                return nodes[c].kind == OpKind::Concat && nodes[c].inputs.size() == 2 && readers[c] == 1 &&
                       fused_[c] == Fused::No && std::get<graph::AxisAttrs>(nodes[c].attrs).axis == 0;
            };
            if (kc == vc || !two_parts(kc) || !two_parts(vc)) continue;
            const Dims& q = graph_.type(n.inputs[0]).shape;
            const int64_t first = graph_.type(nodes[kc].inputs[0]).shape[0];
            if (q.size() != 3 || q[0] == kT || first == kT || first != graph_.type(nodes[vc].inputs[0]).shape[0]) continue;
            sycl_be::AttentionShape sh;
            sh.tokens = q.size() == 4 ? q[0] * q[1] : q[0];
            sh.head_dim = q.back();
            if (sh.head_dim <= 128 || !sycl_be::attention_matrix_path(sh, attention_)) continue;
            fused_[kc] = Fused::Skip;
            fused_[vc] = Fused::Skip;
            reads_[kc].clear();
            reads_[vc].clear();
            reads_[i] = {n.inputs[0], nodes[kc].inputs[0], nodes[vc].inputs[0]};
            if (n.inputs.size() == 4) reads_[i].push_back(n.inputs[3]);
            attn_split_[i] = static_cast<int8_t>(reads_[i].size());
            reads_[i].push_back(nodes[kc].inputs[1]);
            reads_[i].push_back(nodes[vc].inputs[1]);
        }
        plan_dflash_selector(readers);
        plan_pair_dot(readers);
        plan_gather_dot(readers, weights);
        plan_mtp_prep(readers, weights);
        plan_adain(readers);
        plan_add_norm();
        plan_packed(readers);
        for (GdnPlan& g : gdns_) {  // a and b in a packed launch stay there (plan_gdn_core)
            const auto packed = [&](const Value& v) { return pk_of_[static_cast<size_t>(v.node)] >= 0; };
            if (g.ab_x.node >= 0 && (packed(g.a) || packed(g.b))) g.ab_x = Value{-1, 0};
        }
        plan_elementwise(readers);
        // MatMuls with quantized weights of one format that read the same x (an MLP's gate and up, attention's q, k
        // and v): at decode sizes the first runs them all in one GEMV launch, which fills the device where a small
        // one alone does not, and at a few rows in one quant_gemm launch (mm_parts_run), each output in its own
        // memory, live from there (build_plan). finish_mm_parts drops the weights the kernels cannot pair once they
        // are on the device.
        mm_parts_.assign(nodes.size(), {});
        mm_leader_.assign(nodes.size(), -1);
        std::map<std::pair<int32_t, int32_t>, size_t> filling;  // x -> the MatMul collecting its siblings
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& n = nodes[i];
            if (n.kind != OpKind::MatMul || fused_[i] != Fused::No || !device_quantized(dt(n.inputs[1])) ||
                nodes[static_cast<size_t>(n.inputs[1].node)].kind != OpKind::Weight)
                continue;
            const auto x = std::make_pair(n.inputs[0].node, n.inputs[0].index);
            const auto it = filling.find(x);
            if (it != filling.end() && dt(nodes[it->second].inputs[1]) == dt(n.inputs[1]) &&
                mm_parts_[it->second].size() < static_cast<size_t>(sycl_be::kQuantGemvParts)) {
                mm_parts_[it->second].push_back(static_cast<int32_t>(i));
                mm_leader_[i] = static_cast<int32_t>(it->second);
            } else {
                filling[x] = i;
                mm_parts_[i] = {static_cast<int32_t>(i)};
            }
        }
        for (auto& parts : mm_parts_) {
            if (parts.size() == 1) parts.clear();
        }
        for (size_t i = 0; i < nodes.size(); ++i) {  // a gated residual's down matmul leads its siblings' launch
            if (gated_down_[i] != 0 && mm_leader_[i] >= 0) gated_down_[static_cast<size_t>(mm_leader_[i])] = 1;
        }
        // and an f16 matmul of the same x of at most 16 outputs (the inject) joins that launch
        gated_dense_.assign(nodes.size(), -1);
        gated_lead_.assign(nodes.size(), -1);
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& m = nodes[i];
            if (m.kind != OpKind::MatMul || fused_[i] != Fused::No || mm_leader_[i] >= 0 || !mm_parts_[i].empty() ||
                graph_.node(m.inputs[1]).kind != OpKind::Weight || dt(m.inputs[1]) != DType::F16)
                continue;
            const Dims& ws = graph_.type(m.inputs[1]).shape;
            if (ws.size() != 2 || ws[0] > 16) continue;
            for (size_t d = 0; d < nodes.size(); ++d) {
                if (gated_down_[d] == 0 || mm_leader_[d] >= 0 || gated_dense_[d] >= 0 ||
                    nodes[d].inputs[0] != m.inputs[0])
                    continue;
                gated_dense_[d] = static_cast<int32_t>(i);
                gated_lead_[i] = static_cast<int32_t>(d);
                break;
            }
        }
        plan_half_normed(readers);
        plan_glu(readers);
    }

    // Mul(act(x @ Wg^T), x @ Wu^T) as act_mul_ runs it (SwiGLU, GeGLU, a sigmoid gate), Wg and Wu quantized weights of
    // one format and shape that these matmuls alone read, their outputs read by the Mul alone and nothing else in
    // their sibling launch (mm_parts_): where the step's rows take a GLU launch (glu_run) the later of the two matmuls
    // (x is live there) writes act(gate) * up into the Mul's memory, live from there (build_plan), and the other and
    // the Mul do not launch; at other steps the matmuls and act_mul run as before. The graph keeps both matmuls, so
    // convert and GPTQ's taps see them.
    void plan_glu(const std::vector<int>& readers) {
        const auto& nodes = graph_.nodes();
        glu_lead_.assign(nodes.size(), -1);
        glu_of_.assign(nodes.size(), -1);
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (act_mul_[i] < 0 || geglu_[i] != 0 || reads_[i].size() != 2) continue;
            const auto gm = static_cast<size_t>(reads_[i][0].node);
            const auto um = static_cast<size_t>(reads_[i][1].node);
            const Node& g = nodes[gm];
            const Node& u = nodes[um];
            if (gm == um || reads_[i][0].index != 0 || reads_[i][1].index != 0 || g.kind != OpKind::MatMul ||
                u.kind != OpKind::MatMul || fused_[gm] != Fused::No || fused_[um] != Fused::No || readers[gm] != 1 ||
                readers[um] != 1 || g.inputs[0] != u.inputs[0] || mm_add_[i] >= 0 || gated_down_[gm] != 0 ||
                gated_down_[um] != 0)
                continue;
            const auto wg = static_cast<size_t>(g.inputs[1].node);
            const auto wu = static_cast<size_t>(u.inputs[1].node);
            if (nodes[wg].kind != OpKind::Weight || nodes[wu].kind != OpKind::Weight ||
                !device_quantized(dt(g.inputs[1])) || dt(g.inputs[1]) != dt(u.inputs[1]) ||
                graph_.type(g.inputs[1]).shape != graph_.type(u.inputs[1]).shape)
                continue;
            const size_t first = std::min(gm, um);  // their sibling launch: these two and nothing else
            const size_t leader = mm_leader_[first] >= 0 ? static_cast<size_t>(mm_leader_[first]) : first;
            const std::vector<int32_t>& sib = mm_parts_[leader];
            const auto has = [&](size_t m) {
                return std::find(sib.begin(), sib.end(), static_cast<int32_t>(m)) != sib.end();
            };
            if (!sib.empty() && (sib.size() != 2 || !has(gm) || !has(um))) continue;
            glu_lead_[i] = static_cast<int32_t>(std::max(gm, um));
            glu_of_[gm] = static_cast<int32_t>(i);
            glu_of_[um] = static_cast<int32_t>(i);
        }
    }

    // How a GLU's Mul (plan_glu) runs this step: its launch, or (None) the matmuls and act_mul.
    sycl_be::GluPath glu_run(size_t mul, const Plan& p) const {
        if (glu_lead_.empty() || glu_lead_[mul] < 0) return sycl_be::GluPath::None;
        const Node& g = graph_.nodes()[static_cast<size_t>(reads_[mul][0].node)];
        const Node& u = graph_.nodes()[static_cast<size_t>(reads_[mul][1].node)];
        const Dims& x = p.shapes[static_cast<size_t>(g.inputs[0].node)][static_cast<size_t>(g.inputs[0].index)];
        const Dims& ws = graph_.type(g.inputs[1]).shape;
        const int64_t m = numel(x) / ws[1];
        const sycl_be::QuantWeight& wg = leaf_quant_[static_cast<size_t>(g.inputs[1].node)];
        const sycl_be::QuantWeight& wu = leaf_quant_[static_cast<size_t>(u.inputs[1].node)];
        const auto act = static_cast<sycl_be::UnaryOp>(act_mul_[mul]);
        const sycl_be::GluPath path = sycl_be::glu_path(m, wg, wu, act, ws[0], ws[1], quant_);
        // the GEMV's GLU reads x and writes the product in f32
        if (path == sycl_be::GluPath::Vector &&
            (dt(g.inputs[0]) != DType::F32 || dt(Value{static_cast<int32_t>(mul), 0}) != DType::F32))
            return sycl_be::GluPath::None;
        return path;
    }

    // The GLU's launch (plan_glu), at its lead matmul.
    void run_glu(size_t mul, const Plan& p) {
        const Node& g = graph_.nodes()[static_cast<size_t>(reads_[mul][0].node)];
        const Node& u = graph_.nodes()[static_cast<size_t>(reads_[mul][1].node)];
        const Dims& x = p.shapes[static_cast<size_t>(g.inputs[0].node)][static_cast<size_t>(g.inputs[0].index)];
        const Dims& ws = graph_.type(g.inputs[1]).shape;
        const int64_t n = ws[0];
        const int64_t k = ws[1];
        const int64_t m = numel(x) / k;
        const sycl_be::QuantWeight& wg = leaf_quant_[static_cast<size_t>(g.inputs[1].node)];
        const sycl_be::QuantWeight& wu = leaf_quant_[static_cast<size_t>(u.inputs[1].node)];
        const auto act = static_cast<sycl_be::UnaryOp>(act_mul_[mul]);
        const Value out{static_cast<int32_t>(mul), 0};
        if (glu_run(mul, p) == sycl_be::GluPath::Vector) {
            const auto* xp = reinterpret_cast<const float*>(ptr(p, g.inputs[0]));
            if (reinterpret_cast<uintptr_t>(xp) % 16 != 0) {  // the GEMV loads x in float4s
                auto* aligned = static_cast<float*>(get(static_cast<size_t>(m * k) * sizeof(float)));
                q_.memcpy(aligned, xp, static_cast<size_t>(m * k) * sizeof(float));
                xp = aligned;
            }
            sycl_be::gemv_quant_glu(q_, xp, wg, wu, act, reinterpret_cast<float*>(ptr(p, out)), m, n, k);
            return;
        }
        void* scratch = get(sycl_be::gemv_quant_xmx_scratch(wg, 2, m, k));
        const auto run = [&](const auto* xp) {
            if (dt(out) == DType::F16) {
                sycl_be::gemv_quant_xmx_glu(q_, xp, wg, wu, act, reinterpret_cast<half*>(ptr(p, out)), m, n, k,
                                            quant_.xmx(), scratch);
            } else {
                sycl_be::gemv_quant_xmx_glu(q_, xp, wg, wu, act, reinterpret_cast<float*>(ptr(p, out)), m, n, k,
                                            quant_.xmx(), scratch);
            }
        };
        if (dt(g.inputs[0]) == DType::F16) {
            run(reinterpret_cast<const half*>(ptr(p, g.inputs[0])));
        } else {
            run(reinterpret_cast<const float*>(ptr(p, g.inputs[0])));
        }
    }

    // A gated residual's normed streams that only its fused kernels read (the down launch through their flat view,
    // gated_down_, and the read, up_mix_) and that a norm writes: past the GEMV's rows they are written and read in
    // f16 (build_plan's Plan::half_normed), the GEMMs' x rounded there as they would round it, half the bytes of
    // three passes over [T, S * hidden]. A run of at most the GEMV's rows keeps them f32: the GEMVs read f32.
    void plan_half_normed(const std::vector<int>& readers) {
        const auto& nodes = graph_.nodes();
        for (size_t x = 0; x < nodes.size(); ++x) {
            if (up_mix_[x] < 0) continue;
            const Value normed = nodes[x].inputs[1];
            const auto n = static_cast<size_t>(normed.node);
            const auto d = static_cast<size_t>(gated_reads_[static_cast<size_t>(up_mix_[x])].down.node);
            if (normed.index != 0 || nodes[n].kind != OpKind::RmsNorm || readers[n] != 2 ||
                dtype_[n][0] != DType::F32 || gated_down_[d] == 0 || mm_leader_[d] >= 0 ||
                nodes[d].inputs[0].index != 0)
                continue;
            const auto flat = static_cast<size_t>(nodes[d].inputs[0].node);  // the down's x: Reshape(normed)
            if (nodes[flat].kind != OpKind::Reshape || nodes[flat].inputs[0] != normed) continue;
            std::vector<int32_t> members = mm_parts_[d].empty() ? std::vector<int32_t>{static_cast<int32_t>(d)}
                                                                : mm_parts_[d];
            if (gated_dense_[d] >= 0) members.push_back(gated_dense_[d]);
            const bool all = static_cast<size_t>(readers[flat]) == members.size() &&
                             std::all_of(members.begin(), members.end(), [&](int32_t m) {
                                 return nodes[static_cast<size_t>(m)].inputs[0] == Value{static_cast<int32_t>(flat), 0};
                             });
            if (!all) continue;
            half_normed_.push_back(
                HalfNormed{static_cast<int32_t>(n), static_cast<int32_t>(flat), static_cast<int32_t>(d)});
        }
    }

    // Qwen4's gated residual (models/qwen3_5/qwen4_layers.cpp; residual/sycl_gated_residual.cpp):
    //   - RmsNorm(GatedStreamWrite(r, v, y), w) with w a constant row per stream or one row: one kernel at the write
    //     writes the streams and the norm (gated_write_norm); the norm's memory is live from the write (norm_at_);
    //   - GatedStreamRead(Reshape(MatMul(Silu(Scale(d)), up)), normed) at f16 on the matrix engines, `up` a pack's q4 /
    //     q8 weight (or a GGUF format read as one) gated_up_mix takes: one kernel at the read from d, so silu's output
    //     and the gates [T, S * hidden] are never in memory (up_mix_; reads_: d, up, normed);
    //   - d's matmul and its siblings (the inject matmul) past the GEMV's rows: one split-K launch over x in f32
    //     (gated_down_, settled per run: mm_parts_run).
    // The graph's ops stay as they are for cpu-ref and every other backend, and these patterns are Qwen4's alone.
    void plan_gated_residual(const std::vector<int>& readers, const WeightStore& weights) {
        const auto& nodes = graph_.nodes();
        write_norm_.assign(nodes.size(), -1);
        norm_at_.assign(nodes.size(), -1);
        up_mix_.assign(nodes.size(), -1);
        gated_down_.assign(nodes.size(), 0);
        const auto sole = [&](size_t n) { return readers[n] == 1 && fused_[n] == Fused::No; };
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& n = nodes[i];
            if (n.kind != OpKind::RmsNorm || fused_[i] != Fused::No || n.inputs.size() != 2 || n.inputs[0].index != 0 ||
                std::get<graph::NormAttrs>(n.attrs).axis >= 0)
                continue;
            const auto wr = static_cast<size_t>(n.inputs[0].node);
            if (nodes[wr].kind != OpKind::GatedStreamWrite || fused_[wr] != Fused::No || write_norm_[wr] >= 0) continue;
            const Dims& out = nodes[wr].outputs[0].shape;
            const Dims& ws = graph_.type(n.inputs[1]).shape;
            const int64_t d = out.back(), s = out[out.size() - 2];
            const int64_t w_rows = numel(ws) / d;
            const OpKind wk = graph_.node(n.inputs[1]).kind;  // a leaf: there when the write runs, wherever it sits
            if (d % 8 != 0 || d > 8192 || dt(n.inputs[1]) != DType::F32 || ws.back() != d ||
                (w_rows != 1 && w_rows != s) || (wk != OpKind::Constant && wk != OpKind::Weight))
                continue;
            write_norm_[wr] = static_cast<int32_t>(i);
            norm_at_[i] = static_cast<int32_t>(wr);
            reads_[i].clear();
        }
        if (precision_ != DType::F16 || !attention_.xmx) return;
        // the group of a weight gated_up_mix reads, or 0: a pack's q4 / q8 without AWQ input scales, or a GGUF format
        // the session holds as one (sycl_be::block_as_pack: a group of 32)
        const auto pack_group = [&](const Value& w) -> int64_t {
            const Node& wn = graph_.node(w);
            if (wn.kind != OpKind::Weight) return 0;
            const TensorView& v = weights.get(std::get<graph::WeightAttrs>(wn.attrs).name);
            if (is_quantized(v.dtype)) return v.quant.input_scales == nullptr ? v.quant.group : 0;
            return v.dtype == DType::Block && !quant_.block_float && sycl_be::block_as_pack(v.block) ? 32 : 0;
        };
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& x = nodes[i];
            if (x.kind != OpKind::GatedStreamRead || fused_[i] != Fused::No) continue;
            const Value normed = x.inputs[1];
            const auto r3 = static_cast<size_t>(x.inputs[0].node);
            if (x.inputs[0].index != 0 || nodes[r3].kind != OpKind::Reshape || !sole(r3)) continue;
            const auto um = static_cast<size_t>(nodes[r3].inputs[0].node);
            if (nodes[r3].inputs[0].index != 0 || nodes[um].kind != OpKind::MatMul || !sole(um)) continue;
            const auto sl = static_cast<size_t>(nodes[um].inputs[0].node);
            if (nodes[um].inputs[0].index != 0 || nodes[sl].kind != OpKind::Silu || !sole(sl)) continue;
            Value down = nodes[sl].inputs[0];
            float a = 1.0f;
            int64_t scale_node = -1;
            if (const auto c = static_cast<size_t>(down.node);
                down.index == 0 && nodes[c].kind == OpKind::Scale && sole(c)) {
                a = std::get<graph::ScaleAttrs>(nodes[c].attrs).factor;
                down = nodes[c].inputs[0];
                scale_node = static_cast<int64_t>(c);
            }
            const Value up = nodes[um].inputs[1];
            const Dims& ns = graph_.type(normed).shape;
            const Dims& ds = graph_.type(down).shape;
            const Dims& ws = graph_.type(up).shape;
            if (ns.size() < 2 || ds.empty() || ws.size() != 2) continue;
            const int64_t d = ns.back(), streams = ns[ns.size() - 2];
            const bool rows = Dims(ns.begin(), ns.end() - 2) == Dims(ds.begin(), ds.end() - 1);
            if (!rows || ws[0] != streams * d || ds.back() != ws[1] || dt(down) != DType::F32 ||
                dt(normed) != DType::F32 || !sycl_be::gated_up_mix_fits(pack_group(up), streams, d, ws[1]))
                continue;
            for (const int64_t f : {static_cast<int64_t>(r3), static_cast<int64_t>(um), static_cast<int64_t>(sl),
                                    scale_node}) {
                if (f < 0) continue;
                fused_[static_cast<size_t>(f)] = Fused::Skip;
                reads_[static_cast<size_t>(f)].clear();
            }
            up_mix_[i] = static_cast<int32_t>(gated_reads_.size());
            gated_reads_.push_back(GatedRead{down, a, up});
            reads_[i] = {down, up, normed};
            const auto dm = static_cast<size_t>(down.node);
            if (down.index == 0 && nodes[dm].kind == OpKind::MatMul && device_quantized(dt(nodes[dm].inputs[1]))) {
                gated_down_[dm] = 1;
            }
        }
    }

    struct GdnPlan {  // a Gated DeltaNet layer's conv and recurrence on the fused path (plan_gdn)
        sycl_be::GdnShape shape;
        int32_t conv = -1;  // the CausalConv node: gdn_conv_prep writes its rows into that node's memory
        Value a, b, dt_bias, neg_a;  // the raw gates the recurrence forms decay and beta from
        float eps = 0.0f;
        int32_t delta = -1;  // the GatedDelta node
        // The gated norm's Mul (plan_norm_gate) where a short step runs the layer in one launch (plan_gdn_core), or -1;
        // its z, norm weight, eps and act
        int32_t mul = -1;
        Value z, norm_w;
        float norm_eps = 0.0f;
        sycl_be::UnaryOp act = sycl_be::UnaryOp::Silu;
        // a and b's MatMuls over f16 weights, which the core then makes itself (their launches skipped): x, the two
        // nodes and weights, or ab_x invalid
        Value ab_x{-1, 0}, wa, wb;
    };
    // Reshape(Transpose(Reshape(x, [T, r, hk(, d)]), [0, 2, 1(, 3)]), [T, r hk(, d)]), the decoder's swap_head_order
    // of x from a tiled checkpoint's head order into the recurrence's, each node read by the next alone (`rows`: x has
    // a trailing dim d): x and the three nodes, or x invalid (head_swap_any: any a, b; head_swap: a = r, b = hk).
    struct HeadSwap {
        Value x{-1, 0};
        std::array<int64_t, 3> nodes{};
        int64_t a = 0, b = 0;  // x read as [T, a, b (, d)]
    };
    std::pair<Value, std::array<int64_t, 3>> head_swap(const Value& v, int64_t r, int64_t hk, bool rows,
                                                      const std::vector<int>& readers) const {
        const HeadSwap h = head_swap_any(v, rows, readers);
        if (h.x.node < 0 || h.a != r || h.b != hk) return {Value{-1, 0}, {}};
        return {h.x, h.nodes};
    }
    HeadSwap head_swap_any(const Value& v, bool rows, const std::vector<int>& readers) const {
        const auto& nodes = graph_.nodes();
        const auto sole = [&](size_t n) { return readers[n] == 1 && fused_[n] == Fused::No; };
        const HeadSwap none;
        const auto outer = static_cast<size_t>(v.node);
        if (v.index != 0 || nodes[outer].kind != OpKind::Reshape || !sole(outer)) return none;
        const auto tr = static_cast<size_t>(nodes[outer].inputs[0].node);
        if (nodes[outer].inputs[0].index != 0 || nodes[tr].kind != OpKind::Transpose || !sole(tr)) return none;
        const std::vector<int> perm = rows ? std::vector<int>{0, 2, 1, 3} : std::vector<int>{0, 2, 1};
        if (std::get<graph::TransposeAttrs>(nodes[tr].attrs).perm != perm) return none;
        const auto inner = static_cast<size_t>(nodes[tr].inputs[0].node);
        if (nodes[tr].inputs[0].index != 0 || nodes[inner].kind != OpKind::Reshape || !sole(inner)) return none;
        const Dims& split = nodes[inner].outputs[0].shape;
        if (split.size() != perm.size() || split[0] != kT || split[1] <= 0 || split[2] <= 0) return none;
        const Dims& x = graph_.type(nodes[inner].inputs[0]).shape;
        if (x.size() != (rows ? 3U : 2U) || x[0] != kT || x[1] != split[1] * split[2] ||
            (rows && x[2] != split[3]) || nodes[outer].outputs[0].shape != x)
            return none;
        return {nodes[inner].inputs[0],
                {static_cast<int64_t>(outer), static_cast<int64_t>(tr), static_cast<int64_t>(inner)}, split[1],
                split[2]};
    }

    // A Gated DeltaNet layer as qwen3_5_decoder.cpp builds it (Qwen3.5, Qwen3.6, Qwen3.8, Qwen4, SenseNova Loop and the
    // decision models on that decoder):
    //   qkv = Silu(CausalConv(x, w)); q, k, v = Reshape(Slice(qkv, 1, ...)) at 0, Hk Dk and 2 Hk Dk;
    //   beta = Sigmoid(b); decay = Mul(Softplus(Add(a, dt_bias)), neg_a), dt_bias and neg_a rows of Hv leaves;
    //   GatedDelta(q, k, v, decay, beta)
    // with each intermediate read by the next alone. The conv node runs gdn_conv_prep (the conv, its SiLU, q's and k's
    // l2 norms and q's scale) into its own memory, the slices, Sigmoid and the decay's ops are skipped, and the
    // GatedDelta runs gated_delta_rows over the conv's rows with the gates formed in place from a and b, a long step's
    // whole chunks on the chunked scan (gdn_scan_runs) (reads_: the conv, a, b, dt_bias, neg_a). A short step's rows
    // wait in the slots' logs for the next step (SharedFixed::logs). The graph stays as the model builds it (cpu-ref,
    // convert's formats, GPTQ's taps).
    // Shapes gdn_fused_fits takes; any other keeps the graph's ops. A GGUF checkpoint's tiled value heads (v, decay and
    // beta each swapped into the recurrence's order: head_swap) are read in place by their source heads
    // (GdnShape::tiled), the swaps skipped; the output's swap back is read through by the gated norm (plan_norm_gate).
    void plan_gdn(const std::vector<int>& readers) {
        const auto& nodes = graph_.nodes();
        gdn_conv_.assign(nodes.size(), -1);
        gdn_.assign(nodes.size(), -1);
        const auto sole = [&](size_t n) { return readers[n] == 1 && fused_[n] == Fused::No; };
        const auto leaf_row = [&](const Value& v, int64_t width) {
            const OpKind k = graph_.node(v).kind;
            return (k == OpKind::Constant || k == OpKind::Weight) && dt(v) == DType::F32 &&
                   graph_.type(v).shape == Dims{width};
        };
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& gd = nodes[i];
            if (gd.kind != OpKind::GatedDelta || fused_[i] != Fused::No) continue;
            const Dims& qs = graph_.type(gd.inputs[0]).shape;
            const Dims& vs = graph_.type(gd.inputs[2]).shape;
            sycl_be::GdnShape sh{qs[1], vs[1], qs[2], vs[2], 0};
            if (sh.k_heads <= 0 || sh.v_heads % sh.k_heads != 0) continue;
            // a GGUF checkpoint's tiled value heads: v, decay and beta each through the decoder's swap into the
            // recurrence's order (its output swapped back stays a graph op)
            std::vector<int64_t> swaps;
            Value inputs[5] = {gd.inputs[0], gd.inputs[1], gd.inputs[2], gd.inputs[3], gd.inputs[4]};
            {
                const int64_t r = sh.v_heads / sh.k_heads;
                const auto unswap = [&](Value& v, bool rows) {
                    const auto [inner, nodes3] = head_swap(v, r, sh.k_heads, rows, readers);
                    if (inner.node < 0) return false;
                    v = inner;
                    swaps.insert(swaps.end(), nodes3.begin(), nodes3.end());
                    return true;
                };
                const bool v_swapped = unswap(inputs[2], true);
                const bool g_swapped = unswap(inputs[3], false);
                const bool b_swapped = unswap(inputs[4], false);
                if (v_swapped != g_swapped || v_swapped != b_swapped) continue;
                sh.tiled = v_swapped && sh.k_heads > 1 && r > 1;
                if (v_swapped && !sh.tiled) continue;
            }
            // q, k and v: a Reshape of a Slice of the conv's SiLU each, in order
            int64_t reshape[3], slice[3];
            int64_t silu = -1;
            bool ok = true;
            for (size_t j = 0; j < 3 && ok; ++j) {
                const Value in = inputs[j];
                const auto r = static_cast<size_t>(in.node);
                ok = in.index == 0 && nodes[r].kind == OpKind::Reshape && sole(r) && nodes[r].inputs[0].index == 0;
                if (!ok) break;
                const auto sl = static_cast<size_t>(nodes[r].inputs[0].node);
                ok = nodes[sl].kind == OpKind::Slice && sole(sl) && nodes[sl].inputs[0].index == 0 &&
                     (silu < 0 || nodes[sl].inputs[0].node == silu);
                if (!ok) break;
                reshape[j] = static_cast<int64_t>(r);
                slice[j] = static_cast<int64_t>(sl);
                silu = nodes[sl].inputs[0].node;
            }
            if (!ok) continue;
            const auto su = static_cast<size_t>(silu);
            const auto c = static_cast<size_t>(nodes[su].inputs[0].node);
            if (nodes[su].kind != OpKind::Silu || fused_[su] != Fused::Alias || readers[su] != 3 ||
                nodes[c].kind != OpKind::CausalConv || conv_silu_[c] == 0 || dt(Value{static_cast<int32_t>(c), 0}) !=
                DType::F32)
                continue;
            sh.kernel = graph_.type(nodes[c].inputs[1]).shape[1];
            const int64_t kw = sh.k_heads * sh.dk, channels = graph_.type(Value{static_cast<int32_t>(c), 0}).shape[1];
            if (!sycl_be::gdn_fused_fits(sh) || channels != sh.channels() || dt(nodes[c].inputs[0]) != DType::F32 ||
                dt(nodes[c].inputs[1]) != DType::F32)
                continue;
            const int64_t begins[3] = {0, kw, 2 * kw};
            for (size_t j = 0; j < 3 && ok; ++j) {
                const auto& a = std::get<graph::SliceAttrs>(nodes[static_cast<size_t>(slice[j])].attrs);
                const int64_t width = j < 2 ? kw : sh.v_heads * sh.dv;
                ok = (a.axis == 1 || a.axis == -1) && a.begin == begins[j] && a.end == begins[j] + width;
            }
            if (!ok) continue;
            // beta = Sigmoid(b)
            const auto sg = static_cast<size_t>(inputs[4].node);
            if (inputs[4].index != 0 || nodes[sg].kind != OpKind::Sigmoid || !sole(sg) ||
                dt(nodes[sg].inputs[0]) != DType::F32)
                continue;
            // decay = Mul(Softplus(Add(a, dt_bias)), neg_a)
            const auto mu = static_cast<size_t>(inputs[3].node);
            if (inputs[3].index != 0 || nodes[mu].kind != OpKind::Mul || !sole(mu)) continue;
            int64_t sp = -1;
            Value neg_a;
            for (size_t k = 0; k < 2; ++k) {
                const Value o = nodes[mu].inputs[k];
                if (o.index == 0 && nodes[static_cast<size_t>(o.node)].kind == OpKind::Softplus &&
                    leaf_row(nodes[mu].inputs[1 - k], sh.v_heads)) {
                    sp = o.node;
                    neg_a = nodes[mu].inputs[1 - k];
                }
            }
            if (sp < 0 || !sole(static_cast<size_t>(sp))) continue;
            const auto ad = static_cast<size_t>(nodes[static_cast<size_t>(sp)].inputs[0].node);
            if (nodes[static_cast<size_t>(sp)].inputs[0].index != 0 || nodes[ad].kind != OpKind::Add || !sole(ad))
                continue;
            Value a, dt_bias;
            for (size_t k = 0; k < 2; ++k) {
                if (leaf_row(nodes[ad].inputs[1 - k], sh.v_heads) && graph_.type(nodes[ad].inputs[k]).shape ==
                    Dims{kT, sh.v_heads} && dt(nodes[ad].inputs[k]) == DType::F32) {
                    a = nodes[ad].inputs[k];
                    dt_bias = nodes[ad].inputs[1 - k];
                }
            }
            const Value b = nodes[sg].inputs[0];
            if (a.node < 0 || graph_.type(b).shape != (Dims{kT, sh.v_heads})) continue;
            swaps.insert(swaps.end(), {reshape[0], reshape[1], reshape[2], slice[0], slice[1], slice[2]});
            swaps.insert(swaps.end(), {static_cast<int64_t>(sg), static_cast<int64_t>(mu), sp});
            swaps.push_back(static_cast<int64_t>(ad));
            for (const int64_t f : swaps) {
                fused_[static_cast<size_t>(f)] = Fused::Skip;
                reads_[static_cast<size_t>(f)].clear();
            }
            const auto idx = static_cast<int32_t>(gdns_.size());
            gdns_.push_back(GdnPlan{sh, static_cast<int32_t>(c), a, b, dt_bias, neg_a,
                                    std::get<graph::StateAttrs>(gd.attrs).qk_l2norm_eps, static_cast<int32_t>(i)});
            gdn_conv_[c] = idx;
            gdn_[i] = idx;
            reads_[i] = {Value{static_cast<int32_t>(c), 0}, a, b, dt_bias, neg_a};
        }
        fixed_fused_.assign(fixed_slot_.size(), 0);  // the slots those launches carry (commit)
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (gdn_conv_[i] < 0 && gdn_[i] < 0) continue;
            const auto slot = static_cast<size_t>(std::get<graph::StateAttrs>(nodes[i].attrs).slot);
            fixed_fused_[gdn_[i] >= 0 ? conv_states_ + slot : slot] = 1;
        }
        if (!gdns_.empty()) log::debug("sycl: ", gdns_.size(), " Gated DeltaNet layers run on the fused path");
    }

    // Mul(RmsNorm(x, w), act(z)) as act_mul_ runs it (act Sigmoid or Silu), the norm over the last axis with one row of
    // weights and read by the Mul alone, every shape equal: one rms_norm_gated pass at the Mul, the norm skipped
    // (norm_gate_; reads_: x, w, z). Qwen3.5's and Qwen4's linear attention output; x read through a head swap where it
    // is one (a GGUF checkpoint's recurrence output swapped back to its tiled order: norm_swap_), the swap skipped.
    void plan_norm_gate(const std::vector<int>& readers) {
        const auto& nodes = graph_.nodes();
        norm_gate_.assign(nodes.size(), -1);
        norm_swap_.assign(nodes.size(), {0, 0});
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (act_mul_[i] != static_cast<int8_t>(sycl_be::UnaryOp::Sigmoid) &&
                act_mul_[i] != static_cast<int8_t>(sycl_be::UnaryOp::Silu))
                continue;
            if (reads_[i].size() != 2 || reads_[i][1].index != 0) continue;
            const auto nm = static_cast<size_t>(reads_[i][1].node);
            const Node& n = nodes[nm];
            const Dims& out = nodes[i].outputs[0].shape;
            if (n.kind != OpKind::RmsNorm || readers[nm] != 1 || fused_[nm] != Fused::No || n.inputs.size() != 2 ||
                out.empty() || graph_.type(n.inputs[0]).shape != out || graph_.type(reads_[i][0]).shape != out ||
                graph_.type(n.inputs[1]).shape != Dims{out.back()} || dt(n.inputs[0]) != DType::F32 ||
                dt(n.inputs[1]) != DType::F32 || dt(reads_[i][0]) != DType::F32)
                continue;
            const int axis = std::get<graph::NormAttrs>(n.attrs).axis;
            if (axis >= 0 && static_cast<size_t>(axis) + 1 != out.size()) continue;
            Value x = n.inputs[0];
            // x a head swap's output (a tiled checkpoint's recurrence output swapped back): read through it
            const HeadSwap swap = out.size() == 3 ? head_swap_any(x, true, readers) : HeadSwap{};
            if (swap.x.node >= 0 && dt(swap.x) == DType::F32) {
                for (const int64_t f : swap.nodes) {
                    fused_[static_cast<size_t>(f)] = Fused::Skip;
                    reads_[static_cast<size_t>(f)].clear();
                }
                x = swap.x;
                norm_swap_[i] = {swap.a, swap.b};
            }
            fused_[nm] = Fused::Skip;
            norm_gate_[i] = static_cast<int32_t>(nm);
            reads_[i] = {x, n.inputs[1], reads_[i][0]};
            reads_[nm].clear();
        }
    }

    // A Gated DeltaNet layer on the fused path whose output only its gated norm reads (plan_gdn, plan_norm_gate;
    // through the swap back of a tiled checkpoint's heads): a short step of one sequence runs the layer in one launch
    // at the norm's Mul (sycl_gdn_core.cpp; core_runs): the conv and the recurrence do not launch (Plan::skip) and the
    // conv's input rows and the raw gates live until the Mul. Other steps keep the three launches. Backend option
    // gdn_core: off, or the most rows.
    void plan_gdn_core(const std::vector<int>& readers) {
        const auto& nodes = graph_.nodes();
        if (gdn_core_rows_ == 0) return;
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (norm_gate_[i] < 0) continue;
            const Value x = reads_[i][0];
            if (x.index != 0 || gdn_[static_cast<size_t>(x.node)] < 0) continue;
            GdnPlan& g = gdns_[static_cast<size_t>(gdn_[static_cast<size_t>(x.node)])];
            if (readers[static_cast<size_t>(g.delta)] != 1) continue;  // the recurrence's output: the norm's alone
            const auto [swap_a, swap_b] = norm_swap_[i];
            const int64_t r = g.shape.v_heads / g.shape.k_heads;
            const bool swapped = swap_a != 0;
            if (swapped != g.shape.tiled || (swapped && (swap_a != g.shape.k_heads || swap_b != r))) continue;
            const Dims& out = nodes[i].outputs[0].shape;
            if (out != Dims{kT, g.shape.v_heads, g.shape.dv} || dtype_[i][0] == DType::BF16) continue;
            const Node& norm = nodes[static_cast<size_t>(norm_gate_[i])];
            g.mul = static_cast<int32_t>(i);
            g.norm_w = reads_[i][1];
            g.z = reads_[i][2];
            g.norm_eps = std::get<graph::NormAttrs>(norm.attrs).eps;
            g.act = static_cast<sycl_be::UnaryOp>(act_mul_[i]);
            core_[i] = gdn_[static_cast<size_t>(x.node)];
            // a = x @ wa^T and b = x @ wb^T over one x, f16 weights [Hv, hidden], read by the gates alone: in the core
            const auto projection = [&](const Value& v) -> const Node* {
                const auto mm = static_cast<size_t>(v.node);
                const Node& n = nodes[mm];
                if (v.index != 0 || n.kind != OpKind::MatMul || readers[mm] != 1 || fused_[mm] != Fused::No ||
                    graph_.node(n.inputs[1]).kind != OpKind::Weight ||
                    dt(n.inputs[1]) != DType::F16 || dt(n.inputs[0]) != DType::F32 ||
                    graph_.type(n.inputs[1]).shape.size() != 2 ||
                    graph_.type(n.inputs[1]).shape[0] != g.shape.v_heads ||
                    graph_.type(n.inputs[0]).shape != (Dims{kT, graph_.type(n.inputs[1]).shape[1]}))
                    return nullptr;
                return &n;
            };
            const Node* pa = projection(g.a);
            const Node* pb = projection(g.b);
            if (pa != nullptr && pb != nullptr && pa->inputs[0] == pb->inputs[0]) {
                g.ab_x = pa->inputs[0];
                g.wa = pa->inputs[1];
                g.wb = pb->inputs[1];
            }
        }
    }
    // Whether a step runs GDN layer g in one launch (plan_gdn_core): one sequence's step of up to kGdnCoreRows rows,
    // in a session whose logs hold at most kGdnCorePending rows.
    bool core_runs(const GdnPlan& g, const Step& step) const {
        const int64_t rows = gdn_core_rows_ >= 0 ? gdn_core_rows_ : sycl_be::gdn_core_rows(g.shape, core_threads());
        return g.mul >= 0 && !step.segmented && step.tokens >= 1 &&
               step.tokens <= std::min(rows, sycl_be::kGdnCoreRows) &&
               shared_.rewind_tokens <= sycl_be::kGdnCorePending;
    }
    // The threads the device runs at once at 128 registers: 8 an XVE (a compute unit).
    int64_t core_threads() const { return attention_.compute_units * 8; }

    // DFlash 2's candidate selector (Drafter::selector_outputs):
    //   scores = Add(ReduceSum(Mul(Reshape(Gather(pred_cb, senders), [n,k,1,r]),
    //                              Reshape(Mul(Gather(succ_cb, cand), Reshape(hidden, [n,1,r])), [n,1,k,r])), 3),
    //                Reshape(unary, [n,1,k]))
    // runs as one sycl_be::dflash_selector launch at the Add, skipping all internal ops and the [n, k, k, r] tensor.
    void plan_dflash_selector(const std::vector<int>& readers) {
        const auto& nodes = graph_.nodes();
        selector_of_.assign(nodes.size(), -1);
        const auto sole = [&](Value v) {
            const auto u = static_cast<size_t>(v.node);
            return v.index == 0 && readers[u] == 1 && fused_[u] == Fused::No;
        };
        const auto ok_cb = [&](Value v) {
            const auto u = static_cast<size_t>(v.node);
            const DType d = dt(v);
            return v.index == 0 && nodes[u].kind == OpKind::Weight &&
                   (d == DType::F32 || d == DType::F16 || is_quantized(d));
        };
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& add = nodes[i];
            if (add.kind != OpKind::Add || fused_[i] != Fused::No || mm_add_[i] >= 0 || norm_bias_[i] >= 0 ||
                moe_[i] >= 0) {
                continue;
            }
            const Dims& out = add.outputs[0].shape;
            if (out.size() != 3 || out[0] <= 0 || out[1] <= 0 || out[1] != out[2]) continue;
            const int64_t n = out[0], k = out[1];
            for (size_t side = 0; side < 2; ++side) {
                const Value pair_v = add.inputs[side];
                const Value unary_rv = add.inputs[1 - side];
                if (!sole(pair_v) || !sole(unary_rv)) continue;
                const Node& pair = nodes[static_cast<size_t>(pair_v.node)];
                const Node& unary_r = nodes[static_cast<size_t>(unary_rv.node)];
                if (pair.kind != OpKind::ReduceSum || std::get<graph::AxisAttrs>(pair.attrs).axis != 3 ||
                    unary_r.kind != OpKind::Reshape || graph_.type(unary_rv).shape != (Dims{n, 1, k})) {
                    continue;
                }
                const Value unary = unary_r.inputs[0];
                if (graph_.type(unary).shape != (Dims{n, k}) || dt(unary) != DType::F32) continue;
                const Value mul_pv = pair.inputs[0];
                if (!sole(mul_pv)) continue;
                const Node& mul_p = nodes[static_cast<size_t>(mul_pv.node)];
                if (mul_p.kind != OpKind::Mul || mul_p.outputs[0].shape.size() != 4) continue;
                const int64_t r = mul_p.outputs[0].shape[3];
                if (r <= 0 || mul_p.outputs[0].shape != (Dims{n, k, k, r}) ||
                    !sycl_be::dflash_selector_fits(k, r, attention_.local_bytes)) {
                    continue;
                }
                Value pred_rv, succ_rv;
                if (graph_.type(mul_p.inputs[0]).shape == (Dims{n, k, 1, r}) &&
                    graph_.type(mul_p.inputs[1]).shape == (Dims{n, 1, k, r})) {
                    pred_rv = mul_p.inputs[0];
                    succ_rv = mul_p.inputs[1];
                } else if (graph_.type(mul_p.inputs[1]).shape == (Dims{n, k, 1, r}) &&
                           graph_.type(mul_p.inputs[0]).shape == (Dims{n, 1, k, r})) {
                    pred_rv = mul_p.inputs[1];
                    succ_rv = mul_p.inputs[0];
                } else {
                    continue;
                }
                if (!sole(pred_rv) || !sole(succ_rv)) continue;
                const Node& pred_r = nodes[static_cast<size_t>(pred_rv.node)];
                const Node& succ_r = nodes[static_cast<size_t>(succ_rv.node)];
                if (pred_r.kind != OpKind::Reshape || succ_r.kind != OpKind::Reshape) continue;
                const Value pred_gv = pred_r.inputs[0];
                const Value succ_mv = succ_r.inputs[0];
                if (!sole(pred_gv) || !sole(succ_mv)) continue;
                const Node& pred_g = nodes[static_cast<size_t>(pred_gv.node)];
                const Node& succ_m = nodes[static_cast<size_t>(succ_mv.node)];
                if (pred_g.kind != OpKind::Gather || succ_m.kind != OpKind::Mul) continue;
                const Value pred_cb = pred_g.inputs[0];
                const Value senders_v = pred_g.inputs[1];
                if (!ok_cb(pred_cb) || graph_.type(pred_cb).shape.size() != 2 ||
                    graph_.type(pred_cb).shape[1] != r || dt(senders_v) != DType::I32) {
                    continue;
                }
                Value succ_gv, hid_rv;
                if (sole(succ_m.inputs[0]) &&
                    nodes[static_cast<size_t>(succ_m.inputs[0].node)].kind == OpKind::Gather &&
                    sole(succ_m.inputs[1]) &&
                    nodes[static_cast<size_t>(succ_m.inputs[1].node)].kind == OpKind::Reshape) {
                    succ_gv = succ_m.inputs[0];
                    hid_rv = succ_m.inputs[1];
                } else if (sole(succ_m.inputs[1]) &&
                           nodes[static_cast<size_t>(succ_m.inputs[1].node)].kind == OpKind::Gather &&
                           sole(succ_m.inputs[0]) &&
                           nodes[static_cast<size_t>(succ_m.inputs[0].node)].kind == OpKind::Reshape) {
                    succ_gv = succ_m.inputs[1];
                    hid_rv = succ_m.inputs[0];
                } else {
                    continue;
                }
                const Node& succ_g = nodes[static_cast<size_t>(succ_gv.node)];
                const Node& hid_r = nodes[static_cast<size_t>(hid_rv.node)];
                const Value succ_cb = succ_g.inputs[0];
                const Value cand = succ_g.inputs[1];
                const Value hidden = hid_r.inputs[0];
                if (!ok_cb(succ_cb) || graph_.type(succ_cb).shape.size() != 2 ||
                    graph_.type(succ_cb).shape[1] != r || dt(cand) != DType::I32 ||
                    graph_.type(cand).shape != (Dims{n, k}) || graph_.type(hid_rv).shape != (Dims{n, 1, r}) ||
                    graph_.type(hidden).shape != (Dims{n, r}) || dt(hidden) != DType::F32) {
                    continue;
                }
                Value anchor;
                int32_t senders_node = -1, slice_node = -1;
                if (n == 1) {
                    if (graph_.type(senders_v).shape != (Dims{1, k})) continue;
                    anchor = senders_v;
                } else {
                    if (!sole(senders_v)) continue;
                    const Node& cat = nodes[static_cast<size_t>(senders_v.node)];
                    if (cat.kind != OpKind::Concat || std::get<graph::AxisAttrs>(cat.attrs).axis != 0 ||
                        cat.inputs.size() != 2) {
                        continue;
                    }
                    anchor = cat.inputs[0];
                    const Value sl_v = cat.inputs[1];
                    if (dt(anchor) != DType::I32 || graph_.type(anchor).shape != (Dims{1, k}) || !sole(sl_v)) {
                        continue;
                    }
                    const Node& sl = nodes[static_cast<size_t>(sl_v.node)];
                    const auto& sa = std::get<graph::SliceAttrs>(sl.attrs);
                    if (sl.kind != OpKind::Slice || sl.inputs[0] != cand || sa.axis != 0 || sa.begin != 0 ||
                        sa.end != n - 1) {
                        continue;
                    }
                    senders_node = senders_v.node;
                    slice_node = sl_v.node;
                }
                const auto skip = [&](int32_t id) {
                    fused_[static_cast<size_t>(id)] = Fused::Skip;
                    reads_[static_cast<size_t>(id)].clear();
                };
                skip(pair_v.node);
                skip(unary_rv.node);
                skip(mul_pv.node);
                skip(pred_rv.node);
                skip(succ_rv.node);
                skip(pred_gv.node);
                skip(succ_mv.node);
                skip(succ_gv.node);
                skip(hid_rv.node);
                if (senders_node >= 0) skip(senders_node);
                if (slice_node >= 0) skip(slice_node);
                selector_of_[i] = static_cast<int32_t>(selectors_.size());
                selectors_.push_back({n, k, r});
                reads_[i] = {unary, cand, anchor, hidden, pred_cb, succ_cb};
                break;
            }
        }
    }

    // Pairwise dot product ReduceSum(Mul(Reshape(a, [n,k,1,r]), Reshape(b, [n,1,k,r])), 3) as one sycl_be::pair_dot
    // launch (DSpine's refinement tail, and any selector whose codebooks do not fuse).
    void plan_pair_dot(const std::vector<int>& readers) {
        const auto& nodes = graph_.nodes();
        pair_dot_.assign(nodes.size(), 0);
        const auto sole = [&](Value v) {
            const auto u = static_cast<size_t>(v.node);
            return v.index == 0 && readers[u] == 1 && fused_[u] == Fused::No;
        };
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& red = nodes[i];
            if (red.kind != OpKind::ReduceSum || fused_[i] != Fused::No ||
                std::get<graph::AxisAttrs>(red.attrs).axis != 3) {
                continue;
            }
            const Dims& out = red.outputs[0].shape;
            if (out.size() != 3 || out[1] <= 0 || out[1] != out[2]) continue;
            const int64_t n = out[0], k = out[1];
            const Value mul_v = red.inputs[0];
            if (!sole(mul_v)) continue;
            const Node& mul = nodes[static_cast<size_t>(mul_v.node)];
            if (mul.kind != OpKind::Mul || mul.outputs[0].shape.size() != 4) continue;
            const int64_t r = mul.outputs[0].shape[3];
            if (r <= 0 || mul.outputs[0].shape != (Dims{n, k, k, r}) ||
                !sycl_be::pair_dot_fits(k, r, attention_.local_bytes)) {
                continue;
            }
            Value a_rv, b_rv;
            if (graph_.type(mul.inputs[0]).shape == (Dims{n, k, 1, r}) &&
                graph_.type(mul.inputs[1]).shape == (Dims{n, 1, k, r})) {
                a_rv = mul.inputs[0];
                b_rv = mul.inputs[1];
            } else if (graph_.type(mul.inputs[1]).shape == (Dims{n, k, 1, r}) &&
                       graph_.type(mul.inputs[0]).shape == (Dims{n, 1, k, r})) {
                a_rv = mul.inputs[1];
                b_rv = mul.inputs[0];
            } else {
                continue;
            }
            if (!sole(a_rv) || !sole(b_rv)) continue;
            const Node& a_r = nodes[static_cast<size_t>(a_rv.node)];
            const Node& b_r = nodes[static_cast<size_t>(b_rv.node)];
            if (a_r.kind != OpKind::Reshape || b_r.kind != OpKind::Reshape) continue;
            const Value a = a_r.inputs[0], b = b_r.inputs[0];
            if (graph_.type(a).shape != (Dims{n, k, r}) || graph_.type(b).shape != (Dims{n, k, r}) ||
                dt(a) != DType::F32 || dt(b) != DType::F32) {
                continue;
            }
            for (int32_t id : {mul_v.node, a_rv.node, b_rv.node}) {
                fused_[static_cast<size_t>(id)] = Fused::Skip;
                reads_[static_cast<size_t>(id)].clear();
            }
            pair_dot_[i] = 1;
            reads_[i] = {a, b};
        }
    }

    // Shortlist rescore ReduceSum(Mul(Reshape(x, [T, 1, K]), Gather(W, ids)), axis=2) (blocks::shortlist_head_rows)
    // or MatMul(x [1, K], Gather(W, ids [S])) (blocks::shortlist_head) as one sycl_be::gather_dot launch, avoiding
    // materializing [T, S, K] f32.
    void plan_gather_dot(const std::vector<int>& readers, const WeightStore& weights) {
        const auto& nodes = graph_.nodes();
        gather_dot_.assign(nodes.size(), 0);
        const auto sole = [&](Value v) {
            const auto u = static_cast<size_t>(v.node);
            return v.index == 0 && readers[u] == 1 && fused_[u] == Fused::No;
        };
        const auto ok_weight = [&](Value v, int64_t k) {
            const auto u = static_cast<size_t>(v.node);
            if (v.index != 0 || nodes[u].kind != OpKind::Weight) return false;
            const DType d = dt(v);
            if (d == DType::F32 || d == DType::F16) return true;
            if (!device_quantized(d) || k % 32 != 0) return false;
            const TensorView& tv = weights.get(std::get<graph::WeightAttrs>(nodes[u].attrs).name);
            if (is_quantized(tv.dtype)) return tv.quant.group >= 32 && k % tv.quant.group == 0;
            return tv.dtype == DType::Block && !quant_.block_float && sycl_be::block_as_pack(tv.block);
        };
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& red = nodes[i];
            if (fused_[i] != Fused::No) continue;
            if (red.kind == OpKind::MatMul) {
                const Dims& out = red.outputs[0].shape;
                const Value x = red.inputs[0], gth_v = red.inputs[1];
                if (out.size() != 2 || out[0] != 1 || out[1] <= 0 || !sole(gth_v)) continue;
                const Node& gth = nodes[static_cast<size_t>(gth_v.node)];
                if (gth.kind != OpKind::Gather) continue;
                const Value w = gth.inputs[0], ids = gth.inputs[1];
                const Dims& xs = graph_.type(x).shape;
                const int64_t s = out[1];
                if (xs.size() != 2 || xs[0] != 1 || xs[1] <= 0 || dt(x) != DType::F32 || dt(ids) != DType::I32 ||
                    graph_.type(ids).shape != (Dims{s}) || graph_.type(w).shape.size() != 2 ||
                    graph_.type(w).shape[1] != xs[1] || !ok_weight(w, xs[1])) {
                    continue;
                }
                fused_[static_cast<size_t>(gth_v.node)] = Fused::Skip;
                reads_[static_cast<size_t>(gth_v.node)].clear();
                gather_dot_[i] = 1;
                reads_[i] = {x, w, ids};
                continue;
            }
            if (red.kind != OpKind::ReduceSum || pair_dot_[i] != 0 ||
                std::get<graph::AxisAttrs>(red.attrs).axis != 2) {
                continue;
            }
            const Dims& out = red.outputs[0].shape;
            if (out.size() != 2 || out[1] <= 0) continue;
            const int64_t t = out[0], s = out[1];
            const Value mul_v = red.inputs[0];
            if (!sole(mul_v)) continue;
            const Node& mul = nodes[static_cast<size_t>(mul_v.node)];
            if (mul.kind != OpKind::Mul || mul.outputs[0].shape.size() != 3) continue;
            const int64_t k = mul.outputs[0].shape[2];
            if (k <= 0 || mul.outputs[0].shape != (Dims{t, s, k})) continue;
            Value x_rv, gth_v;
            if (sole(mul.inputs[0]) && nodes[static_cast<size_t>(mul.inputs[0].node)].kind == OpKind::Reshape &&
                sole(mul.inputs[1]) && nodes[static_cast<size_t>(mul.inputs[1].node)].kind == OpKind::Gather) {
                x_rv = mul.inputs[0];
                gth_v = mul.inputs[1];
            } else if (sole(mul.inputs[1]) && nodes[static_cast<size_t>(mul.inputs[1].node)].kind == OpKind::Reshape &&
                       sole(mul.inputs[0]) && nodes[static_cast<size_t>(mul.inputs[0].node)].kind == OpKind::Gather) {
                x_rv = mul.inputs[1];
                gth_v = mul.inputs[0];
            } else {
                continue;
            }
            const Node& x_r = nodes[static_cast<size_t>(x_rv.node)];
            const Node& gth = nodes[static_cast<size_t>(gth_v.node)];
            const Value x = x_r.inputs[0];
            const Value w = gth.inputs[0];
            const Value ids = gth.inputs[1];
            if (graph_.type(x_rv).shape != (Dims{t, 1, k}) || graph_.type(x).shape != (Dims{t, k}) ||
                dt(x) != DType::F32 || dt(ids) != DType::I32 || graph_.type(ids).shape != (Dims{t, s}) ||
                graph_.type(w).shape.size() != 2 || graph_.type(w).shape[1] != k || !ok_weight(w, k)) {
                continue;
            }
            for (int32_t id : {mul_v.node, x_rv.node, gth_v.node}) {
                fused_[static_cast<size_t>(id)] = Fused::Skip;
                reads_[static_cast<size_t>(id)].clear();
            }
            gather_dot_[i] = 1;
            reads_[i] = {x, w, ids};
        }
    }

    // Fused MTP pre-layer prep: Concat({RmsNorm(Gather(embed, ids), w_e), RmsNorm(BufferGather(hidden_at), w_h)}, 1)
    // in one launch (replaces 5 launches and 4 global-memory intermediates in Qwen3.5/3.8 MTP drafting).
    void plan_mtp_prep(const std::vector<int>& readers, const WeightStore& weights) {
        const auto& nodes = graph_.nodes();
        mtp_prep_of_.assign(nodes.size(), -1);
        mtp_preps_.clear();
        const auto sole = [&](Value v) {
            const auto u = static_cast<size_t>(v.node);
            return v.index == 0 && readers[u] == 1 && fused_[u] == Fused::No;
        };
        const auto ok_embed = [&](Value v, int64_t w) {
            const auto u = static_cast<size_t>(v.node);
            if (v.index != 0 || nodes[u].kind != OpKind::Weight) return false;
            const DType d = dt(v);
            if (d == DType::F32 || d == DType::F16) return true;
            if (!device_quantized(d)) return false;
            const TensorView& tv = weights.get(std::get<graph::WeightAttrs>(nodes[u].attrs).name);
            if (is_quantized(tv.dtype)) return tv.quant.group >= 1 && w % tv.quant.group == 0;
            return tv.dtype == DType::Block && !quant_.block_float && sycl_be::block_as_pack(tv.block);
        };
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& cat = nodes[i];
            if (cat.kind != OpKind::Concat || fused_[i] != Fused::No || cat.inputs.size() != 2 ||
                std::get<graph::AxisAttrs>(cat.attrs).axis != 1 || dt(Value{static_cast<int32_t>(i), 0}) != DType::F32) {
                continue;
            }
            const Dims& out = cat.outputs[0].shape;
            if (out.size() != 2 || out[1] <= 0 || (out[1] & 1) != 0) continue;
            const int64_t width = out[1] / 2;
            if (static_cast<size_t>(width) * sizeof(float) > static_cast<size_t>(attention_.local_bytes)) continue;
            const Value n0_v = cat.inputs[0], n1_v = cat.inputs[1];
            if (!sole(n0_v) || !sole(n1_v)) continue;
            const Node& n0 = nodes[static_cast<size_t>(n0_v.node)];
            const Node& n1 = nodes[static_cast<size_t>(n1_v.node)];
            if (n0.kind != OpKind::RmsNorm || n1.kind != OpKind::RmsNorm || n0.inputs.size() != 2 ||
                n1.inputs.size() != 2 || std::get<graph::NormAttrs>(n0.attrs).axis >= 0 ||
                std::get<graph::NormAttrs>(n1.attrs).axis >= 0) {
                continue;
            }
            const Value w_e = n0.inputs[1], w_h = n1.inputs[1];
            if (dt(w_e) != DType::F32 || dt(w_h) != DType::F32 || numel(graph_.type(w_e).shape) != width ||
                numel(graph_.type(w_h).shape) != width) {
                continue;
            }
            const Value gth_v = n0.inputs[0], bg_v = n1.inputs[0];
            if (!sole(gth_v) || !sole(bg_v)) continue;
            const Node& gth = nodes[static_cast<size_t>(gth_v.node)];
            const Node& bg = nodes[static_cast<size_t>(bg_v.node)];
            if (gth.kind != OpKind::Gather || bg.kind != OpKind::BufferGather) continue;
            const Value emb = gth.inputs[0], ids = gth.inputs[1], h_at = bg.inputs[0];
            if (dt(ids) != DType::I32 || dt(h_at) != DType::I32 || graph_.type(emb).shape.size() != 2 ||
                graph_.type(emb).shape[1] != width || !ok_embed(emb, width)) {
                continue;
            }
            const auto& ba = std::get<graph::BufferAttrs>(bg.attrs);
            if (ba.shape.size() < 2 || ba.shape[0] <= 0 || numel(ba.shape) / ba.shape[0] != width) continue;

            for (int32_t id : {n0_v.node, n1_v.node, gth_v.node, bg_v.node}) {
                fused_[static_cast<size_t>(id)] = Fused::Skip;
                reads_[static_cast<size_t>(id)].clear();
            }
            mtp_prep_of_[i] = static_cast<int32_t>(mtp_preps_.size());
            mtp_preps_.push_back({bg_v.node, std::get<graph::NormAttrs>(n0.attrs).eps,
                                  std::get<graph::NormAttrs>(n1.attrs).eps});
            reads_[i] = {emb, ids, w_e, h_at, w_h};
        }
    }

    // RmsNorm(Add(a, b), w) over the last axis of [T, width], a and b of that shape, w a row of f32 leaves (the Add
    // usually read by the next Add too: the residual stream): the Add's launch writes the sum and the norm
    // (add_rms_norm), the norm's memory live from the Add (norm_at_), the norm not launched. The dense decoders'
    // residual (Qwen3.5, Qwen3.8 and alike: a norm after each branch's add), at every step's rows.
    void plan_add_norm() {
        const auto& nodes = graph_.nodes();
        add_norm_.assign(nodes.size(), -1);
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& n = nodes[i];
            if (n.kind != OpKind::RmsNorm || fused_[i] != Fused::No || norm_at_[i] >= 0 || n.inputs.size() != 2 ||
                n.inputs[0].index != 0 || std::get<graph::NormAttrs>(n.attrs).axis >= 0)
                continue;
            const auto ad = static_cast<size_t>(n.inputs[0].node);
            const Node& add = nodes[ad];
            const Dims& out = n.outputs[0].shape;
            if (add.kind != OpKind::Add || fused_[ad] != Fused::No || add_norm_[ad] >= 0 || norm_bias_[ad] >= 0 ||
                mm_add_[ad] >= 0 || moe_[ad] >= 0 || selector_of_[ad] >= 0 || out.size() != 2 || out[0] != kT ||
                add.outputs[0].shape != out || graph_.type(add.inputs[0]).shape != out ||
                graph_.type(add.inputs[1]).shape != out || dt(add.inputs[0]) != DType::F32 ||
                dt(add.inputs[1]) != DType::F32 || dt(n.inputs[1]) != DType::F32 ||
                graph_.type(n.inputs[1]).shape != Dims{out[1]})
                continue;
            const OpKind wk = graph_.node(n.inputs[1]).kind;
            if (wk != OpKind::Constant && wk != OpKind::Weight) continue;
            add_norm_[ad] = static_cast<int32_t>(i);
            norm_at_[i] = static_cast<int32_t>(ad);
            reads_[i].clear();  // its weight is a leaf the Add's launch reads in place
        }
    }

    struct MoePlan {  // a MoE block run as sycl_be::moe_block (plan_moe)
        Value x, logits, gate_up, down;
        Value shared_gate, shared_up, shared_down, shared_logit;  // invalid: no shared expert
        int64_t experts = 0, inter = 0, hidden = 0, top_k = 0;
    };
    // blocks::moe as Qwen3.5's mixtures of experts and Qwen4 build it: a softmax router whose top k are renormalized,
    // SwiGLU experts in one gate|up bank, and a shared expert weighed by sigmoid(x . w) or none, its weights a pack's
    // q8 / q4 of one format that sycl_be::moe_block takes (models/common/blocks.cpp; moe/sycl_moe_block.cpp). From
    // TopK(Softmax(logits)) to the block's output (the Add of the shared expert, or the routed ReduceSum) every op is
    // skipped and the output node runs the block's launches (moe_: its MoePlan; reads_: x, the logits); the router's
    // MatMul runs as before. The graph stays as the model builds it: convert's formats and GPTQ's taps see the banks,
    // and cpu-ref runs every op. The Adds of a shared expert are matched first, then routed sums alone.
    void plan_moe(const std::vector<int>& readers, const WeightStore& weights) {
        const auto& nodes = graph_.nodes();
        moe_.assign(nodes.size(), -1);
        if (!quant_.moe_block) return;
        for (const bool shared : {true, false}) {
            for (size_t out = 0; out < nodes.size(); ++out) {
                if (fused_[out] != Fused::No || moe_[out] >= 0) continue;
                MoeMatch m;
                if (!match_moe(out, shared, readers, weights, m)) continue;
                for (const int64_t s : m.skip) {
                    fused_[static_cast<size_t>(s)] = Fused::Skip;
                    reads_[static_cast<size_t>(s)].clear();
                }
                moe_[out] = static_cast<int32_t>(moes_.size());
                moes_.push_back(m.plan);
                reads_[out] = {m.plan.x, m.plan.logits};
            }
        }
        if (!moes_.empty()) log::debug("sycl: ", moes_.size(), " mixture-of-experts blocks run as moe_block");
    }
    struct MoeMatch {
        MoePlan plan;
        std::vector<int64_t> skip;  // the block's nodes but the output and the router
    };
    // Whether node `out` is a block's output: the Add of the routed sum and the shared expert (`shared`), or the
    // routed sum ReduceSum(Mul(ExpertMatMul(h, down, idx), Reshape(weights)), axis 1).
    bool match_moe(size_t out, bool shared, const std::vector<int>& readers, const WeightStore& weights,
                   MoeMatch& m) const {
        const auto& nodes = graph_.nodes();
        const auto in = [&](int64_t n, size_t k) { return nodes[static_cast<size_t>(n)].inputs[k]; };
        // the value v as node kind k's output 0, read by nothing but its reader here: its node, or -1
        const auto sole = [&](const Value& v, OpKind k, int reads = 1) -> int64_t {
            const auto n = static_cast<size_t>(v.node);
            if (v.index != 0 || nodes[n].kind != k || readers[n] != reads || fused_[n] != Fused::No) return -1;
            return static_cast<int64_t>(n);
        };
        // binary node n's operands as kinds a and b, in either order: {a's node, b's node}, or -1s
        const auto operands = [&](int64_t n, OpKind a, OpKind b) -> std::pair<int64_t, int64_t> {
            for (size_t k = 0; k < 2; ++k) {
                const int64_t x = sole(in(n, k), a), y = sole(in(n, 1 - k), b);
                if (x >= 0 && y >= 0) return {x, y};
            }
            return {-1, -1};
        };
        int64_t routed = static_cast<int64_t>(out), shared_mul = -1;
        if (shared) {
            if (nodes[out].kind != OpKind::Add) return false;
            std::tie(routed, shared_mul) = operands(static_cast<int64_t>(out), OpKind::ReduceSum, OpKind::Mul);
            if (routed < 0) return false;
            m.skip.push_back(routed);
        } else if (nodes[out].kind != OpKind::ReduceSum) {
            return false;
        }
        if (std::get<graph::AxisAttrs>(nodes[static_cast<size_t>(routed)].attrs).axis != 1) return false;
        const int64_t mul = sole(in(routed, 0), OpKind::Mul);
        if (mul < 0) return false;
        const auto [y, wr] = operands(mul, OpKind::ExpertMatMul, OpKind::Reshape);
        if (y < 0) return false;
        const Value idx = in(y, 2), down = in(y, 1);
        // h = Mul(Silu(Slice(both, 2, 0, I)), Slice(both, 2, I, 2 I)), both = ExpertMatMul(x, gate_up, idx)
        const int64_t hm = sole(in(y, 0), OpKind::Mul);
        if (hm < 0) return false;
        const auto [silu, usl] = operands(hm, OpKind::Silu, OpKind::Slice);
        if (silu < 0) return false;
        const int64_t gsl = sole(in(silu, 0), OpKind::Slice);
        if (gsl < 0 || in(gsl, 0) != in(usl, 0)) return false;
        const int64_t both = sole(in(gsl, 0), OpKind::ExpertMatMul, 2);
        if (both < 0 || in(both, 2) != idx) return false;
        const Value x = in(both, 0), gate_up = in(both, 1);
        const Dims& gs = graph_.type(gate_up).shape;
        const Dims& xs = graph_.type(x).shape;
        if (gs.size() != 3 || xs.size() != 2 || dt(x) != DType::F32 || graph_.type(in(y, 0)).shape.size() != 3)
            return false;
        const int64_t experts = gs[0], inter = gs[1] / 2, hidden = gs[2];
        const auto slice_is = [&](int64_t sl, int64_t begin, int64_t end) {
            const auto& a = std::get<graph::SliceAttrs>(nodes[static_cast<size_t>(sl)].attrs);
            return a.axis == 2 && a.begin == begin && (a.end == end || (a.end == graph::kSliceEnd && end == 2 * inter));
        };
        if (!slice_is(gsl, 0, inter) || !slice_is(usl, inter, 2 * inter) || xs[1] != hidden ||
            graph_.type(down).shape != Dims{experts, hidden, inter})
            return false;
        // idx, weights = TopK(Softmax(logits)), the weights renormalized: Reshape(Div(w, Reshape(ReduceSum(w, 1))))
        const auto topk = static_cast<int64_t>(idx.node);
        if (idx.index != 1 || nodes[static_cast<size_t>(topk)].kind != OpKind::TopK) return false;
        const Value tw{static_cast<int32_t>(topk), 0};
        const int64_t div = sole(in(wr, 0), OpKind::Div);
        const int64_t sr = div < 0 || in(div, 0) != tw ? -1 : sole(in(div, 1), OpKind::Reshape);
        const int64_t ss = sr < 0 ? -1 : sole(in(sr, 0), OpKind::ReduceSum);
        if (ss < 0 || in(ss, 0) != tw || std::get<graph::AxisAttrs>(nodes[static_cast<size_t>(ss)].attrs).axis != 1)
            return false;
        // the values read by the sum and the div, the ids by the two expert matmuls
        if (readers[static_cast<size_t>(topk)] != 4 || fused_[static_cast<size_t>(topk)] != Fused::No) return false;
        const int64_t sm = sole(in(topk, 0), OpKind::Softmax);
        if (sm < 0) return false;
        const Value logits = in(sm, 0);
        const Node& router = graph_.node(logits);
        if (logits.index != 0 || router.kind != OpKind::MatMul || router.inputs[0] != x || dt(logits) != DType::F32 ||
            graph_.type(logits).shape != Dims{xs[0], experts})
            return false;
        m.skip.insert(m.skip.end(), {mul, wr, y, hm, silu, gsl, usl, both, div, sr, ss, topk, sm});
        MoePlan& p = m.plan;
        p.x = x;
        p.logits = logits;
        p.gate_up = gate_up;
        p.down = down;
        p.experts = experts;
        p.inter = inter;
        p.hidden = hidden;
        p.top_k = std::get<graph::TopKAttrs>(nodes[static_cast<size_t>(topk)].attrs).k;
        if (shared) {
            // Mul(MatMul(Mul(Silu(MatMul(x, sg)), MatMul(x, su)), sd), Sigmoid(MatMul(x, w)))
            const auto [sdm, sig] = operands(shared_mul, OpKind::MatMul, OpKind::Sigmoid);
            if (sdm < 0) return false;
            const int64_t glm = sole(in(sig, 0), OpKind::MatMul);
            const int64_t shm = sole(in(sdm, 0), OpKind::Mul);
            if (glm < 0 || shm < 0) return false;
            const auto [ssilu, sum] = operands(shm, OpKind::Silu, OpKind::MatMul);
            const int64_t sgm = ssilu < 0 ? -1 : sole(in(ssilu, 0), OpKind::MatMul);
            if (sgm < 0 || in(sgm, 0) != x || in(sum, 0) != x || in(glm, 0) != x) return false;
            p.shared_gate = in(sgm, 1);
            p.shared_up = in(sum, 1);
            p.shared_down = in(sdm, 1);
            p.shared_logit = in(glm, 1);
            const DType lt = dt(p.shared_logit);
            if (graph_.node(p.shared_logit).kind != OpKind::Weight || (lt != DType::F16 && lt != DType::F32) ||
                graph_.type(p.shared_logit).shape != Dims{1, hidden} ||
                graph_.type(p.shared_gate).shape != Dims{inter, hidden} ||
                graph_.type(p.shared_up).shape != Dims{inter, hidden} ||
                graph_.type(p.shared_down).shape != Dims{hidden, inter})
                return false;
            m.skip.insert(m.skip.end(), {shared_mul, sig, sdm, glm, shm, ssilu, sum, sgm});
        }
        // every weight a pack's q8 / q4 of the banks' format and group, without AWQ input scales
        const auto pack = [&](const Value& w) -> const TensorView* {
            const Node& wn = graph_.node(w);
            if (wn.kind != OpKind::Weight || !device_quantized(dt(w))) return nullptr;
            const TensorView& v = weights.get(std::get<graph::WeightAttrs>(wn.attrs).name);
            return is_quantized(v.dtype) && v.quant.input_scales == nullptr ? &v : nullptr;
        };
        const TensorView* first = pack(gate_up);
        if (first == nullptr) return false;
        for (const Value& w : {down, p.shared_gate, p.shared_up, p.shared_down}) {
            if (!w.valid()) continue;
            const TensorView* v = pack(w);
            if (v == nullptr || v->dtype != first->dtype || v->quant.group != first->quant.group ||
                (v->quant.biases == nullptr) != (first->quant.biases == nullptr))
                return false;
        }
        return shape_fits(p);
    }
    // The shapes sycl_be::moe_block takes (moe_block_fits without the pointers).
    static bool shape_fits(const MoePlan& m) {
        return m.hidden % 256 == 0 && m.inter % 256 == 0 && m.hidden * 2 < (int64_t{1} << 24) && m.experts >= 1 &&
               m.experts <= sycl_be::kMoeBlockMaxExperts && m.top_k >= 1 && m.top_k <= sycl_be::kMoeBlockMaxTopK &&
               m.top_k <= m.experts;
    }
    // The weights of a MoE block on the device.
    sycl_be::MoeBlockWeights moe_weights(const MoePlan& m) const {
        sycl_be::MoeBlockWeights w;
        const auto quant = [&](const Value& v) { return leaf_quant_[static_cast<size_t>(v.node)]; };
        w.gate_up = quant(m.gate_up);
        w.down = quant(m.down);
        if (m.shared_gate.valid()) {
            w.shared_gate = quant(m.shared_gate);
            w.shared_up = quant(m.shared_up);
            w.shared_down = quant(m.shared_down);
            w.shared_logit = leaf_ptr_[static_cast<size_t>(m.shared_logit.node)];
            w.shared_logit_f16 = dt(m.shared_logit) == DType::F16;
        }
        w.experts = m.experts;
        w.inter = m.inter;
        w.hidden = m.hidden;
        w.top_k = m.top_k;
        return w;
    }

    // The launch a gated residual's down MatMul `lead` (gated_down_) runs past the GEMV's rows: itself and its
    // quantized siblings (mm_parts_) as the parts, the f16 matmul of the same x beside them (gated_dense_: the inject,
    // which a pack keeps in f16), their weights and (with `pointers`, a run's) outputs; count 0 where gated_down does
    // not take the plan's step (x of at most the GEMV's rows or not in f32 in the graph, an output not in f32, weights
    // it does not read). The same answer for a plan whatever the run (build_plan's Plan::half_normed rests on it): x
    // is a value of the arena, whose blocks align as gated_down needs.
    struct GatedDown {
        int count = 0;
        sycl_be::QuantGemvPart parts[sycl_be::kQuantGemvParts];
        sycl_be::GatedDense dense;
        const sycl_be::GatedDense* dense_ptr() const { return dense.n > 0 ? &dense : nullptr; }
    };
    GatedDown gated_down_group(size_t lead, const Plan& p, bool pointers = true) const {
        GatedDown g;
        if (gated_down_[lead] == 0 || mm_leader_[lead] >= 0) return g;
        const Node& n = graph_.nodes()[lead];
        const Dims& x = p.shapes[static_cast<size_t>(n.inputs[0].node)][static_cast<size_t>(n.inputs[0].index)];
        const int64_t k = graph_.type(n.inputs[1]).shape[1];
        const int64_t m = numel(x) / k;
        if ((m != 1 && m <= sycl_be::kGemvMaxRows) || dt(n.inputs[0]) != DType::F32) return g;
        const auto out = [&](size_t node) {
            return pointers ? reinterpret_cast<float*>(ptr(p, Value{static_cast<int32_t>(node), 0})) : nullptr;
        };
        const std::vector<int32_t> one{static_cast<int32_t>(lead)};
        const std::vector<int32_t>& members = mm_parts_[lead].empty() ? one : mm_parts_[lead];
        const auto count = static_cast<int>(members.size());
        for (int j = 0; j < count; ++j) {
            const auto mj = static_cast<size_t>(members[static_cast<size_t>(j)]);
            if (dt(Value{static_cast<int32_t>(mj), 0}) != DType::F32) return g;
            const Value wj = graph_.nodes()[mj].inputs[1];
            g.parts[j] = {leaf_quant_[static_cast<size_t>(wj.node)], out(mj), graph_.type(wj).shape[0]};
        }
        if (const int32_t dm = gated_dense_[lead]; dm >= 0) {
            if (dt(Value{dm, 0}) != DType::F32) return g;
            const Value w = graph_.nodes()[static_cast<size_t>(dm)].inputs[1];
            g.dense = {reinterpret_cast<const half*>(leaf_ptr_[static_cast<size_t>(w.node)]),
                       out(static_cast<size_t>(dm)), graph_.type(w).shape[0]};
        }
        const bool fits = m == 1 ? sycl_be::gated_down_decode_fits(g.parts, count, g.dense_ptr(), k)
                                 : sycl_be::gated_down_fits(g.parts, count, g.dense_ptr(), k);
        if (fits) g.count = count;
        return g;
    }

    // Matmuls on f16 weights over a static number of rows that sycl_be::packed_gemm takes without splitting K (it
    // measured faster than oneMKL there): their weights packed once (upload_packed), a bias added after (an Add of a
    // [N] row) and a GELU after that run in the epilogue, matmuls of one x in one launch (an attention's q, k and v),
    // and a residual add's GEMM (mm_add_) accumulates in place. A group's outputs are written when its first output
    // node runs (pk_groups_[g].lead); reads_ of each output: x, the weight and the bias.
    void plan_packed(const std::vector<int>& readers) {
        const auto& nodes = graph_.nodes();
        pk_of_.assign(nodes.size(), -1);
        const auto static_rows = [&](const Value& x, int64_t k) -> int64_t {
            const Dims& d = graph_.type(x).shape;
            if (std::any_of(d.begin(), d.end(), [](int64_t v) { return v == kT || v == kL; })) return 0;
            return numel(d) / k;
        };
        // a weight leaf of f16 (its other readers may take the plain one: settle_packed)
        const auto own_weight = [&](const Value& w) {
            const auto wn = static_cast<size_t>(w.node);
            return nodes[wn].kind == OpKind::Weight && dtype_[wn][0] == DType::F16 && graph_.type(w).shape.size() == 2;
        };
        // a few rows: gated residuals Add(h, Mul(x @ W^T, g)) with g a [N] row, as one launch each
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& a = nodes[i];
            if (a.kind != OpKind::Add || fused_[i] != Fused::No || mm_add_[i] >= 0 || norm_bias_[i] >= 0 ||
                act_mul_[i] >= 0 || moe_[i] >= 0)
                continue;
            for (size_t side = 0; side < 2; ++side) {
                const Value h = a.inputs[side];
                const auto mul = static_cast<size_t>(a.inputs[1 - side].node);
                if (a.inputs[1 - side].index != 0 || nodes[mul].kind != OpKind::Mul || readers[mul] != 1 ||
                    fused_[mul] != Fused::No || act_mul_[mul] >= 0 || geglu_[mul] != 0)
                    continue;
                for (size_t s2 = 0; s2 < 2; ++s2) {
                    const auto mm = static_cast<size_t>(nodes[mul].inputs[s2].node);
                    const Value gv = nodes[mul].inputs[1 - s2];
                    if (nodes[mul].inputs[s2].index != 0 || nodes[mm].kind != OpKind::MatMul || readers[mm] != 1 ||
                        fused_[mm] != Fused::No || !own_weight(nodes[mm].inputs[1]))
                        continue;
                    const Dims& ws = graph_.type(nodes[mm].inputs[1]).shape;
                    const int64_t m = static_rows(nodes[mm].inputs[0], ws[1]);
                    const OpKind gk = nodes[static_cast<size_t>(gv.node)].kind;
                    if (m == 0 || (gk != OpKind::Constant && gk != OpKind::Weight) || dt(gv) != DType::F32 ||
                        graph_.type(gv).shape != Dims{ws[0]} || dt(h) != DType::F32 ||
                        graph_.type(h).shape != graph_.type(Value{static_cast<int32_t>(mm), 0}).shape ||
                        !sycl_be::few_gemm_fits(m, ws[0], ws[1], 1))
                        continue;
                    PackedGroup grp{static_cast<int32_t>(i), nodes[mm].inputs[0], ws[1], sycl_be::PackedEpi::F32,
                                    {PackedMember{static_cast<int32_t>(i), nodes[mm].inputs[1], Value{-1, 0}, ws[0]}}};
                    grp.kind = PackedKind::FewResidual;
                    grp.r = h;
                    grp.g = gv;
                    pk_of_[i] = static_cast<int32_t>(pk_groups_.size());
                    pk_groups_.push_back(grp);
                    fused_[mm] = Fused::Skip;
                    fused_[mul] = Fused::Skip;
                    packed_mm_[mm] = 1;
                    reads_[mm].clear();
                    reads_[mul].clear();
                    reads_[i] = {nodes[mm].inputs[0], nodes[mm].inputs[1], h, gv};
                    break;
                }
                if (pk_of_[i] >= 0) break;
            }
        }
        // a few rows: matmuls of one x in one launch, each output in its own dtype
        std::map<std::pair<int32_t, int32_t>, size_t> few_open;
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& mm = nodes[i];
            if (mm.kind != OpKind::MatMul || fused_[i] != Fused::No || !own_weight(mm.inputs[1])) continue;
            const Dims& ws = graph_.type(mm.inputs[1]).shape;
            const int64_t m = static_rows(mm.inputs[0], ws[1]);
            if (m == 0 || !sycl_be::few_gemm_fits(m, ws[0], ws[1], 1)) continue;
            const auto key = std::make_pair(mm.inputs[0].node, mm.inputs[0].index);
            auto it = few_open.find(key);
            if (it != few_open.end()) {
                const PackedGroup& g = pk_groups_[it->second];
                int64_t n = ws[0];
                for (const PackedMember& p : g.parts) n += p.n;
                if (g.k != ws[1] || g.parts.size() >= 4 || !sycl_be::few_gemm_fits(m, n, ws[1], 1)) it = few_open.end();
            }
            if (it == few_open.end()) {
                it = few_open.insert_or_assign(key, pk_groups_.size()).first;
                PackedGroup grp{static_cast<int32_t>(i), mm.inputs[0], ws[1], sycl_be::PackedEpi::F16, {}};
                grp.kind = PackedKind::FewParts;
                pk_groups_.push_back(grp);
            }
            PackedGroup& g = pk_groups_[it->second];
            g.parts.push_back(PackedMember{static_cast<int32_t>(i), mm.inputs[1], Value{-1, 0}, ws[0]});
            g.lead = std::min(g.lead, static_cast<int32_t>(i));
            pk_of_[i] = static_cast<int32_t>(it->second);
            packed_mm_[i] = 1;
            reads_[i] = {mm.inputs[0], mm.inputs[1]};
        }
        // residual GEMMs that accumulate in place
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (mm_add_[i] < 0) continue;
            const Value w = reads_[i][2];
            if (!own_weight(w)) continue;
            const Dims& ws = graph_.type(w).shape;
            const int64_t m = static_rows(reads_[i][1], ws[1]);
            const int64_t n = ws[0];
            const std::span<const int64_t> ns(&n, 1);
            if (m == 0 || !sycl_be::packed_gemm_fits(m, ns, ws[1], sycl_be::PackedEpi::AccF32)) continue;
            pk_of_[i] = static_cast<int32_t>(pk_groups_.size());
            packed_mm_[static_cast<size_t>(mm_add_[i])] = 1;
            pk_groups_.push_back(PackedGroup{static_cast<int32_t>(i), reads_[i][1], ws[1], sycl_be::PackedEpi::AccF32,
                                             {PackedMember{static_cast<int32_t>(i), w, Value{-1, 0}, n}}});
        }
        // the rest: each matmul's output node (itself, the Add of its bias, or the GELU after that), grouped by x
        std::map<std::tuple<int32_t, int32_t, bool>, size_t> open;  // (x, gelu) -> its group with room
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& mm = nodes[i];
            if (mm.kind != OpKind::MatMul || fused_[i] != Fused::No || !own_weight(mm.inputs[1])) continue;
            const Dims& ws = graph_.type(mm.inputs[1]).shape;
            const int64_t m = static_rows(mm.inputs[0], ws[1]);
            const int64_t n = ws[0];
            if (m == 0) continue;
            size_t out = i;
            Value bias{-1, 0};
            bool gelu = false;
            const auto sole_reader = [&](size_t v) -> int64_t {  // the one node that reads v, or -1
                if (readers[v] != 1) return -1;
                for (size_t r = v + 1; r < nodes.size(); ++r) {
                    for (const Value& in : nodes[r].inputs)
                        if (static_cast<size_t>(in.node) == v) return static_cast<int64_t>(r);
                }
                return -1;
            };
            const int64_t r = sole_reader(i);
            if (r >= 0 && nodes[static_cast<size_t>(r)].kind == OpKind::Add) {
                const auto ri = static_cast<size_t>(r);
                const Node& add = nodes[ri];
                const Value other = add.inputs[0].node == static_cast<int32_t>(i) ? add.inputs[1] : add.inputs[0];
                const OpKind ok = nodes[static_cast<size_t>(other.node)].kind;
                if (fused_[ri] == Fused::No && norm_bias_[ri] < 0 && act_mul_[ri] < 0 && mm_add_[ri] < 0 &&
                    (ok == OpKind::Weight || ok == OpKind::Constant) && dt(other) == DType::F32 &&
                    graph_.type(other).shape == Dims{n} && graph_.type(Value{static_cast<int32_t>(ri), 0}).shape ==
                                                               graph_.type(Value{static_cast<int32_t>(i), 0}).shape) {
                    out = ri;
                    bias = other;
                    const int64_t g = sole_reader(ri);
                    if (g >= 0 && nodes[static_cast<size_t>(g)].kind == OpKind::GeluTanh &&
                        fused_[static_cast<size_t>(g)] == Fused::No) {
                        out = static_cast<size_t>(g);
                        gelu = true;
                    }
                }
            }
            const sycl_be::PackedEpi epi = gelu ? sycl_be::PackedEpi::GeluF16 : sycl_be::PackedEpi::F16;
            const auto key = std::make_tuple(mm.inputs[0].node, mm.inputs[0].index, gelu);
            std::vector<int64_t> ns{n};
            auto it = open.find(key);
            if (it != open.end()) {
                const PackedGroup& g = pk_groups_[it->second];
                ns.clear();
                for (const PackedMember& p : g.parts) ns.push_back(p.n);
                ns.push_back(n);
                if (g.k != ws[1] || g.parts.size() >= static_cast<size_t>(sycl_be::kPackedParts) ||
                    !sycl_be::packed_gemm_fits(m, ns, ws[1], epi)) {
                    it = open.end();
                    ns = {n};
                }
            }
            if (it == open.end()) {
                if (!sycl_be::packed_gemm_fits(m, ns, ws[1], epi)) continue;
                it = open.insert_or_assign(key, pk_groups_.size()).first;
                pk_groups_.push_back(PackedGroup{static_cast<int32_t>(out), mm.inputs[0], ws[1], epi, {}});
            }
            PackedGroup& g = pk_groups_[it->second];
            g.parts.push_back(PackedMember{static_cast<int32_t>(out), mm.inputs[1], bias, n});
            g.lead = std::min(g.lead, static_cast<int32_t>(out));
            pk_of_[out] = static_cast<int32_t>(it->second);
            packed_mm_[i] = 1;
            fused_[i] = out != i ? Fused::Skip : Fused::No;
            if (out != i) reads_[i].clear();
            if (gelu) {  // the bias Add runs in the epilogue too
                const auto add = static_cast<size_t>(sole_reader(i));
                fused_[add] = Fused::Skip;
                reads_[add].clear();
            }
            reads_[out] = {mm.inputs[0], mm.inputs[1]};
            if (bias.node >= 0) reads_[out].push_back(bias);
        }
    }

    // Conv2d nodes the matrix-engine kernel runs (conv_xmx: a 3x3 with padding 1 or a 1x1, stride 1, batch 1, its
    // weights f16, packed once at upload; with an upsampling of 2 for a 3x3).
    void plan_conv_xmx() {
        const auto& nodes = graph_.nodes();
        conv_xmx_.assign(nodes.size(), 0);
        conv_w_.assign(nodes.size(), nullptr);
        if (!attention_.xmx || precision_ != DType::F16) return;
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& n = nodes[i];
            if (n.kind != OpKind::Conv2d || graph_.node(n.inputs[1]).kind != OpKind::Weight) continue;
            const auto& a = std::get<graph::Conv2dAttrs>(n.attrs);
            const Dims& xs = graph_.type(n.inputs[0]).shape;
            const Dims& ws = graph_.type(n.inputs[1]).shape;
            const Dims& os = n.outputs[0].shape;
            const int64_t k = ws[2], pad = k / 2;
            const bool pads = a.pad_top == pad && a.pad_bottom == pad && a.pad_left == pad && a.pad_right == pad;
            const bool plain = a.groups == 1 && a.stride_h == 1 && a.stride_w == 1 && a.dilation_h == 1 &&
                               a.dilation_w == 1 && ws[3] == k && (k == 3 || (k == 1 && a.upsample == 1)) &&
                               (a.upsample == 1 || a.upsample == 2);
            if (xs[0] == 1 && os[3] > 0 && plain && pads && dt(n.inputs[0]) == DType::F32 &&
                dtype_[i][0] == DType::F32 &&
                sycl_be::conv_xmx_fits(xs[1], os[2], os[3], ws[0], static_cast<int>(k), a.upsample == 2)) {
                conv_xmx_[i] = 1;
            } else if (xs[0] == 1 && xs[2] == 1 && os[2] == 1 && ws[2] == 1 && a.groups == 1 && a.stride_h == 1 &&
                       a.stride_w == 1 && a.dilation_h == 1 && a.pad_top == 0 && a.pad_bottom == 0 &&
                       a.upsample == 1 && dt(n.inputs[0]) == DType::F32 && dtype_[i][0] == DType::F32 &&
                       sycl_be::conv1d_xmx_fits(xs[1], ws[0], static_cast<int>(ws[3]), static_cast<int>(a.dilation_w),
                                                static_cast<int>(a.pad_left), static_cast<int>(a.pad_right))) {
                conv_xmx_[i] = 2;
            }
        }
    }

    // A weight goes to the device only packed when every op that reads it is a matmul a packed kernel runs (a flow
    // step's layers read the same weights) or a convolution conv_xmx runs; otherwise its plain copy is uploaded too.
    void settle_packed() {
        const auto& nodes = graph_.nodes();
        packed_only_.assign(nodes.size(), 0);
        std::vector<uint8_t> plain(nodes.size(), 0);  // read by something else
        for (size_t i = 0; i < nodes.size(); ++i) {
            for (size_t k = 0; k < nodes[i].inputs.size(); ++k) {
                const auto w = static_cast<size_t>(nodes[i].inputs[k].node);
                if (nodes[w].kind != OpKind::Weight) continue;
                const bool packed = k == 1 && ((nodes[i].kind == OpKind::MatMul && packed_mm_[i] != 0) ||
                                               (nodes[i].kind == OpKind::Conv2d && conv_xmx_[i] != 0));
                if (packed) {
                    packed_only_[w] = 1;
                } else {
                    plain[w] = 1;
                }
            }
        }
        for (size_t w = 0; w < nodes.size(); ++w) {
            if (plain[w] != 0) packed_only_[w] = 0;
        }
    }

    // Once the dtypes are known: a store group's outputs share one, the launch's epilogue; matmuls whose output's dtype
    // differs from the folded ones' (or the first's) leave the group for the GEMM path, their weights unpacked.
    void finish_packed() {
        for (size_t g = 0; g < pk_groups_.size(); ++g) {
            PackedGroup& grp = pk_groups_[g];
            if (grp.epi == sycl_be::PackedEpi::AccF32 || grp.kind != PackedKind::Packed) continue;
            const auto dtype_of = [&](const PackedMember& p) { return dtype_[static_cast<size_t>(p.out)][0]; };
            const auto folded = [&](const PackedMember& p) {
                return graph_.nodes()[static_cast<size_t>(p.out)].kind != OpKind::MatMul;
            };
            DType want = dtype_of(grp.parts[0]);
            for (const PackedMember& p : grp.parts) {
                if (folded(p)) want = dtype_of(p);
            }
            std::vector<PackedMember> kept;
            for (const PackedMember& p : grp.parts) {
                if (dtype_of(p) == want || folded(p)) {
                    kept.push_back(p);
                    continue;
                }
                const auto out = static_cast<size_t>(p.out);  // a plain matmul again
                pk_of_[out] = -1;
                packed_mm_[out] = 0;
                reads_[out] = graph_.nodes()[out].inputs;
            }
            XS_CHECK(std::all_of(kept.begin(), kept.end(), [&](const PackedMember& p) { return dtype_of(p) == want; }),
                     "sycl: the folded outputs of a packed GEMM differ in dtype");
            grp.parts = std::move(kept);
            grp.lead = grp.parts.empty() ? -1 : grp.parts[0].out;
            for (const PackedMember& p : grp.parts) grp.lead = std::min(grp.lead, p.out);
        }
        settle_packed();
    }

    // Fused InstanceNorm / AdaIN1d (+ optional Snake or LeakyRelu):
    //   Add(Mul(LayerNorm(x, non-affine), scale[row]), bias[row]) [-> Snake | LeakyRelu]
    // where scale and bias broadcast a single value per row over x's trailing axis.
    void plan_adain(const std::vector<int>& readers) {
        const auto& nodes = graph_.nodes();
        adain_of_.assign(nodes.size(), -1);
        const auto sole = [&](Value v) {
            const auto u = static_cast<size_t>(v.node);
            return readers[u] == 1 && fused_[u] == Fused::No && dt(v) == DType::F32;
        };
        const auto row_broadcast = [&](const Dims& s, const Dims& x_shape) {
            if (s.size() != x_shape.size() || s.size() < 2 || s.back() != 1) return false;
            for (size_t d = 0; d + 1 < s.size(); ++d) {
                if (s[d] != x_shape[d] || s[d] <= 0) return false;
            }
            return true;
        };
        std::vector<int32_t> sole_consumer(nodes.size(), -1);
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (fused_[i] != Fused::No) continue;
            for (const Value& in : nodes[i].inputs) {
                const auto u = static_cast<size_t>(in.node);
                if (readers[u] == 1 && sole_consumer[u] == -1) sole_consumer[u] = static_cast<int32_t>(i);
            }
        }
        for (size_t add_i = 0; add_i < nodes.size(); ++add_i) {
            const Node& add = nodes[add_i];
            if (add.kind != OpKind::Add || fused_[add_i] != Fused::No || norm_bias_[add_i] >= 0 ||
                mm_add_[add_i] >= 0 || selector_of_[add_i] >= 0 || dt(Value{static_cast<int32_t>(add_i), 0}) != DType::F32)
                continue;
            const Dims& out_s = add.outputs[0].shape;
            if (out_s.size() < 2) continue;
            Value mul_v{-1, 0}, bias_v{-1, 0};
            for (size_t k = 0; k < 2; ++k) {
                if (graph_.type(add.inputs[k]).shape == out_s &&
                    row_broadcast(graph_.type(add.inputs[1 - k]).shape, out_s) &&
                    dt(add.inputs[1 - k]) == DType::F32 && sole(add.inputs[k]) &&
                    nodes[static_cast<size_t>(add.inputs[k].node)].kind == OpKind::Mul) {
                    mul_v = add.inputs[k];
                    bias_v = add.inputs[1 - k];
                    break;
                }
            }
            if (mul_v.node < 0) continue;
            const auto mul_i = static_cast<size_t>(mul_v.node);
            const Node& mul = nodes[mul_i];
            Value ln_v{-1, 0}, scale_v{-1, 0};
            for (size_t k = 0; k < 2; ++k) {
                if (graph_.type(mul.inputs[k]).shape == out_s &&
                    row_broadcast(graph_.type(mul.inputs[1 - k]).shape, out_s) &&
                    dt(mul.inputs[1 - k]) == DType::F32 && sole(mul.inputs[k])) {
                    const auto li = static_cast<size_t>(mul.inputs[k].node);
                    if (nodes[li].kind == OpKind::LayerNorm && nodes[li].inputs.size() == 1 &&
                        dt(nodes[li].inputs[0]) == DType::F32) {
                        ln_v = mul.inputs[k];
                        scale_v = mul.inputs[1 - k];
                        break;
                    }
                }
            }
            if (ln_v.node < 0) continue;
            const auto ln_i = static_cast<size_t>(ln_v.node);
            const Node& ln = nodes[ln_i];
            const float eps = std::get<graph::NormAttrs>(ln.attrs).eps;

            size_t head = add_i;
            AdainPlan plan;
            plan.eps = eps;
            std::vector<Value> rds = {ln.inputs[0], scale_v, bias_v};

            if (readers[add_i] == 1 && sole_consumer[add_i] >= 0) {
                const auto ci = static_cast<size_t>(sole_consumer[add_i]);
                const Node& cn = nodes[ci];
                if (fused_[ci] == Fused::No && dt(Value{static_cast<int32_t>(ci), 0}) == DType::F32) {
                    if (cn.kind == OpKind::Snake && cn.inputs[0].node == static_cast<int32_t>(add_i)) {
                        const int axis = std::get<graph::AxisAttrs>(cn.attrs).axis;
                        int64_t rows_c = 1;
                        for (size_t d = 0; d + 1 < out_s.size(); ++d) rows_c *= out_s[d];
                        const int64_t ch = out_s[static_cast<size_t>(axis)];
                        bool inner_is_last = (static_cast<size_t>(axis) + 1 < out_s.size());
                        for (size_t d = static_cast<size_t>(axis) + 1; d + 1 < out_s.size(); ++d) {
                            if (out_s[d] != 1) inner_is_last = false;
                        }
                        if (inner_is_last && ch == rows_c && dt(cn.inputs[1]) == DType::F32 &&
                            dt(cn.inputs[2]) == DType::F32) {
                            head = ci;
                            plan.act_kind = 1;
                            rds.push_back(cn.inputs[1]);
                            rds.push_back(cn.inputs[2]);
                        }
                    } else if (cn.kind == OpKind::LeakyRelu && cn.inputs[0].node == static_cast<int32_t>(add_i)) {
                        head = ci;
                        plan.act_kind = 2;
                        plan.leaky_slope = std::get<graph::ScaleAttrs>(cn.attrs).factor;
                    }
                }
            }

            fused_[ln_i] = Fused::Skip;
            reads_[ln_i].clear();
            fused_[mul_i] = Fused::Skip;
            reads_[mul_i].clear();
            if (head != add_i) {
                fused_[add_i] = Fused::Skip;
                reads_[add_i].clear();
            }
            adain_of_[head] = static_cast<int32_t>(adains_.size());
            adains_.push_back(plan);
            reads_[head] = std::move(rds);
        }
    }

    // Trees of elementwise ops that no other fusion claimed run as one elementwise program each (a gated residual
    // a + b * c, an activation of a matmul's output plus its bias, a gate's mix of two streams), their leaves in
    // f32; a tree whose values need more registers than the program has runs op by op. reads_ of a root: its leaves.
    void plan_elementwise(const std::vector<int>& readers) {
        const auto& nodes = graph_.nodes();
        graph::GroupRules rules;
        rules.max_leaves = sycl_be::kEwLeaves;
        rules.max_ops = sycl_be::kEwSteps;
        rules.free = [&](size_t i) {
            return fused_[i] == Fused::No && act_mul_[i] < 0 && norm_bias_[i] < 0 && mm_add_[i] < 0 &&
                   attn_split_[i] < 0 && pk_of_[i] < 0 && moe_[i] < 0 && add_norm_[i] < 0 && selector_of_[i] < 0 &&
                   adain_of_[i] < 0;
        };
        rules.readable = [&](Value v) { return dt(v) == DType::F32; };
        ew_group_.assign(nodes.size(), -1);
        for (graph::ElementwiseGroup& group : graph::elementwise_groups(graph_, readers, rules)) {
            std::optional<std::vector<sycl_be::EwStep>> steps = elementwise_steps(group);
            if (!steps) continue;
            for (const int32_t f : group.folded) {
                fused_[static_cast<size_t>(f)] = Fused::Skip;
                reads_[static_cast<size_t>(f)].clear();
            }
            const auto root = static_cast<size_t>(group.root);
            ew_group_[root] = static_cast<int32_t>(ew_groups_.size());
            reads_[root].clear();
            for (const graph::GroupLeaf& leaf : group.leaves) reads_[root].push_back(leaf.value);
            ew_groups_.push_back({std::move(group), std::move(*steps)});
        }
    }

    // A group's steps with their registers, or nothing when they do not fit the program's.
    std::optional<std::vector<sycl_be::EwStep>> elementwise_steps(const graph::ElementwiseGroup& group) const {
        std::vector<std::pair<int, int>> operands;
        std::vector<bool> unary;
        for (const graph::GroupOp& op : group.ops) {
            const OpKind k = graph_.nodes()[static_cast<size_t>(op.node)].kind;
            operands.emplace_back(op.a, op.b);
            unary.push_back(k != OpKind::Add && k != OpKind::Mul && k != OpKind::Div);
        }
        std::optional<std::vector<sycl_be::EwStep>> steps =
            sycl_be::allocate_registers(static_cast<int>(group.leaves.size()), operands, unary);
        if (!steps) return std::nullopt;
        for (size_t s = 0; s < group.ops.size(); ++s) {
            const Node& n = graph_.nodes()[static_cast<size_t>(group.ops[s].node)];
            sycl_be::EwStep& st = (*steps)[s];
            st.op = sycl_be::EwOp::Unary;
            switch (n.kind) {
                case OpKind::Add: st.op = sycl_be::EwOp::Add; break;
                case OpKind::Mul: st.op = sycl_be::EwOp::Mul; break;
                case OpKind::Div: st.op = sycl_be::EwOp::Div; break;
                case OpKind::Scale:
                    st.unary = sycl_be::UnaryOp::Scale;
                    st.p = std::get<graph::ScaleAttrs>(n.attrs).factor;
                    break;
                case OpKind::Softcap:
                    st.unary = sycl_be::UnaryOp::Softcap;
                    st.p = std::get<graph::SoftcapAttrs>(n.attrs).cap;
                    break;
                case OpKind::Clamp:
                    st.unary = sycl_be::UnaryOp::Clamp;
                    st.p = std::get<graph::ClampAttrs>(n.attrs).lo;
                    st.q = std::get<graph::ClampAttrs>(n.attrs).hi;
                    break;
                case OpKind::Tanh: st.unary = sycl_be::UnaryOp::Tanh; break;
                case OpKind::GeluTanh: st.unary = sycl_be::UnaryOp::GeluTanh; break;
                case OpKind::Gelu: st.unary = sycl_be::UnaryOp::Gelu; break;
                case OpKind::Sigmoid: st.unary = sycl_be::UnaryOp::Sigmoid; break;
                case OpKind::Silu: st.unary = sycl_be::UnaryOp::Silu; break;
                case OpKind::Softplus: st.unary = sycl_be::UnaryOp::Softplus; break;
                case OpKind::LeakyRelu:
                    st.unary = sycl_be::UnaryOp::LeakyRelu;
                    st.p = std::get<graph::ScaleAttrs>(n.attrs).factor;
                    break;
                case OpKind::SignedSqrt:
                    st.unary = sycl_be::UnaryOp::SignedSqrt;
                    st.p = std::get<graph::NormAttrs>(n.attrs).eps;
                    break;
                default: fail(where(static_cast<size_t>(group.ops[s].node)), ": not an elementwise op");
            }
        }
        return steps;
    }

    // The programs of every group at a plan's shapes, in device memory (Plan::ew_programs).
    void build_elementwise_programs(Plan& p) const {
        if (ew_groups_.empty()) return;
        const auto shape = [&](Value v) -> const Dims& {
            return p.shapes[static_cast<size_t>(v.node)][static_cast<size_t>(v.index)];
        };
        std::vector<sycl_be::EwProgram> programs(ew_groups_.size());
        for (size_t g = 0; g < ew_groups_.size(); ++g) {
            const graph::ElementwiseGroup& group = ew_groups_[g].group;
            sycl_be::EwProgram& pr = programs[g];
            const int64_t n = numel(p.shapes[static_cast<size_t>(group.root)][0]);
            for (size_t k = 0; k < ew_groups_[g].steps.size(); ++k) {
                const sycl_be::EwStep& st = ew_groups_[g].steps[k];
                pr.code[k] = sycl_be::pack_step(st);
                pr.p[k] = st.p;
                pr.q[k] = st.q;
            }
            for (size_t l = 0; l < group.leaves.size(); ++l) {
                const graph::GroupLeaf& ref = group.leaves[l];
                sycl_be::EwLeaf& leaf = pr.leaf[l];
                leaf.f16 = dt(ref.value) == DType::F16 ? 1 : 0;
                switch (ref.map) {
                    case graph::LeafMap::Same:
                        break;
                    case graph::LeafMap::Period:
                        leaf.inner = static_cast<int32_t>(numel(shape(ref.operand)));
                        leaf.outer = 0;
                        leaf.step = 1;
                        break;
                    case graph::LeafMap::Block:
                        leaf.inner = static_cast<int32_t>(n / numel(shape(ref.operand)));
                        break;
                    case graph::LeafMap::Slice: {
                        const Node& s = graph_.nodes()[static_cast<size_t>(ref.slice)];
                        const auto& a = std::get<graph::SliceAttrs>(s.attrs);
                        const Dims& in = shape(s.inputs[0]);
                        const auto axis = static_cast<size_t>(a.axis);
                        int64_t rest = 1;
                        for (size_t d = axis + 1; d < in.size(); ++d) rest *= in[d];
                        const int64_t begin = a.begin < 0 ? a.begin + in[axis] : a.begin;
                        leaf.inner = static_cast<int32_t>(p.shapes[static_cast<size_t>(ref.slice)][0][axis] * rest);
                        leaf.outer = static_cast<int32_t>(in[axis] * rest);
                        leaf.step = 1;
                        leaf.offset = static_cast<int32_t>(begin * rest);
                        break;
                    }
                }
            }
        }
        const size_t bytes = programs.size() * sizeof(sycl_be::EwProgram);
        p.ew_programs = DeviceBuffer(q_, bytes);
        q_.memcpy(p.ew_programs.get(), programs.data(), bytes).wait();
    }

    // Root i's elementwise program.
    void run_elementwise(size_t i, const Plan& p) {
        const auto g = static_cast<size_t>(ew_group_[i]);
        const graph::ElementwiseGroup& group = ew_groups_[g].group;
        const void* data[sycl_be::kEwLeaves] = {};
        for (size_t l = 0; l < group.leaves.size(); ++l) data[l] = ptr(p, group.leaves[l].value);
        const auto* program = reinterpret_cast<const sycl_be::EwProgram*>(p.ew_programs.get()) + g;
        const auto leaves = static_cast<int>(group.leaves.size());
        const auto steps = static_cast<int>(ew_groups_[g].steps.size());
        const int64_t n = numel(p.shapes[i][0]);
        char* out = ptr(p, Value{static_cast<int32_t>(i), 0});
        if (dt(Value{static_cast<int32_t>(i), 0}) == DType::F16) {
            sycl_be::elementwise(q_, program, leaves, steps, data, reinterpret_cast<half*>(out), n);
        } else {
            sycl_be::elementwise(q_, program, leaves, steps, data, reinterpret_cast<float*>(out), n);
        }
    }

    // TopK(1) of a MatMul by a q8 head two-stage heads take (sycl_two_stage_head.cpp): its own launch, f32 x.
    void plan_heads() {
        const auto& nodes = graph_.nodes();
        head_of_.assign(nodes.size(), -1);
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& n = nodes[i];
            if (n.kind != OpKind::TopK || std::get<graph::TopKAttrs>(n.attrs).k != 1) continue;
            const auto mm = static_cast<size_t>(n.inputs[0].node);
            const Node& m = nodes[mm];
            if (m.kind != OpKind::MatMul || n.inputs[0].index != 0 || fused_[mm] != Fused::No || mm_leader_[mm] >= 0 ||
                !mm_parts_[mm].empty() || mm_add_[mm] >= 0 ||
                nodes[static_cast<size_t>(m.inputs[1].node)].kind != OpKind::Weight ||
                !device_quantized(dt(m.inputs[1])) || dt(m.inputs[0]) != DType::F32) {
                continue;
            }
            const Dims& ws = graph_.type(m.inputs[1]).shape;
            if (ws.size() != 2 || !sycl_be::two_stage_head_fits(leaf_quant_[static_cast<size_t>(m.inputs[1].node)],
                                                                ws[0], ws[1])) {
                continue;
            }
            HeadPlan h{static_cast<int32_t>(mm), static_cast<int32_t>(i), m.inputs[0], m.inputs[1], ws[0], ws[1], {}};
            for (size_t c = 0; c < nodes.size(); ++c) {
                if (c == i) continue;
                for (const Value& in : nodes[c].inputs) {
                    if (in.node == static_cast<int32_t>(mm)) h.readers.push_back(static_cast<int32_t>(c));
                }
            }
            head_of_[mm] = head_of_[i] = static_cast<int32_t>(heads_.size());
            heads_.push_back(std::move(h));
        }
    }

    // Whether head node i's (its MatMul's or TopK's) step runs in two stages: the copy made, the q8 head on
    // gemv_quant_t at the step's rows.
    bool head_runs(size_t i, const Plan& p) const {
        if (heads_off_ || head_of_.empty() || head_of_[i] < 0) return false;
        const HeadPlan& h = heads_[static_cast<size_t>(head_of_[i])];
        const sycl_be::QuantWeight& w8 = leaf_quant_[static_cast<size_t>(h.w.node)];
        if (shared_.heads.count(w8.codes) == 0) return false;
        const int64_t m = numel(p.shapes[static_cast<size_t>(h.x.node)][static_cast<size_t>(h.x.index)]) / h.k;
        return m >= 1 && m <= sycl_be::kTwoStageMaxRows && rows_ == nullptr &&
               sycl_be::quant_path(m, h.n, h.k, w8, quant_) == sycl_be::QuantPath::Gemv;
    }

    // Head node `topk`'s two stages, where its MatMul did not launch: the TopK's outputs, each row's flag.
    bool run_head(size_t topk, const Plan& p) {
        if (live_now_ == nullptr || head_of_.empty() || head_of_[topk] < 0 || !head_runs(topk, p)) return false;
        const HeadPlan& h = heads_[static_cast<size_t>(head_of_[topk])];
        if ((*live_now_)[static_cast<size_t>(h.mm)] != kHeadMatMul) return false;
        const sycl_be::QuantWeight& w8 = leaf_quant_[static_cast<size_t>(h.w.node)];
        const int64_t m = numel(p.shapes[static_cast<size_t>(h.x.node)][static_cast<size_t>(h.x.index)]) / h.k;
        sycl_be::two_stage_head_argmax(q_, reinterpret_cast<const float*>(ptr(p, h.x)), w8,
                                       shared_.heads.at(w8.codes).head, m,
                                       reinterpret_cast<float*>(ptr(p, Value{h.topk, 0})),
                                       reinterpret_cast<int32_t*>(ptr(p, Value{h.topk, 1})), shared_.head_flags(),
                                       get(sycl_be::two_stage_head_scratch(m, h.n, h.k)));
        q_.memcpy(shared_.head_ok_host, shared_.head_flags(), static_cast<size_t>(m) * sizeof(int32_t));
        if (std::find(heads_ran_.begin(), heads_ran_.end(), topk) == heads_ran_.end()) heads_ran_.push_back(topk);
        return true;
    }

    // After a run's outputs came back: a head whose rows the copy did not all certify runs as the q8 head (its x and
    // output live to the step's end, build_plan) and the outputs come back again. Before the head's MatMul runs again,
    // nothing; true when it ran.
    bool settle_heads(const Plan& p, const Step& step) {
        if (heads_ran_.empty()) return false;
        bool again = false;
        for (const size_t topk : heads_ran_) {
            const HeadPlan& h = heads_[static_cast<size_t>(head_of_[topk])];
            const int64_t m = numel(p.shapes[static_cast<size_t>(h.x.node)][static_cast<size_t>(h.x.index)]) / h.k;
            int64_t certified = 0;
            for (int64_t r = 0; r < m; ++r) certified += shared_.head_ok_host[r] != 0 ? 1 : 0;
            head_rows_ += m;
            head_misses_ += m - certified;
            if (certified == m) continue;
            heads_off_ = true;
            launch(static_cast<size_t>(h.mm), p, step);
            launch(topk, p, step);
            heads_off_ = false;
            again = true;
        }
        heads_ran_.clear();
        return again;
    }

    void finish_mm_parts() {
        const auto& nodes = graph_.nodes();
        const auto weight = [&](int32_t m) -> const sycl_be::QuantWeight& {
            return leaf_quant_[static_cast<size_t>(nodes[static_cast<size_t>(m)].inputs[1].node)];
        };
        for (size_t i = 0; i < mm_parts_.size(); ++i) {
            std::vector<int32_t>& parts = mm_parts_[i];
            if (parts.empty()) continue;
            std::vector<int32_t> kept{parts[0]};
            for (size_t j = 1; j < parts.size(); ++j) {
                if (sycl_be::quant_gemv_parts_match(weight(parts[j]), weight(parts[0]))) {
                    kept.push_back(parts[j]);
                } else {
                    mm_leader_[static_cast<size_t>(parts[j])] = -1;
                }
            }
            parts = kept.size() > 1 ? std::move(kept) : std::vector<int32_t>{};
        }
    }

    // Mul(GeluTanh(x @ Wg^T), x @ Wu^T), f16 weights read by those matmuls alone, over a static number of rows the
    // kernel takes: one launch of the GEMM pair whose epilogue multiplies (geglu_gemm), so neither product is written
    // and read back (a Gemma MLP's gate and up: 27 MB each a π0.5 prefix layer). The weights go to the device once,
    // packed together (upload_leaves); reads_: x, Wg, Wu.
    void plan_geglu(const std::vector<int>& readers) {
        const auto& nodes = graph_.nodes();
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (act_mul_[i] != static_cast<int8_t>(sycl_be::UnaryOp::GeluTanh)) continue;
            const auto gm = static_cast<size_t>(reads_[i][0].node);
            const auto um = static_cast<size_t>(reads_[i][1].node);
            const Node& g = nodes[gm];
            const Node& u = nodes[um];
            if (reads_[i][0].index != 0 || reads_[i][1].index != 0 || g.kind != OpKind::MatMul ||
                u.kind != OpKind::MatMul || fused_[gm] != Fused::No || fused_[um] != Fused::No || readers[gm] != 1 ||
                readers[um] != 1 || g.inputs[0] != u.inputs[0])
                continue;
            const auto wg = static_cast<size_t>(g.inputs[1].node);
            const auto wu = static_cast<size_t>(u.inputs[1].node);
            if (nodes[wg].kind != OpKind::Weight || nodes[wu].kind != OpKind::Weight || dtype_[wg][0] != DType::F16 ||
                dtype_[wu][0] != DType::F16)
                continue;
            const Dims& ws = graph_.type(g.inputs[1]).shape;
            const Dims& x = graph_.type(g.inputs[0]).shape;
            if (graph_.type(u.inputs[1]).shape != ws || ws.size() != 2 ||
                std::any_of(x.begin(), x.end(), [](int64_t v) { return v == kT || v == kL; }))
                continue;
            const int64_t m = numel(x) / ws[1];
            int8_t kind = 0;  // 1: geglu_gemm; 2: few_gemm_geglu (a few rows, bound by the weights' bytes)
            if (sycl_be::geglu_gemm_fits(m, ws[0], ws[1])) {
                kind = 1;
            } else if (sycl_be::few_gemm_fits(m, 2 * ws[0], ws[1], 2)) {
                kind = 2;
            }
            if (kind == 0) continue;
            fused_[gm] = Fused::Skip;
            fused_[um] = Fused::Skip;
            act_mul_[i] = -1;
            geglu_[i] = kind;
            packed_mm_[gm] = 1;
            packed_mm_[um] = 1;
            reads_[i] = {g.inputs[0], g.inputs[1], u.inputs[1]};
            reads_[gm].clear();
            reads_[um].clear();
        }
    }

    // Whether MatMul `lead`'s siblings run in its launch this step: an x of at most kGemvMaxRows rows in f32, f32
    // outputs (the GEMVs), or past those rows when every sibling takes quant_gemm and writes one dtype (mm_parts_few).
    bool mm_parts_run(size_t lead, const Plan& p) const {
        if (mm_parts_[lead].empty()) return false;
        const Node& n = graph_.nodes()[lead];
        const Dims& x = p.shapes[static_cast<size_t>(n.inputs[0].node)][static_cast<size_t>(n.inputs[0].index)];
        if (gated_down_group(lead, p, false).count > 0) return true;  // one gated_down launch
        if (mm_parts_xmx(lead, p)) return true;
        if (numel(x) / graph_.type(n.inputs[1]).shape[1] > sycl_be::kGemvMaxRows) return mm_parts_few(lead, p);
        return dt(n.inputs[0]) == DType::F32 && std::all_of(mm_parts_[lead].begin(), mm_parts_[lead].end(), [&](int32_t m) {
            return dt(Value{m, 0}) == DType::F32;
        });
    }
    // Whether the siblings take one gemv_quant_xmx launch this step: every one there (sycl_be::xmx_gemv), the outputs
    // of one type (f32 up to the GEMV's rows, where x is f32 too).
    bool mm_parts_xmx(size_t lead, const Plan& p) const {
        const Node& n = graph_.nodes()[lead];
        const Dims& x = p.shapes[static_cast<size_t>(n.inputs[0].node)][static_cast<size_t>(n.inputs[0].index)];
        const int64_t k = graph_.type(n.inputs[1]).shape[1];
        const int64_t m = numel(x) / k;
        const DType y = dt(Value{static_cast<int32_t>(lead), 0});
        if (m <= sycl_be::kGemvMaxRows && (dt(n.inputs[0]) != DType::F32 || y != DType::F32)) return false;
        sycl_be::QuantPart<float> parts[sycl_be::kQuantGemvParts];
        const auto count = static_cast<int>(mm_parts_[lead].size());
        for (int j = 0; j < count; ++j) {
            const int32_t mj = mm_parts_[lead][static_cast<size_t>(j)];
            if (dt(Value{mj, 0}) != y) return false;
            const Value wj = graph_.nodes()[static_cast<size_t>(mj)].inputs[1];
            parts[j] = {leaf_quant_[static_cast<size_t>(wj.node)], nullptr, graph_.type(wj).shape[0]};
        }
        return sycl_be::xmx_gemv(m, parts, count, k, quant_);
    }
    bool mm_parts_few(size_t lead, const Plan& p) const {
        const Node& n = graph_.nodes()[lead];
        const Dims& x = p.shapes[static_cast<size_t>(n.inputs[0].node)][static_cast<size_t>(n.inputs[0].index)];
        const int64_t k = graph_.type(n.inputs[1]).shape[1];
        const int64_t m = numel(x) / k;
        if (m <= sycl_be::kGemvMaxRows) return false;
        sycl_be::QuantPart<float> parts[sycl_be::kQuantGemvParts];
        const auto count = static_cast<int>(mm_parts_[lead].size());
        for (int j = 0; j < count; ++j) {
            const int32_t mj = mm_parts_[lead][static_cast<size_t>(j)];
            if (dt(Value{mj, 0}) != dt(Value{static_cast<int32_t>(lead), 0})) return false;
            const Value wj = graph_.nodes()[static_cast<size_t>(mj)].inputs[1];
            parts[j] = {leaf_quant_[static_cast<size_t>(wj.node)], nullptr, graph_.type(wj).shape[0]};
        }
        return sycl_be::quant_parts_few_rows(m, parts, count, k, quant_);
    }

    // Values that only GEMM-path matmuls and quantized matmuls past the GEMV (as x) and GEMM-path attention (as q, k,
    // v) read are kept in f16, written so by the kernel that makes them: those GEMMs run on f16 operands anyway, so a
    // conversion pass disappears and the traffic halves. Attention operands produced in f16 (projections, RoPE) round
    // q, k and v to f16 before the scores, the convention of the f16 KV cache. Static shapes only (dynamic ones can take the f32-only GEMV and
    // per-row paths). A fixed point: start from every eligible value, drop any whose readers cannot take f16.
    void plan_half_values() {
        if (precision_ != DType::F16) return;
        const auto& nodes = graph_.nodes();
        const size_t count = nodes.size();
        std::vector<std::vector<std::pair<size_t, size_t>>> readers(count);  // (reader, input index) of output 0
        for (size_t i = 0; i < count; ++i) {
            for (size_t k = 0; k < reads_[i].size(); ++k) {
                if (reads_[i][k].index == 0) readers[static_cast<size_t>(reads_[i][k].node)].emplace_back(i, k);
            }
        }
        std::vector<uint8_t> output(count, 0);
        for (const auto& o : graph_.outputs())
            output[static_cast<size_t>(o.value.node)] = 1;
        const auto static_shape = [](const Dims& d) {
            return std::none_of(d.begin(), d.end(), [](int64_t v) { return v == kT || v == kL; });
        };
        // A shape whose rows are past the GEMV's in every run: static, or T rows (and more) where every run of the
        // graph has more tokens than the GEMV takes (Graph::min_tokens).
        const auto long_rows = [&](const Dims& d) {
            if (std::find(d.begin(), d.end(), kL) != d.end()) return false;
            if (static_shape(d)) return true;
            return d[0] == kT && std::count(d.begin(), d.end(), kT) == 1 &&
                   graph_.min_tokens() > sycl_be::kGemvMaxRows;
        };
        const auto rows_of = [&](const Dims& d) {  // the fewest rows of [..., K]
            int64_t rows = 1;
            for (size_t j = 0; j + 1 < d.size(); ++j) rows *= d[j] == kT ? graph_.min_tokens() : d[j];
            return rows;
        };
        const auto gemm_matmul = [&](size_t m) {  // the matmul runs on the GEMM path with an f16 weight
            const Node& n = nodes[m];
            if (n.kind != OpKind::MatMul || dt(n.inputs[1]) != DType::F16) return false;
            const Dims& x = graph_.type(n.inputs[0]).shape;
            return long_rows(x) && rows_of(x) > sycl_be::kGemvMaxRows;
        };
        // a quantized matmul past the GEMV's rows: every path there reads x in f16 (sycl_be::QuantPath)
        const auto quant_matmul = [&](size_t m) {
            const Node& n = nodes[m];
            if (n.kind != OpKind::MatMul || !device_quantized(dt(n.inputs[1]))) return false;
            const Dims& x = graph_.type(n.inputs[0]).shape;
            return long_rows(x) && rows_of(x) > sycl_be::kGemvMaxRows;
        };
        const auto after_cache = [&](size_t a) {
            return nodes[a].kind == OpKind::Attention && std::get<graph::AttentionAttrs>(nodes[a].attrs).after_cache;
        };
        // A run of many tokens (Graph::min_tokens) over its own: T rows, T past the GEMV's in every run.
        const auto long_run = [&](const Dims& d) { return !static_shape(d) && long_rows(d); };
        // Attention over static shapes, or over a long run's own keys (a vision tower's patches): its shape, T taken
        // at its fewest (the matrix paths take any more).
        const auto attention_of = [&](size_t a) -> std::optional<sycl_be::AttentionShape> {
            const Node& n = nodes[a];
            if (n.kind != OpKind::Attention || after_cache(a) || dt(n.inputs[1]) == kKvCodes) return std::nullopt;
            const Dims& q = graph_.type(n.inputs[0]).shape;
            const Dims& k = graph_.type(n.inputs[1]).shape;
            const bool fixed = static_shape(q) && static_shape(k);
            if (!fixed && !(long_run(q) && long_run(k))) return std::nullopt;
            const Step fewest{graph_.min_tokens(), 0};
            const Dims qr = resolve(q, fewest), kr = resolve(k, fewest);
            return attention_shape(a, qr, kr, kr[0]);
        };
        const auto gemm_attention = [&](size_t a) {
            if (attention_.path == sycl_be::AttentionPath::Rows) return false;
            const std::optional<sycl_be::AttentionShape> s = attention_of(a);
            return s && sycl_be::attention_matrix_path(*s, attention_);
        };
        // attention whose fused kernels write f16 (sycl_be::attention_half_out): q, k and v in f16
        const auto fused_attention = [&](size_t a) {
            const std::optional<sycl_be::AttentionShape> s = attention_of(a);
            return s && sycl_be::attention_half_out_shape(*s, attention_, attn_split_[a] >= 0);
        };
        std::vector<uint8_t> half(count, 0);
        for (size_t i = 0; i < count; ++i) {
            const OpKind k = nodes[i].kind;
            const bool producer = k == OpKind::RmsNorm || k == OpKind::LayerNorm || k == OpKind::Add ||
                                  k == OpKind::Mul || k == OpKind::GeluTanh || k == OpKind::Gelu || k == OpKind::Silu ||
                                  k == OpKind::Rope || k == OpKind::Reshape || k == OpKind::Slice ||
                                  k == OpKind::Transpose || k == OpKind::Concat ||
                                  (k == OpKind::MatMul && (gemm_matmul(i) || quant_matmul(i))) || fused_attention(i);
            const bool f32_out =  // a gated residual's kernel writes f32
                pk_of_[i] >= 0 && pk_groups_[static_cast<size_t>(pk_of_[i])].kind == PackedKind::FewResidual;
            half[i] = producer && !f32_out && fused_[i] == Fused::No && mm_add_[i] < 0 && moe_[i] < 0 &&
                      dtype_[i][0] == DType::F32 &&
                      output[i] == 0 &&
                      nodes[i].outputs.size() == 1 && long_rows(nodes[i].outputs[0].shape) && !readers[i].empty();
        }
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t i = 0; i < count; ++i) {
                if (half[i] == 0) continue;
                const Node& n = nodes[i];
                bool ok = true;
                if (n.kind == OpKind::Reshape || n.kind == OpKind::Slice || n.kind == OpKind::Transpose) {
                    ok = half[static_cast<size_t>(n.inputs[0].node)];
                }
                if (n.kind == OpKind::Concat) {
                    for (const Value& in : n.inputs)
                        ok = ok && half[static_cast<size_t>(in.node)] != 0;
                }
                if (n.kind == OpKind::Attention) {  // the fused kernels read q, k and v in f16
                    const auto h = [&](size_t idx) { return half[static_cast<size_t>(reads_[i][idx].node)] != 0; };
                    const auto s2 = static_cast<size_t>(std::max<int>(attn_split_[i], 0));
                    ok = ok && h(0) && h(1) && h(2) && (attn_split_[i] < 0 || (h(s2) && h(s2 + 1)));
                }
                for (const auto& [r, k] : readers[i]) {
                    const OpKind rk = nodes[r].kind;
                    bool accept = false;
                    if (rk == OpKind::MatMul) {
                        accept = k == 0 && fused_[r] == Fused::No && (gemm_matmul(r) || quant_matmul(r));
                    } else if (rk == OpKind::Attention && attn_split_[r] >= 0) {  // the four parts in one type
                        const auto part = [&](size_t idx) { return half[static_cast<size_t>(reads_[r][idx].node)] != 0; };
                        const auto s2 = static_cast<size_t>(attn_split_[r]);
                        const bool kv = k == 1 || k == 2 || k == s2 || k == s2 + 1;
                        accept = gemm_attention(r) && (k == 0 || (kv && part(1) && part(2) && part(s2) && part(s2 + 1)));
                    } else if (rk == OpKind::Attention) {
                        const auto kv = [&](size_t idx) { return half[static_cast<size_t>(nodes[r].inputs[idx].node)] != 0; };
                        accept = gemm_attention(r) && (k == 0 || ((k == 1 || k == 2) && kv(1) && kv(2)));
                    } else if (rk == OpKind::Reshape || rk == OpKind::Slice || rk == OpKind::Transpose ||
                               rk == OpKind::Concat) {
                        accept = half[r] != 0;
                    } else if (rk == OpKind::Add && mm_add_[r] >= 0) {  // a fused residual GEMM: x in either type
                        accept = k == 1;
                    } else if (pk_of_[r] >= 0 && mm_add_[r] < 0) {  // a packed GEMM's x (plan_packed): either type
                        accept = k == 0;
                    } else if (rk == OpKind::Mul && geglu_[r] != 0) {  // a GeGLU pair: x in either type
                        accept = k == 0;
                    } else if (rk == OpKind::Rope) {  // over a long run, x in f16 when y is (a vision tower's q, k)
                        accept = k == 0 && half[r] != 0 && long_run(nodes[r].outputs[0].shape);
                    } else if (rk == OpKind::Mul && act_mul_[r] >= 0 && norm_gate_[r] < 0) {  // both in one type
                        accept = half[static_cast<size_t>(reads_[r][0].node)] != 0 &&
                                 half[static_cast<size_t>(reads_[r][1].node)] != 0;
                    }
                    ok = ok && accept;
                }
                if (!ok) {
                    half[i] = 0;
                    changed = true;
                }
            }
        }
        size_t halved = 0;
        for (size_t i = 0; i < count; ++i) {
            if (half[i] != 0) {
                dtype_[i][0] = DType::F16;
                ++halved;
            }
        }
        for (size_t i = 0; i < count; ++i) {  // views take their input's dtype
            const OpKind k = nodes[i].kind;
            if (k == OpKind::Reshape || k == OpKind::Slice || k == OpKind::Transpose) dtype_[i][0] = dt(nodes[i].inputs[0]);
        }
        if (halved > 0) log::debug("sycl: ", halved, " values kept in f16 for GEMMs and attention");
    }

    // A pack's quantized weight: codes, scales and (Q4) biases as stored.
    void upload_quantized(size_t node, const TensorView& view) {
        const int64_t cols = view.shape.back();
        const int64_t rows = numel(view.shape) / cols;  // an expert bank [E, N, K] is E * N rows
        const size_t scale_bytes = static_cast<size_t>(rows * (cols / view.quant.group)) * sizeof(uint16_t);
        const auto copy = [&](const void* src, size_t bytes) {
            shared_.weight_buffers.emplace_back(q_, std::max<size_t>(bytes, 1));
            q_.memcpy(shared_.weight_buffers.back().get(), src, bytes).wait();
            return shared_.weight_buffers.back().get();
        };
        sycl_be::QuantWeight w;
        w.q4 = view.dtype == DType::Q4;
        w.group = view.quant.group;
        w.codes = reinterpret_cast<const uint8_t*>(copy(view.data, view.nbytes()));
        w.scales = reinterpret_cast<const half*>(copy(view.quant.scales, scale_bytes));
        if (w.q4) w.biases = reinterpret_cast<const half*>(copy(view.quant.biases, scale_bytes));
        if (view.quant.input_scales != nullptr) {
            w.input_scales = reinterpret_cast<const float*>(
                copy(view.quant.input_scales, static_cast<size_t>(cols) * sizeof(float)));
        }
        leaf_ptr_[node] = const_cast<char*>(reinterpret_cast<const char*>(w.codes));
        leaf_quant_[node] = w;
    }

    // A GGUF block-format weight: as a pack's q8 / q4 where that is the same values (the pack kernels then read
    // it), else in the block kernels' layout.
    void upload_block(size_t node, const std::string& name, const TensorView& view) {
        const int64_t cols = view.shape.back();
        const int64_t rows = numel(view.shape) / cols;
        const auto* blocks = static_cast<const uint8_t*>(view.data);
        const auto copy = [&](const void* src, size_t bytes) {
            shared_.weight_buffers.emplace_back(q_, std::max<size_t>(bytes, 1));
            q_.memcpy(shared_.weight_buffers.back().get(), src, bytes).wait();
            return shared_.weight_buffers.back().get();
        };
        sycl_be::QuantWeight w;
        if (sycl_be::block_as_pack(view.block)) {
            const sycl_be::PackImage image = sycl_be::block_pack_image(view.block, blocks, rows, cols);
            w.q4 = image.q4;
            w.group = 32;
            w.codes = reinterpret_cast<const uint8_t*>(copy(image.codes.data(), image.codes.size()));
            w.scales = reinterpret_cast<const half*>(copy(image.scales.data(), image.scales.size() * sizeof(uint16_t)));
            if (!image.biases.empty()) {
                w.biases =
                    reinterpret_cast<const half*>(copy(image.biases.data(), image.biases.size() * sizeof(uint16_t)));
            }
        } else {
            XS_CHECK(sycl_be::block_on_device(view.block), "sycl: weight '", name, "' is in the GGUF block format ",
                     block_format_name(view.block), ", which no kernel reads yet (--backend-opt block=f16 decodes "
                     "block formats to f16 on the device)");
            const sycl_be::BlockImage image = sycl_be::block_image(view.block, blocks, rows, cols);
            const auto* base = reinterpret_cast<const uint8_t*>(copy(image.bytes.data(), image.bytes.size()));
            XS_CHECK(reinterpret_cast<uintptr_t>(base) % 64 == 0, "sycl: a device allocation is not 64-byte aligned");
            auto block = std::make_unique<sycl_be::BlockWeight>();
            block->format = view.block;
            for (int s = 0; s < image.streams; ++s) block->s[s] = base + image.offset[s];
            if (const auto grid = sycl_be::block_grid(view.block); !grid.empty()) {
                const auto it = shared_.block_grids.find(view.block);
                block->grid = it != shared_.block_grids.end()
                                  ? it->second
                                  : (shared_.block_grids[view.block] = reinterpret_cast<const uint32_t*>(
                                         copy(grid.data(), grid.size() * sizeof(uint32_t))));
            }
            w.q4 = false;
            w.codes = base;
            w.block = block.get();
            shared_.block_weights.push_back(std::move(block));
        }
        leaf_ptr_[node] = const_cast<char*>(reinterpret_cast<const char*>(w.codes));
        leaf_quant_[node] = w;
    }

    DeviceBuffer upload(const std::string& name, const void* data, DType src, const Dims& shape, DType dst) {
        const size_t n = static_cast<size_t>(numel(shape));
        DeviceBuffer buf(q_, std::max<size_t>(n * dtype_size(dst), 1));
        std::vector<uint16_t> h16;
        std::vector<float> h32;
        const void* host = data;
        if (src != dst) {
            const auto* s16 = static_cast<const uint16_t*>(data);
            if (dst == DType::F16) {
                h16.resize(n);
                if (src == DType::BF16) {
                    if (const size_t overflow = count_f16_overflow(s16, n); overflow > 0) {
                        log::warn("weight '", name, "': ", overflow, " bf16 values exceed the f16 range and become inf");
                    }
                    convert_bf16_to_f16(s16, h16.data(), n);
                } else if (src == DType::F32) {
                    convert_f32_to_f16(static_cast<const float*>(data), h16.data(), n);
                } else {
                    fail("sycl: weight '", name, "' has dtype ", dtype_name(src), "; supported: f32, f16, bf16");
                }
                host = h16.data();
            } else {
                h32.resize(n);
                if (src == DType::BF16) {
                    convert_bf16_to_f32(s16, h32.data(), n);
                } else if (src == DType::F16) {
                    convert_f16_to_f32(s16, h32.data(), n);
                } else {
                    fail("sycl: weight '", name, "' has dtype ", dtype_name(src), "; supported: f32, f16, bf16");
                }
                host = h32.data();
            }
        }
        // In pieces: a single 1.6 GB copy from pageable host memory lost the device.
        constexpr size_t kPiece = size_t{256} << 20;
        const size_t total = n * dtype_size(dst);
        for (size_t off = 0; off < total; off += kPiece)
            q_.memcpy(buf.get() + off, static_cast<const char*>(host) + off, std::min(kPiece, total - off));
        q_.wait_and_throw();
        return buf;
    }

    // An FP8 or NVFP4 checkpoint's weight, decoded on the way up: its values in `dst` (f16 or f32), a piece of rows
    // at a time.
    DeviceBuffer upload_decoded(const TensorView& view, DType dst) {
        const int64_t rows = quant::matrix_rows(view.shape);
        const int64_t cols = view.shape.back();
        const size_t width = static_cast<size_t>(cols) * dtype_size(dst);
        DeviceBuffer buf(q_, std::max<size_t>(static_cast<size_t>(rows) * width, 1));
        const int64_t piece = std::max<int64_t>(1, (int64_t{64} << 20) / cols);
        std::vector<float> values(static_cast<size_t>(std::min(rows, piece) * cols));
        std::vector<uint16_t> halves(dst == DType::F16 ? values.size() : 0);
        for (int64_t first = 0; first < rows; first += piece) {
            const int64_t count = std::min(piece, rows - first);
            const size_t n = static_cast<size_t>(count * cols);
            quant::read_rows(view, first, count, values.data());
            if (dst == DType::F16) convert_f32_to_f16(values.data(), halves.data(), n);
            const void* host = dst == DType::F16 ? static_cast<const void*>(halves.data()) : values.data();
            q_.memcpy(buf.get() + static_cast<size_t>(first) * width, host, static_cast<size_t>(count) * width).wait();
        }
        q_.wait_and_throw();
        return buf;
    }

    void upload_leaves(const WeightStore& weights) {
        const auto& nodes = graph_.nodes();
        leaf_ptr_.assign(nodes.size(), nullptr);
        leaf_quant_.assign(nodes.size(), sycl_be::QuantWeight{});
        // Weights are the session's (a weight two programs read in one device dtype is uploaded once); constants the
        // program's.
        size_t uploaded = 0;
        size_t bytes = 0;
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node& n = nodes[i];
            if (n.kind == OpKind::Weight && packed_only_[i] != 0) continue;  // upload_geglu
            if (n.kind == OpKind::Weight) {
                const std::string& name = std::get<graph::WeightAttrs>(n.attrs).name;
                const auto key = std::make_pair(name, dtype_[i][0]);
                if (const auto it = shared_.weights.find(key); it != shared_.weights.end()) {
                    leaf_ptr_[i] = it->second.ptr;
                    leaf_quant_[i] = it->second.quant;
                    continue;
                }
                const TensorView& view = weights.get(name);
                XS_CHECK(view.shape == n.outputs[0].shape, "weight '", name, "' has shape ", dims_to_string(view.shape),
                         " but the graph was built for ", dims_to_string(n.outputs[0].shape));
                const size_t before = shared_.weight_buffers.size();
                if (is_quantized(view.dtype)) {
                    upload_quantized(i, view);
                } else if (view.dtype == DType::Block && !quant_.block_float) {
                    upload_block(i, name, view);
                } else if (view.dtype == DType::Block) {  // the values ggml's dequantization gives, as floats
                    std::vector<float> values(static_cast<size_t>(view.numel()));
                    quant::read_rows(view, 0, quant::matrix_rows(view.shape), values.data());
                    shared_.weight_buffers.push_back(upload(name, values.data(), DType::F32, view.shape, dtype_[i][0]));
                    leaf_ptr_[i] = shared_.weight_buffers.back().get();
                } else {
                    shared_.weight_buffers.push_back(
                        is_float_codes(view.dtype) ? upload_decoded(view, dtype_[i][0])
                                                : upload(name, view.data, view.dtype, view.shape, dtype_[i][0]));
                    leaf_ptr_[i] = shared_.weight_buffers.back().get();
                }
                shared_.weights[key] = SharedLeaf{leaf_ptr_[i], leaf_quant_[i]};
                ++uploaded;
                for (size_t b = before; b < shared_.weight_buffers.size(); ++b)
                    bytes += shared_.weight_buffers[b].bytes();
            } else if (n.kind == OpKind::Constant) {
                const HostTensor& value = std::get<graph::ConstantAttrs>(n.attrs).value;
                leaves_.push_back(upload(n.label, value.raw(), value.dtype(), value.shape(), dtype_[i][0]));
                leaf_ptr_[i] = leaves_.back().get();
            }
        }
        upload_geglu(weights, uploaded, bytes);
        upload_packed(weights, uploaded, bytes);
        upload_conv_xmx(weights, uploaded, bytes);
        if (uploaded > 0) log::info("sycl: ", uploaded, " weights, ", bytes >> 20, " MiB on ",
                  q_.get_device().get_info<sycl::info::device::name>());
    }

    // A weight in f16 on the device, whatever its stored form (a GGUF block format or float codes decoded first).
    DeviceBuffer upload_f16(const std::string& name, const TensorView& view) {
        if (view.dtype == DType::Block) {
            std::vector<float> values(static_cast<size_t>(view.numel()));
            quant::read_rows(view, 0, quant::matrix_rows(view.shape), values.data());
            return upload(name, values.data(), DType::F32, view.shape, DType::F16);
        }
        if (is_float_codes(view.dtype)) return upload_decoded(view, DType::F16);
        return upload(name, view.data, view.dtype, view.shape, DType::F16);
    }

    // A packed GEMM's weights (plan_packed) in one buffer the session shares: each uploaded in f16 and packed on the
    // device, a group at a time (the unpacked copies go once it is).
    void upload_packed(const WeightStore& weights, size_t& uploaded, size_t& bytes) {
        for (PackedGroup& g : pk_groups_) {
            if (g.parts.empty()) continue;
            std::string key_name = "packed";
            std::vector<int64_t> ns;
            for (const PackedMember& p : g.parts) {
                key_name += ":" + std::get<graph::WeightAttrs>(graph_.node(p.weight).attrs).name;
                ns.push_back(p.n);
            }
            if (g.kind != PackedKind::Packed) key_name = "few" + key_name;
            const auto key = std::make_pair(key_name, DType::F16);
            if (const auto it = shared_.weights.find(key); it != shared_.weights.end()) {
                g.weights = it->second.ptr;
                if (g.kind != PackedKind::Packed) {
                    int64_t n = 0;
                    for (const int64_t v : ns) n += v;
                    g.few = sycl_be::few_gemm_layout(n, g.k, 1);
                }
                continue;
            }
            std::vector<DeviceBuffer> unpacked;
            std::vector<const half*> ws;
            for (const PackedMember& p : g.parts) {
                const std::string& name = std::get<graph::WeightAttrs>(graph_.node(p.weight).attrs).name;
                const TensorView& view = weights.get(name);
                XS_CHECK(view.shape == graph_.type(p.weight).shape, "weight '", name, "' has shape ",
                         dims_to_string(view.shape), " but the graph was built for ",
                         dims_to_string(graph_.type(p.weight).shape));
                unpacked.push_back(upload_f16(name, view));
                ws.push_back(reinterpret_cast<const half*>(unpacked.back().get()));
            }
            if (g.kind == PackedKind::Packed) {
                shared_.weight_buffers.emplace_back(q_, sycl_be::packed_gemm_bytes(ns, g.k));
                sycl_be::packed_gemm_pack(q_, ws, ns, g.k, shared_.weight_buffers.back().get());
            } else {
                int64_t n = 0;
                for (const int64_t v : ns) n += v;
                g.few = sycl_be::few_gemm_layout(n, g.k, 1);
                shared_.weight_buffers.emplace_back(q_, sycl_be::few_gemm_bytes(g.few));
                sycl_be::few_gemm_pack(q_, ws, ns, g.k, g.few, shared_.weight_buffers.back().get());
            }
            q_.wait_and_throw();
            g.weights = shared_.weight_buffers.back().get();
            shared_.weights[key] = SharedLeaf{g.weights, {}};
            uploaded += g.parts.size();
            bytes += shared_.weight_buffers.back().bytes();
        }
    }

    // The weights of the convolutions conv_xmx runs (plan_conv_xmx), packed once into a buffer the session shares (by
    // name: a decoder's stages share them).
    void upload_conv_xmx(const WeightStore& weights, size_t& uploaded, size_t& bytes) {
        const auto& nodes = graph_.nodes();
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (conv_xmx_[i] == 0) continue;
            const Value wv = nodes[i].inputs[1];
            const std::string& name = std::get<graph::WeightAttrs>(graph_.node(wv).attrs).name;
            const bool is_1d = conv_xmx_[i] == 2;
            const auto key = std::make_pair((is_1d ? "conv1d-xmx:" : "conv-xmx:") + name, DType::F16);
            if (const auto it = shared_.weights.find(key); it != shared_.weights.end()) {
                conv_w_[i] = it->second.ptr;
                continue;
            }
            const Dims& ws = graph_.type(wv).shape;
            const TensorView& view = weights.get(name);
            XS_CHECK(view.shape == ws, "weight '", name, "' has shape ", dims_to_string(view.shape),
                     " but the graph was built for ", dims_to_string(ws));
            const DeviceBuffer plain = upload_f16(name, view);
            if (is_1d) {
                const int kw = static_cast<int>(ws[3]);
                shared_.weight_buffers.emplace_back(q_, sycl_be::conv1d_xmx_packed_bytes(ws[0], ws[1], kw));
                sycl_be::conv1d_xmx_pack(q_, reinterpret_cast<const half*>(plain.get()),
                                         shared_.weight_buffers.back().get(), ws[0], ws[1], kw);
            } else {
                const int k = static_cast<int>(ws[2]);
                shared_.weight_buffers.emplace_back(q_, sycl_be::conv_xmx_packed_bytes(ws[0], ws[1], k));
                sycl_be::conv_xmx_pack(q_, reinterpret_cast<const half*>(plain.get()),
                                       shared_.weight_buffers.back().get(), ws[0], ws[1], k);
            }
            q_.wait_and_throw();
            conv_w_[i] = shared_.weight_buffers.back().get();
            shared_.weights[key] = SharedLeaf{conv_w_[i], {}};
            uploaded += 1;
            bytes += shared_.weight_buffers.back().bytes();
        }
    }

    // A GeGLU pair's weights (plan_geglu), packed into one buffer the session shares: each uploaded in f16 and
    // packed on the device, one pair at a time (the unpacked copies go once it is).
    void upload_geglu(const WeightStore& weights, size_t& uploaded, size_t& bytes) {
        const auto& nodes = graph_.nodes();
        geglu_w_.assign(nodes.size(), nullptr);
        geglu_few_.assign(nodes.size(), sycl_be::FewLayout{});
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (geglu_[i] == 0) continue;
            const Dims& wshape = graph_.type(reads_[i][1]).shape;
            if (geglu_[i] == 2) geglu_few_[i] = sycl_be::few_gemm_layout(2 * wshape[0], wshape[1], 2);
            const auto name = [&](size_t k) {
                return std::get<graph::WeightAttrs>(graph_.node(reads_[i][k]).attrs).name;
            };
            const std::string kind = geglu_[i] == 2 ? "few-geglu:" : "geglu:";
            const auto key = std::make_pair(kind + name(1) + "|" + name(2), DType::F16);
            if (const auto it = shared_.weights.find(key); it != shared_.weights.end()) {
                geglu_w_[i] = it->second.ptr;
                continue;
            }
            const Dims& ws = graph_.type(reads_[i][1]).shape;
            const auto unpacked = [&](size_t k) {
                const TensorView& view = weights.get(name(k));
                XS_CHECK(view.shape == ws, "weight '", name(k), "' has shape ", dims_to_string(view.shape),
                         " but the graph was built for ", dims_to_string(ws));
                return upload(name(k), view.data, view.dtype, view.shape, DType::F16);
            };
            const DeviceBuffer gate = unpacked(1);
            const DeviceBuffer up = unpacked(2);
            const auto* gp = reinterpret_cast<const half*>(gate.get());
            const auto* upp = reinterpret_cast<const half*>(up.get());
            if (geglu_[i] == 2) {
                shared_.weight_buffers.emplace_back(q_, sycl_be::few_gemm_bytes(geglu_few_[i]));
                sycl_be::few_gemm_pack_geglu(q_, gp, upp, ws[0], ws[1], geglu_few_[i],
                                             shared_.weight_buffers.back().get());
            } else {
                shared_.weight_buffers.emplace_back(q_, sycl_be::geglu_packed_bytes(ws[0], ws[1]));
                sycl_be::geglu_pack(q_, gp, upp, shared_.weight_buffers.back().get(), ws[0], ws[1]);
            }
            q_.wait_and_throw();
            geglu_w_[i] = shared_.weight_buffers.back().get();
            shared_.weights[key] = SharedLeaf{geglu_w_[i], {}};
            uploaded += 2;
            bytes += shared_.weight_buffers.back().bytes();
        }
    }

    StateBuffers make_state(size_t bytes) {
        StateBuffers s;
        s.bytes = bytes;
        s.buf[0] = DeviceBuffer(q_, bytes);
        s.buf[1] = DeviceBuffer(q_, bytes);
        return s;
    }

    // Room for a step that brings the slots to `tokens` tokens. A slot grows by doubling; one that keeps only its
    // sliding window (keeps_window) instead moves the window before the step to the front of its buffers, in place
    // when they hold it and the step (as kv_capacity sized them for the steps reserved: memory stays as billed), else
    // into buffers kWindowSlack rows larger than they need, so it moves again only that many tokens later.
    void ensure_kv_capacity(int64_t tokens) {
        for (size_t j = 0; j < kv_slot_.size(); ++j) {
            if (!kv_written_[j]) continue;
            SharedKv& s = shared_.kv[kv_slot_[j]];
            KvBuffers& b = s.buf;
            if (tokens - s.base <= b.capacity) continue;
            const int64_t window = keeps_window(s) ? s.spec.sliding_window : 0;
            const int64_t base = window > 0 ? std::max(s.base, s.len - window) : 0;
            if (window > 0 && tokens - base <= b.capacity) {
                slide_window(s, base);
                continue;
            }
            const int64_t cap = std::min(max_context_, window > 0 ? tokens - base + kWindowSlack
                                                                  : std::max({tokens, 2 * b.capacity, int64_t{1024}}));
            const KvTokenBytes bytes = kv_token_bytes(b);
            const int64_t len = s.len - base;  // tokens kept
            const auto grow = [&](DeviceBuffer& buf, int64_t per_token) {
                DeviceBuffer bigger(q_, static_cast<size_t>(cap * per_token));
                if (len > 0 && per_token > 0) {
                    q_.memcpy(bigger.get(), static_cast<const char*>(buf.get()) + (base - s.base) * per_token,
                              static_cast<size_t>(len * per_token));
                }
                return bigger;
            };
            DeviceBuffer k = grow(b.k, bytes.k);
            DeviceBuffer v = grow(b.v, bytes.v);
            DeviceBuffer ks = grow(b.k_scale, bytes.k_scale);
            DeviceBuffer vs = grow(b.v_scale, bytes.v_scale);
            q_.wait();
            b.k = std::move(k);
            b.v = std::move(v);
            b.k_scale = std::move(ks);
            b.v_scale = std::move(vs);
            b.group_keys = DeviceBuffer();  // freed first; its keys are made again at the next step
            b.group_keys = DeviceBuffer(q_, static_cast<size_t>(group_key_bytes(j, s, cap)));
            b.capacity = cap;
            s.base = base;
            s.keyed = 0;
        }
    }

    // Moves a windowed slot's rows from token `base` on (base > s.base) to the front of its own buffers, in pieces no
    // longer than the distance they move, so that no piece overlaps where it lands (the queue runs them in order).
    void slide_window(SharedKv& s, int64_t base) {
        const int64_t shift = base - s.base, rows = s.len - base;
        for_each_stream(s.buf, [&](const DeviceBuffer& buf, int64_t per_token) {
            char* data = buf.get();
            for (int64_t r = 0; r < rows; r += shift) {
                const int64_t n = std::min(shift, rows - r);
                q_.memcpy(data + r * per_token, data + (shift + r) * per_token, static_cast<size_t>(n * per_token));
            }
        });
        s.base = base;
        s.keyed = 0;
    }

    Dims resolve(const Dims& dims, const Step& step) const {
        Dims out = dims;
        for (int64_t& d : out) {
            if (d == kT) d = step.tokens;
            if (d == kL) d = step.kv_len;
        }
        return out;
    }

    // Validates `inputs` against the graph inputs and returns the step's T and L.
    Step check_inputs(const TensorMap& inputs) const {
        const std::vector<Value> graph_inputs = graph_.inputs();
        for (const auto& [name, tensor] : inputs) {
            const bool known = std::any_of(graph_inputs.begin(), graph_inputs.end(),
                                           [&](const Value& v) { return input_name(v) == name; });
            if (!known) fail("input '", name, "' is not an input of this graph");
        }
        Step step;
        bool have_tokens = false;
        for (const Value& v : graph_inputs) {
            const std::string& name = input_name(v);
            const auto it = inputs.find(name);
            if (it == inputs.end()) fail("graph input '", name, "' is missing");
            const graph::TensorType& type = graph_.type(v);
            const HostTensor& t = it->second;
            if (t.dtype() != type.dtype) {
                fail("input '", name, "' has dtype ", dtype_name(t.dtype()), "; the graph expects ",
                     dtype_name(type.dtype));
            }
            if (t.rank() != type.shape.size()) {
                fail("input '", name, "' has shape ", dims_to_string(t.shape()), "; the graph expects ",
                     graph::shape_to_string(type.shape));
            }
            for (size_t d = 0; d < type.shape.size(); ++d) {
                if (type.shape[d] != kT) continue;
                if (have_tokens && t.dim(d) != step.tokens) {
                    fail("input '", name, "' has T = ", t.dim(d), " but another input has T = ", step.tokens);
                }
                step.tokens = t.dim(d);
                have_tokens = true;
            }
        }
        if (have_tokens && step.tokens < graph_.min_tokens()) {
            fail("a run of ", step.tokens, " tokens; this program takes at least ", graph_.min_tokens());
        }
        // A program writing KV extends its written slots by T; one only reading KV sees their length.
        step.kv_len = writes_kv_ ? cached() + step.tokens : (reads_kv_ ? shared_.kv[kv_slot_[0]].len : cached() + step.tokens);
        for (const Value& v : graph_inputs) {
            const HostTensor& t = inputs.at(input_name(v));
            if (t.shape() != resolve(graph_.type(v).shape, step)) {
                fail("input '", input_name(v), "' has shape ", dims_to_string(t.shape()), "; the graph expects ",
                     graph::shape_to_string(graph_.type(v).shape), " (T=", step.tokens, ", L=", step.kv_len, ")");
            }
        }
        // A candidates' draw reads the logit of the token it leaves out: check it here, where it is host data.
        for (const Node& n : graph_.nodes()) {
            if (n.kind != OpKind::Candidates || graph_.node(n.inputs[1]).kind != OpKind::Input) continue;
            const HostTensor& draws = inputs.at(input_name(n.inputs[1]));
            const int64_t width = graph_.type(n.inputs[0]).shape[1];
            for (int64_t r = 0; r < draws.dim(0); ++r) {
                const float x = draws.data<float>()[r * 4 + 3];
                const bool token = x >= -1.0f && x < static_cast<float>(width);
                if (!token || x != static_cast<float>(static_cast<int64_t>(x))) {
                    fail("input '", input_name(n.inputs[1]), "': row ", r, " leaves out token ", x, " of ", width);
                }
            }
        }
        // Gather ids index device memory: check them here, where they are host data.
        for (const Node& n : graph_.nodes()) {
            if (n.kind != OpKind::Gather || graph_.node(n.inputs[1]).kind != OpKind::Input) continue;
            const HostTensor& ids = inputs.at(input_name(n.inputs[1]));
            const int64_t rows = resolve(graph_.type(n.inputs[0]).shape, step)[0];  // a computed table may be T rows
            for (int64_t i = 0; i < ids.numel(); ++i) {
                const int64_t id = ids.dtype() == DType::I32 ? ids.data<int32_t>()[i] : ids.data<int64_t>()[i];
                if (id < 0 || id >= rows) {
                    fail("input '", input_name(n.inputs[1]), "': id ", id, " at index ", i, " is outside the table of ",
                         rows, " rows");
                }
            }
        }
        return step;
    }

    const Plan& plan_for(const Step& step) {
        const std::tuple<int64_t, int64_t, bool> key{step.tokens, l_dependent_ ? step.kv_len : 0, step.segmented};
        if (const auto it = plans_.find(key); it != plans_.end()) return it->second;
        if (plans_.size() >= 64) plans_.clear();
        return plans_.emplace(key, build_plan(step)).first->second;
    }

    // Whether the step launches node i: not a name for other memory, and wanted by the outputs asked for.
    bool launches(size_t i, const Plan& p, const std::vector<char>* live) const {
        if (p.alias[i] != 0 || p.skip[i] != 0 || graph_.nodes()[i].kind == OpKind::Input) return false;
        if (live != nullptr && (*live)[i] == kHeadMatMul && head_runs(i, p)) return false;  // the TopK's two stages
        if (norm_at_[i] >= 0) return false;  // written with the gated write it reads (plan_gated_residual)
        // a GLU's other matmul and its Mul, where its lead matmul writes the product (plan_glu)
        const int32_t mul = glu_of_.empty()     ? -1
                            : glu_of_[i] >= 0   ? glu_of_[i]
                            : glu_lead_[i] >= 0 ? static_cast<int32_t>(i)
                                                : -1;
        if (mul >= 0 && glu_lead_[static_cast<size_t>(mul)] != static_cast<int32_t>(i) &&
            glu_run(static_cast<size_t>(mul), p) != sycl_be::GluPath::None)
            return false;
        return live == nullptr || (*live)[i] != 0;
    }

    Plan build_plan(const Step& step) const {
        const auto& nodes = graph_.nodes();
        const size_t count = nodes.size();
        Plan p;
        p.shapes.resize(count);
        p.locs.resize(count);
        p.alias.assign(count, 0);
        p.in_place.assign(count, 0);
        // A Gated DeltaNet layer's short step in one launch at its gated norm's Mul (plan_gdn_core): its conv and
        // recurrence do not launch, and the conv's input rows and the raw gates are read there.
        p.skip.assign(count, 0);
        std::vector<std::vector<Value>> core_reads(count);
        for (const GdnPlan& g : gdns_) {
            if (!core_runs(g, step)) continue;
            p.skip[static_cast<size_t>(g.conv)] = 1;
            p.skip[static_cast<size_t>(g.delta)] = 1;
            if (g.ab_x.node >= 0) {  // a and b made in the core
                p.skip[static_cast<size_t>(g.a.node)] = 1;
                p.skip[static_cast<size_t>(g.b.node)] = 1;
                core_reads[static_cast<size_t>(g.mul)] = {nodes[static_cast<size_t>(g.conv)].inputs[0], g.ab_x};
            } else {
                core_reads[static_cast<size_t>(g.mul)] = {nodes[static_cast<size_t>(g.conv)].inputs[0], g.a, g.b};
            }
        }
        // A profiled step of a few tokens runs its ops again once it is done (profile_kinds): no value's memory is
        // given to another, and nothing is computed in place.
        const bool keep_values = profiling_ && step.tokens <= kFewTokens;
        // For residual GEMMs (mm_add_): the last reader of each value, and whether a view (reshape, slice) reads it
        // (then its memory may be read later under another name).
        std::vector<std::vector<size_t>> last_reader(count);
        std::vector<std::vector<uint8_t>> viewed(count);
        for (size_t i = 0; i < count; ++i) {
            last_reader[i].assign(nodes[i].outputs.size(), 0);
            viewed[i].assign(nodes[i].outputs.size(), 0);
        }
        for (size_t i = 0; i < count; ++i) {
            for (const Value& in : reads_[i]) {
                auto& last = last_reader[static_cast<size_t>(in.node)][static_cast<size_t>(in.index)];
                last = std::max(last, i);
                if (nodes[i].kind == OpKind::Reshape || nodes[i].kind == OpKind::Slice)
                    viewed[static_cast<size_t>(in.node)][static_cast<size_t>(in.index)] = 1;
            }
        }
        std::vector<uint8_t> graph_output(count, 0);
        for (const auto& o : graph_.outputs())
            graph_output[static_cast<size_t>(o.value.node)] = 1;
        std::vector<size_t> block_size;
        std::vector<size_t> block_def;
        std::vector<size_t> block_last;
        std::vector<std::vector<int>> block_of(count);  // arena block behind each value, -1 for none
        for (size_t i = 0; i < count; ++i) {
            const Node& n = nodes[i];
            const size_t outs = n.outputs.size();
            p.shapes[i].resize(outs);
            p.locs[i].resize(outs);
            block_of[i].assign(outs, -1);
            for (size_t j = 0; j < outs; ++j) {
                // KvCache outputs keep a symbolic L unless the plan is per L (see l_dependent_).
                p.shapes[i][j] = (n.kind == OpKind::KvCache || n.kind == OpKind::KvRead) && !l_dependent_
                                     ? resolve(n.outputs[j].shape, Step{step.tokens, kL})
                                                                            : resolve(n.outputs[j].shape, step);
            }
            const auto new_block = [&](size_t j) {
                const size_t bytes = static_cast<size_t>(numel(p.shapes[i][j])) * dtype_size(dtype_[i][j]);
                block_of[i][j] = static_cast<int>(block_size.size());
                p.locs[i][j] = Loc{Store::Arena, block_of[i][j], 0};
                block_size.push_back(align_up(std::max<size_t>(bytes, 1)));
                // Inputs are all uploaded before the first op runs: live from the start; a MatMul run in a
                // sibling's launch, from the sibling.
                const int32_t pk_lead = pk_of_[i] >= 0 ? pk_groups_[static_cast<size_t>(pk_of_[i])].lead : -1;
                block_def.push_back(n.kind == OpKind::Input ? 0
                                    : glu_lead_[i] >= 0  ? static_cast<size_t>(glu_lead_[i])
                                    : mm_leader_[i] >= 0 ? static_cast<size_t>(mm_leader_[i])
                                    : gated_lead_[i] >= 0 ? static_cast<size_t>(gated_lead_[i])
                                    : norm_at_[i] >= 0   ? static_cast<size_t>(norm_at_[i])
                                    : pk_lead >= 0       ? static_cast<size_t>(pk_lead)
                                                         : i);
                block_last.push_back(i);
            };
            const auto alias_input = [&](int64_t extra_bytes) {
                const Value& in = n.inputs[0];
                p.locs[i][0] = p.locs[static_cast<size_t>(in.node)][static_cast<size_t>(in.index)];
                p.locs[i][0].offset += extra_bytes;
                block_of[i][0] = block_of[static_cast<size_t>(in.node)][static_cast<size_t>(in.index)];
                p.alias[i] = 1;
            };
            if (fused_[i] == Fused::Skip) {
                p.alias[i] = 1;  // runs inside its consumer; no memory of its own
                continue;
            }
            if (mm_add_[i] >= 0) {  // in the residual's memory when this is its last reader and it owns that memory
                const Value& a = reads_[i][0];
                const auto an = static_cast<size_t>(a.node);
                const auto ai = static_cast<size_t>(a.index);
                const OpKind ak = nodes[an].kind;
                const bool own = p.alias[an] == 0 && p.locs[an][ai].store == Store::Arena && ak != OpKind::Input &&
                                 block_of[an][ai] >= 0;
                if (own && !keep_values && graph_output[an] == 0 && viewed[an][ai] == 0 && last_reader[an][ai] == i &&
                    dtype_[an][ai] == DType::F32 && dtype_[i][0] == DType::F32 && p.shapes[an][ai] == p.shapes[i][0]) {
                    p.locs[i][0] = p.locs[an][ai];
                    block_of[i][0] = block_of[an][ai];
                    p.in_place[i] = 1;
                } else {
                    new_block(0);
                }
                for (const Value& in : reads_[i]) {
                    const int b = block_of[static_cast<size_t>(in.node)][static_cast<size_t>(in.index)];
                    if (b >= 0) block_last[static_cast<size_t>(b)] = std::max(block_last[static_cast<size_t>(b)], i);
                }
                continue;
            }
            switch (n.kind) {
                case OpKind::Weight:
                case OpKind::Constant:
                    p.locs[i][0] = Loc{Store::Leaf, static_cast<int32_t>(i), 0};
                    p.alias[i] = 1;
                    break;
                case OpKind::Reshape:
                    alias_input(0);
                    break;
                case OpKind::Silu:
                    if (fused_[i] == Fused::Alias) {
                        alias_input(0);
                    } else {
                        new_block(0);
                    }
                    break;
                case OpKind::Slice: {
                    const auto& a = std::get<graph::SliceAttrs>(n.attrs);
                    const Dims& in = p.shapes[static_cast<size_t>(n.inputs[0].node)][static_cast<size_t>(n.inputs[0].index)];
                    int64_t outer = 1;
                    for (int d = 0; d < a.axis; ++d)
                        outer *= in[static_cast<size_t>(d)];
                    if (outer == 1) {
                        const int64_t dim = in[static_cast<size_t>(a.axis)];
                        const int64_t begin = a.begin < 0 ? a.begin + dim : a.begin;
                        const int64_t inner = numel(in) / dim;
                        alias_input(begin * inner * static_cast<int64_t>(dtype_size(dtype_[i][0])));
                    } else {
                        new_block(0);
                    }
                    break;
                }
                case OpKind::KvCache:
                case OpKind::KvRead: {
                    const int slot = std::get<graph::KvCacheAttrs>(n.attrs).slot;
                    p.locs[i][0] = Loc{Store::KvK, slot, 0};
                    p.locs[i][1] = Loc{Store::KvV, slot, 0};
                    if (n.kind == OpKind::KvRead) p.alias[i] = 1;  // nothing to run: it names the slot's memory
                    break;
                }
                default:
                    for (size_t j = 0; j < outs; ++j)
                        new_block(j);
                    break;
            }
            const std::vector<Value>* lists[] = {&reads_[i], &core_reads[i]};
            for (const std::vector<Value>* list : lists) {
                for (const Value& in : *list) {
                    const int b = block_of[static_cast<size_t>(in.node)][static_cast<size_t>(in.index)];
                    if (b >= 0) block_last[static_cast<size_t>(b)] = std::max(block_last[static_cast<size_t>(b)], i);
                }
            }
        }
        for (const auto& out : graph_.outputs()) {
            const int b = block_of[static_cast<size_t>(out.value.node)][static_cast<size_t>(out.value.index)];
            if (b >= 0) block_last[static_cast<size_t>(b)] = count;
        }
        for (const HeadPlan& h : heads_) {  // a two-stage head's x, which its q8 head reads after a step (settle_heads)
            const int b = block_of[static_cast<size_t>(h.x.node)][static_cast<size_t>(h.x.index)];
            if (b >= 0) block_last[static_cast<size_t>(b)] = count;
        }
        if (keep_values) std::fill(block_last.begin(), block_last.end(), count);
        p.half_normed.assign(count, 0);  // plan_half_normed: where the down launch takes rows past the GEMV's
        for (const HalfNormed& h : half_normed_) {
            const Node& dn = graph_.nodes()[static_cast<size_t>(h.down)];
            const int64_t k = graph_.type(dn.inputs[1]).shape[1];
            const Dims& xs = p.shapes[static_cast<size_t>(dn.inputs[0].node)][static_cast<size_t>(dn.inputs[0].index)];
            if (numel(xs) / k <= sycl_be::kGemvMaxRows ||
                gated_down_group(static_cast<size_t>(h.down), p, false).count == 0)
                continue;
            p.half_normed[static_cast<size_t>(h.norm)] = 1;
            p.half_normed[static_cast<size_t>(h.flat)] = 1;
        }

        // First fit over the blocks live at each node; a block is free again after its last reader.
        std::vector<std::vector<size_t>> starts_at(count), ends_at(count + 1);
        for (size_t b = 0; b < block_size.size(); ++b) {
            starts_at[block_def[b]].push_back(b);
            ends_at[block_last[b]].push_back(b);
        }
        std::vector<size_t> block_offset(block_size.size(), 0);
        std::vector<std::pair<size_t, size_t>> live;  // (offset, size), sorted by offset
        std::vector<size_t> live_block;
        for (size_t i = 0; i < count; ++i) {
            for (const size_t b : starts_at[i]) {
                const size_t size = block_size[b];
                size_t candidate = 0;
                size_t pos = 0;
                for (; pos < live.size(); ++pos) {
                    if (candidate + size <= live[pos].first) break;
                    candidate = std::max(candidate, live[pos].first + live[pos].second);
                }
                live.insert(live.begin() + static_cast<std::ptrdiff_t>(pos), {candidate, size});
                live_block.insert(live_block.begin() + static_cast<std::ptrdiff_t>(pos), b);
                block_offset[b] = candidate;
                p.arena_bytes = std::max(p.arena_bytes, candidate + size);
            }
            for (const size_t b : ends_at[i]) {
                const auto it = std::find(live_block.begin(), live_block.end(), b);
                const auto at = it - live_block.begin();
                live.erase(live.begin() + at);
                live_block.erase(it);
            }
        }
        for (auto& locs : p.locs) {
            for (Loc& l : locs) {
                if (l.store != Store::Arena) continue;
                l.offset += static_cast<int64_t>(block_offset[static_cast<size_t>(l.index)]);
                l.index = 0;
            }
        }
        build_elementwise_programs(p);
        return p;
    }

    char* ptr(const Plan& p, const Value& v) const {
        const Loc& l = p.locs[static_cast<size_t>(v.node)][static_cast<size_t>(v.index)];
        switch (l.store) {
            case Store::Arena:
                return shared_.arena() + l.offset;
            case Store::Leaf:
                return leaf_ptr_[static_cast<size_t>(l.index)] + l.offset;
            case Store::KvK:
                return kv_buffers(l.index).k.get() + l.offset;
            case Store::KvV:
                return kv_buffers(l.index).v.get() + l.offset;
        }
        return nullptr;
    }

    void run_adain(size_t i, const Plan& p) {
        const AdainPlan& ap = adains_[static_cast<size_t>(adain_of_[i])];
        const auto rd = [&](size_t k) { return reinterpret_cast<const float*>(ptr(p, reads_[i][k])); };
        const Dims& out_s = p.shapes[i][0];
        const int64_t width = out_s.back();
        const int64_t rows = numel(out_s) / width;
        auto* out = reinterpret_cast<float*>(ptr(p, Value{static_cast<int32_t>(i), 0}));
        const float* alpha = ap.act_kind == 1 ? rd(3) : nullptr;
        const float* beta = ap.act_kind == 1 ? rd(4) : nullptr;
        sycl_be::instance_norm_adain(q_, rd(0), rd(1), rd(2), alpha, beta, ap.leaky_slope, ap.act_kind, out, rows,
                                     width, ap.eps);
    }

    // Launches node i; with rows_, over one segment's rows (run_segments), its shapes from segment_shapes.
    void launch(size_t i, const Plan& p, const Step& step) {
        if (adain_of_[i] >= 0) return run_adain(i, p);
        if (ew_group_[i] >= 0) return run_elementwise(i, p);
        if (pk_of_[i] >= 0) return run_packed(i, p);
        if (moe_[i] >= 0) return run_moe(i, p);
        const Node& n = graph_.nodes()[i];
        const auto at = [&](const Value& v) { return rows_ != nullptr ? at_rows(p, v) : ptr(p, v); };
        const auto in_ptr = [&](size_t k) { return at(n.inputs[k]); };
        const auto in_f32 = [&](size_t k) { return reinterpret_cast<const float*>(in_ptr(k)); };
        const auto in_shape = [&](size_t k) -> const Dims& {
            const Value& v = n.inputs[k];
            return rows_ != nullptr ? seg_in_[k] : p.shapes[static_cast<size_t>(v.node)][static_cast<size_t>(v.index)];
        };
        const auto in_dt = [&](size_t k) { return dt(n.inputs[k]); };
        char* out_raw = at(Value{static_cast<int32_t>(i), 0});
        auto* out = reinterpret_cast<float*>(out_raw);
        const Dims& out_shape = rows_ != nullptr ? seg_out_ : p.shapes[i][0];
        const int64_t out_n = n.kind == OpKind::KvCache || n.kind == OpKind::KvRead ? 0 : numel(out_shape);  // may keep kL
        using sycl_be::UnaryOp;
        // Kernels that may write f16 (plan_half_values) get the output as float* or half*.
        const auto with_out = [&](auto&& fn) {
            if (dt(Value{static_cast<int32_t>(i), 0}) == DType::F16) {
                fn(reinterpret_cast<half*>(out_raw));
            } else {
                fn(out);
            }
        };
        const auto read_f32 = [&](size_t k) { return reinterpret_cast<const float*>(at(reads_[i][k])); };
        // A value that may be f16 (plan_half_values) as const float* or const half*.
        const auto with_value = [&](const Value& v, auto&& fn) {
            if (dt(v) == DType::F16) {
                fn(reinterpret_cast<const half*>(at(v)));
            } else {
                fn(reinterpret_cast<const float*>(at(v)));
            }
        };
        const auto unary = [&](UnaryOp op, float a = 0.0f, float b = 0.0f) {
            with_out([&](auto* y) { sycl_be::unary(q_, op, in_f32(0), y, out_n, a, b); });
        };
        switch (n.kind) {
            case OpKind::Input:
            case OpKind::Weight:
            case OpKind::Constant:
            case OpKind::Reshape:
            case OpKind::KvRead:  // its outputs are the slot's buffers (build_plan)
                return;
            case OpKind::Gather: {
                const int64_t width = in_shape(0)[1];
                const int64_t count = numel(in_shape(1));
                if (device_quantized(in_dt(0))) {
                    const sycl_be::QuantWeight& t = leaf_quant_[static_cast<size_t>(n.inputs[0].node)];
                    if (in_dt(1) == DType::I32) {
                        sycl_be::gather_quant(q_, t, reinterpret_cast<const int32_t*>(in_ptr(1)), out, count, width);
                    } else {
                        sycl_be::gather_quant(q_, t, reinterpret_cast<const int64_t*>(in_ptr(1)), out, count, width);
                    }
                    return;
                }
                if (in_dt(0) == DType::I32) {
                    const auto* table = reinterpret_cast<const uint32_t*>(in_ptr(0));
                    auto* rows = reinterpret_cast<uint32_t*>(out);
                    if (in_dt(1) == DType::I32) {
                        sycl_be::gather_bits(q_, table, reinterpret_cast<const int32_t*>(in_ptr(1)), rows, count, width);
                    } else {
                        sycl_be::gather_bits(q_, table, reinterpret_cast<const int64_t*>(in_ptr(1)), rows, count, width);
                    }
                    return;
                }
                const bool f16 = in_dt(0) == DType::F16;
                if (in_dt(1) == DType::I32) {
                    const auto* ids = reinterpret_cast<const int32_t*>(in_ptr(1));
                    if (f16) {
                        sycl_be::gather(q_, reinterpret_cast<const half*>(in_ptr(0)), ids, out, count, width);
                    } else {
                        sycl_be::gather(q_, in_f32(0), ids, out, count, width);
                    }
                } else {
                    const auto* ids = reinterpret_cast<const int64_t*>(in_ptr(1));
                    if (f16) {
                        sycl_be::gather(q_, reinterpret_cast<const half*>(in_ptr(0)), ids, out, count, width);
                    } else {
                        sycl_be::gather(q_, in_f32(0), ids, out, count, width);
                    }
                }
                return;
            }
            case OpKind::MatMul: {
                if (gather_dot_[i] != 0) {  // shortlist rescore in one launch (plan_gather_dot)
                    const Value x = reads_[i][0], w = reads_[i][1], ids = reads_[i][2];
                    const Dims& xs = p.shapes[static_cast<size_t>(x.node)][static_cast<size_t>(x.index)];
                    const Dims& is = p.shapes[static_cast<size_t>(ids.node)][static_cast<size_t>(ids.index)];
                    sycl_be::SelectorTable tbl;
                    if (device_quantized(dt(w))) {
                        tbl.quant = leaf_quant_[static_cast<size_t>(w.node)];
                        tbl.dtype = tbl.quant.q4 ? DType::Q4 : DType::Q8;
                    } else {
                        tbl.dtype = dt(w);
                        tbl.data = ptr(p, w);
                    }
                    sycl_be::gather_dot(q_, read_f32(0), tbl, reinterpret_cast<const int32_t*>(ptr(p, ids)), out,
                                        xs[0], is.back(), xs[1]);
                    return;
                }
                const int64_t rows = in_shape(1)[0];
                const int64_t k = in_shape(1)[1];
                const int64_t m = numel(in_shape(0)) / k;
                if (glu_of_[i] >= 0 && glu_run(static_cast<size_t>(glu_of_[i]), p) != sycl_be::GluPath::None) {
                    run_glu(static_cast<size_t>(glu_of_[i]), p);  // the lead of a GLU (plan_glu; launches)
                    return;
                }
                if (mm_leader_[i] >= 0 && mm_parts_run(static_cast<size_t>(mm_leader_[i]), p)) return;  // ran there
                if (gated_lead_[i] >= 0 && gated_down_group(static_cast<size_t>(gated_lead_[i]), p, false).count > 0) {
                    return;  // ran in its gated residual's down launch
                }
                if (const GatedDown g = gated_down_group(i, p); g.count > 0) {  // a gated residual's down and inject
                    if (p.half_normed[static_cast<size_t>(n.inputs[0].node)] != 0) {  // plan_half_normed
                        sycl_be::gated_down(q_, *this, reinterpret_cast<const half*>(in_ptr(0)), g.parts, g.count,
                                            g.dense_ptr(), m, k, quant_.compute_units);
                        return;
                    }
                    sycl_be::gated_down(q_, *this, in_f32(0), g.parts, g.count, g.dense_ptr(), m, k,
                                        quant_.compute_units);
                    return;
                }
                if (mm_parts_run(i, p) && mm_parts_xmx(i, p)) {  // the siblings in one gemv_quant_xmx launch
                    const auto launch_parts = [&]<typename Y>() {
                        sycl_be::QuantPart<Y> parts[sycl_be::kQuantGemvParts];
                        const auto count = static_cast<int>(mm_parts_[i].size());
                        for (int j = 0; j < count; ++j) {
                            const auto mj = static_cast<size_t>(mm_parts_[i][static_cast<size_t>(j)]);
                            const Value wj = graph_.nodes()[mj].inputs[1];
                            parts[j] = {leaf_quant_[static_cast<size_t>(wj.node)],
                                        reinterpret_cast<Y*>(ptr(p, Value{static_cast<int32_t>(mj), 0})),
                                        graph_.type(wj).shape[0]};
                        }
                        void* scratch = get(sycl_be::gemv_quant_xmx_scratch(parts[0].w, count, m, k));
                        with_value(n.inputs[0], [&](const auto* x) {
                            sycl_be::gemv_quant_xmx(q_, x, parts, count, m, k, quant_.xmx(), scratch);
                        });
                    };
                    if (dt(Value{static_cast<int32_t>(i), 0}) == DType::F16) {
                        launch_parts.template operator()<half>();
                    } else {
                        launch_parts.template operator()<float>();
                    }
                    return;
                }
                if (mm_parts_run(i, p) && m > sycl_be::kGemvMaxRows) {  // the siblings in one quant_gemm launch
                    const auto launch_parts = [&]<typename Y>() {
                        sycl_be::QuantPart<Y> parts[sycl_be::kQuantGemvParts];
                        const auto count = static_cast<int>(mm_parts_[i].size());
                        for (int j = 0; j < count; ++j) {
                            const auto mj = static_cast<size_t>(mm_parts_[i][static_cast<size_t>(j)]);
                            const Value wj = graph_.nodes()[mj].inputs[1];
                            parts[j] = {leaf_quant_[static_cast<size_t>(wj.node)],
                                        reinterpret_cast<Y*>(ptr(p, Value{static_cast<int32_t>(mj), 0})),
                                        graph_.type(wj).shape[0]};
                        }
                        with_value(n.inputs[0], [&](const auto* x) {
                            sycl_be::matmul_quant_parts(q_, *this, x, parts, count, m, k, quant_);
                        });
                    };
                    if (dt(Value{static_cast<int32_t>(i), 0}) == DType::F16) {
                        launch_parts.template operator()<half>();
                    } else {
                        launch_parts.template operator()<float>();
                    }
                    return;
                }
                if (mm_parts_run(i, p)) {  // the GEMV's parts (f32)
                    sycl_be::QuantGemvPart parts[sycl_be::kQuantGemvParts];
                    const auto count = static_cast<int>(mm_parts_[i].size());
                    for (int j = 0; j < count; ++j) {
                        const auto mj = static_cast<size_t>(mm_parts_[i][static_cast<size_t>(j)]);
                        const Value wj = graph_.nodes()[mj].inputs[1];
                        parts[j] = {leaf_quant_[static_cast<size_t>(wj.node)],
                                    reinterpret_cast<float*>(ptr(p, Value{static_cast<int32_t>(mj), 0})),
                                    graph_.type(wj).shape[0]};
                    }
                    const float* x = in_f32(0);
                    if (reinterpret_cast<uintptr_t>(x) % 16 != 0) {  // the GEMV loads x in float4s
                        auto* aligned = static_cast<float*>(get(static_cast<size_t>(m * k) * sizeof(float)));
                        q_.memcpy(aligned, x, static_cast<size_t>(m * k) * sizeof(float));
                        x = aligned;
                    }
                    sycl_be::gemv_quant_parts(q_, x, parts, count, m, k);
                    return;
                }
                if (device_quantized(in_dt(1))) {  // plan_half_values: x and y in f16 or f32
                    const sycl_be::QuantWeight& w = leaf_quant_[static_cast<size_t>(n.inputs[1].node)];
                    with_value(n.inputs[0], [&](const auto* x) {
                        with_out([&](auto* y) { sycl_be::matmul_quant(q_, *this, x, w, y, m, rows, k, quant_); });
                    });
                } else if (dt(Value{static_cast<int32_t>(i), 0}) == DType::F16) {  // plan_half_values: y in f16
                    auto* y = reinterpret_cast<half*>(out_raw);
                    const auto* w = reinterpret_cast<const half*>(in_ptr(1));
                    if (in_dt(0) == DType::F16) {
                        sycl_be::matmul_half_y(q_, *this, reinterpret_cast<const half*>(in_ptr(0)), w, y, m, rows, k);
                    } else {
                        sycl_be::matmul_half_y(q_, *this, in_f32(0), w, y, m, rows, k);
                    }
                } else if (in_dt(0) == DType::F16) {  // plan_half_values: x is already f16 (GEMM path)
                    sycl_be::matmul_half_x(q_, reinterpret_cast<const half*>(in_ptr(0)),
                                           reinterpret_cast<const half*>(in_ptr(1)), out, m, rows, k);
                } else if (in_dt(1) == DType::F16) {
                    sycl_be::matmul(q_, *this, in_f32(0), reinterpret_cast<const half*>(in_ptr(1)), out, m, rows, k);
                } else {
                    sycl_be::matmul(q_, *this, in_f32(0), in_f32(1), out, m, rows, k);
                }
                return;
            }
            case OpKind::Add:
            case OpKind::Mul:
            case OpKind::Div: {
                if (selector_of_[i] >= 0) {  // DFlash 2 selector in one launch (plan_dflash_selector)
                    const SelectorPlan& sp = selectors_[static_cast<size_t>(selector_of_[i])];
                    const auto table_of = [&](size_t idx) -> sycl_be::SelectorTable {
                        const Value v = reads_[i][idx];
                        sycl_be::SelectorTable t;
                        t.dtype = dt(v);
                        if (is_quantized(t.dtype)) {
                            t.quant = leaf_quant_[static_cast<size_t>(v.node)];
                        } else {
                            t.data = ptr(p, v);
                        }
                        return t;
                    };
                    sycl_be::dflash_selector(q_, read_f32(0), reinterpret_cast<const int32_t*>(ptr(p, reads_[i][1])),
                                             reinterpret_cast<const int32_t*>(ptr(p, reads_[i][2])), read_f32(3),
                                             table_of(4), table_of(5), out, sp.n, sp.k, sp.r,
                                             attention_.xmx && precision_ != DType::F32);
                    return;
                }
                if (add_norm_[i] >= 0) {  // the sum and its RmsNorm in one pass (plan_add_norm)
                    const auto nm = static_cast<size_t>(add_norm_[i]);
                    const Node& norm = graph_.nodes()[nm];
                    const int64_t width = out_shape.back();
                    const float* a = in_f32(0);
                    const float* b = in_f32(1);
                    const auto* w = reinterpret_cast<const float*>(ptr(p, norm.inputs[1]));
                    char* y = ptr(p, Value{static_cast<int32_t>(nm), 0});
                    XS_CHECK(dt(Value{static_cast<int32_t>(i), 0}) == DType::F32, where(i),
                             ": a residual's sum in f16");
                    const float eps = std::get<graph::NormAttrs>(norm.attrs).eps;
                    if (sycl_be::add_rms_norm_fits(a, b, w, out, y, width)) {
                        if (dtype_[nm][0] == DType::F16) {
                            sycl_be::add_rms_norm(q_, a, b, w, out, reinterpret_cast<half*>(y), out_n / width, width,
                                                  eps);
                        } else {
                            sycl_be::add_rms_norm(q_, a, b, w, out, reinterpret_cast<float*>(y), out_n / width, width,
                                                  eps);
                        }
                        return;
                    }
                    sycl_be::binary_same(q_, sycl_be::BinaryOp::Add, a, b, out, out_n);
                    if (dtype_[nm][0] == DType::F16) {
                        sycl_be::rms_norm(q_, out, w, nullptr, reinterpret_cast<half*>(y), out_n / width, width, eps);
                    } else {
                        sycl_be::rms_norm(q_, out, w, nullptr, reinterpret_cast<float*>(y), out_n / width, width, eps);
                    }
                    return;
                }
                if (mm_add_[i] >= 0) {  // out = a + x @ w^T: a GEMM adding into out, which holds a in place or a copy
                    const Value a = reads_[i][0];
                    const Value x = reads_[i][1];
                    const Dims& ws = graph_.type(reads_[i][2]).shape;
                    XS_CHECK(dt(a) == DType::F32 && dt(Value{static_cast<int32_t>(i), 0}) == DType::F32,
                             "sycl: a residual GEMM in f16");
                    const int64_t m = out_n / ws[0];
                    if (p.in_place[i] == 0) q_.memcpy(out, ptr(p, a), static_cast<size_t>(out_n) * sizeof(float));
                    if (device_quantized(dt(reads_[i][2]))) {
                        const sycl_be::QuantWeight& qw = leaf_quant_[static_cast<size_t>(reads_[i][2].node)];
                        with_value(x, [&](const auto* xp) {
                            sycl_be::matmul_quant(q_, *this, xp, qw, out, m, ws[0], ws[1], quant_, true);
                        });
                        return;
                    }
                    const auto* w = reinterpret_cast<const half*>(ptr(p, reads_[i][2]));
                    if (dt(x) == DType::F16) {
                        sycl_be::matmul_accumulate(q_, *this, reinterpret_cast<const half*>(ptr(p, x)), w, out, m, ws[0], ws[1]);
                    } else {
                        sycl_be::matmul_accumulate(q_, *this, reinterpret_cast<const float*>(ptr(p, x)), w, out, m, ws[0], ws[1]);
                    }
                    return;
                }
                if (geglu_[i] != 0) {  // out = gelu_tanh(x @ Wg^T) * (x @ Wu^T), the pair packed (plan_geglu)
                    const Dims& ws = graph_.type(reads_[i][1]).shape;
                    const int64_t m = out_n / ws[0];
                    const half* x = nullptr;
                    if (dt(reads_[i][0]) == DType::F16) {
                        x = reinterpret_cast<const half*>(ptr(p, reads_[i][0]));
                    } else {
                        auto* t = static_cast<half*>(get(static_cast<size_t>(m * ws[1]) * sizeof(half)));
                        sycl_be::to_half(q_, read_f32(0), t, m * ws[1]);
                        x = t;
                    }
                    if (geglu_[i] == 2) {  // a few rows: f16 out, else through scratch
                        if (dt(Value{static_cast<int32_t>(i), 0}) == DType::F16) {
                            sycl_be::few_gemm_geglu(q_, x, m, ws[1], geglu_w_[i], geglu_few_[i], ws[0],
                                                    reinterpret_cast<half*>(out_raw));
                        } else {
                            auto* t = static_cast<half*>(get(static_cast<size_t>(out_n) * sizeof(half)));
                            sycl_be::few_gemm_geglu(q_, x, m, ws[1], geglu_w_[i], geglu_few_[i], ws[0], t);
                            q_.parallel_for(sycl::range<1>(static_cast<size_t>(out_n)),
                                            [=](sycl::id<1> j) { out[j] = static_cast<float>(t[j]); });
                        }
                        return;
                    }
                    with_out([&](auto* y) { sycl_be::geglu_gemm(q_, x, geglu_w_[i], y, m, ws[0], ws[1]); });
                    return;
                }
                if (core_[i] >= 0 && p.skip[static_cast<size_t>(gdns_[static_cast<size_t>(core_[i])].delta)] != 0) {
                    return run_gdn_core(i, p);  // the GDN layer in one launch (plan_gdn_core)
                }
                if (norm_gate_[i] >= 0) {  // rms_norm(x, w) * act(z) in one pass (plan_norm_gate)
                    const int64_t width = out_shape.back();
                    const auto act = static_cast<UnaryOp>(act_mul_[i]);
                    const Node& norm = graph_.nodes()[static_cast<size_t>(norm_gate_[i])];
                    const float eps = std::get<graph::NormAttrs>(norm.attrs).eps;
                    const auto [swap_a, swap_b] = norm_swap_[i];
                    with_out([&](auto* y) {
                        sycl_be::rms_norm_gated(q_, read_f32(0), read_f32(1), read_f32(2), act, y, out_n / width, width,
                                                eps, swap_a, swap_b);
                    });
                    return;
                }
                if (act_mul_[i] >= 0) {
                    const auto act = static_cast<UnaryOp>(act_mul_[i]);
                    with_out([&](auto* y) {
                        if (dt(reads_[i][0]) == DType::F16) {
                            sycl_be::act_mul(q_, act, reinterpret_cast<const half*>(ptr(p, reads_[i][0])),
                                             reinterpret_cast<const half*>(ptr(p, reads_[i][1])), y, out_n);
                        } else {
                            sycl_be::act_mul(q_, act, read_f32(0), read_f32(1), y, out_n);
                        }
                    });
                    return;
                }
                if (norm_bias_[i] >= 0) {
                    const Node& norm = graph_.nodes()[static_cast<size_t>(norm_bias_[i])];
                    const int64_t width = out_shape.back();
                    const bool weighted = norm.inputs.size() == 2;
                    with_out([&](auto* y) {
                        sycl_be::rms_norm(q_, read_f32(0), weighted ? read_f32(1) : nullptr, read_f32(weighted ? 2 : 1), y,
                                          out_n / width, width, std::get<graph::NormAttrs>(norm.attrs).eps);
                    });
                    return;
                }
                const auto op = n.kind == OpKind::Add   ? sycl_be::BinaryOp::Add
                                : n.kind == OpKind::Mul ? sycl_be::BinaryOp::Mul
                                                        : sycl_be::BinaryOp::Div;
                const Dims& a = in_shape(0);
                const Dims& b = in_shape(1);
                if (a == b) {
                    with_out([&](auto* y) { sycl_be::binary_same(q_, op, in_f32(0), in_f32(1), y, out_n); });
                } else if (a == out_shape && is_suffix_broadcast(b, out_shape)) {
                    with_out([&](auto* y) { sycl_be::binary_period(q_, op, in_f32(0), in_f32(1), y, out_n, numel(b)); });
                } else if (op != sycl_be::BinaryOp::Div && b == out_shape && is_suffix_broadcast(a, out_shape)) {
                    // add, mul commute
                    with_out([&](auto* y) { sycl_be::binary_period(q_, op, in_f32(1), in_f32(0), y, out_n, numel(a)); });
                } else if (const int64_t block = broadcast_block(b, out_shape); a == out_shape && block > 0) {
                    with_out([&](auto* y) { sycl_be::binary_block(q_, op, in_f32(0), in_f32(1), y, out_n, block); });
                } else if (const int64_t held = broadcast_block(a, out_shape);
                           op != sycl_be::BinaryOp::Div && b == out_shape && held > 0) {
                    with_out([&](auto* y) { sycl_be::binary_block(q_, op, in_f32(1), in_f32(0), y, out_n, held); });
                } else {
                    XS_CHECK(out_shape.size() <= static_cast<size_t>(sycl_be::kMaxRank), where(i), ": rank ",
                             out_shape.size(), " exceeds ", sycl_be::kMaxRank);
                    sycl_be::Broadcast s;
                    s.rank = static_cast<int>(out_shape.size());
                    const auto strides = [&](const Dims& shape, int64_t* dst) {
                        int64_t stride = 1;
                        for (size_t d = shape.size(); d-- > 0;) {
                            const size_t o = d + (out_shape.size() - shape.size());
                            dst[o] = shape[d] == 1 ? 0 : stride;
                            stride *= shape[d];
                        }
                    };
                    for (size_t d = 0; d < out_shape.size(); ++d)
                        s.out[d] = out_shape[d];
                    strides(a, s.stride_a);
                    strides(b, s.stride_b);
                    with_out([&](auto* y) { sycl_be::binary(q_, op, in_f32(0), in_f32(1), y, out_n, s); });
                }
                return;
            }
            case OpKind::Scale:
                return unary(UnaryOp::Scale, std::get<graph::ScaleAttrs>(n.attrs).factor);
            case OpKind::Tanh:
                return unary(UnaryOp::Tanh);
            case OpKind::GeluTanh:
                return unary(UnaryOp::GeluTanh);
            case OpKind::Gelu:
                return unary(UnaryOp::Gelu);
            case OpKind::Softcap:
                return unary(UnaryOp::Softcap, std::get<graph::SoftcapAttrs>(n.attrs).cap);
            case OpKind::Sigmoid:
                return unary(UnaryOp::Sigmoid);
            case OpKind::Silu:
                return unary(UnaryOp::Silu);
            case OpKind::Softplus:
                return unary(UnaryOp::Softplus);
            case OpKind::LeakyRelu:
                return unary(UnaryOp::LeakyRelu, std::get<graph::ScaleAttrs>(n.attrs).factor);
            case OpKind::SignedSqrt:
                return unary(UnaryOp::SignedSqrt, std::get<graph::NormAttrs>(n.attrs).eps);
            case OpKind::Clamp: {
                const auto& a = std::get<graph::ClampAttrs>(n.attrs);
                return unary(UnaryOp::Clamp, a.lo, a.hi);
            }
            case OpKind::L2Clip: {
                const auto& a = std::get<graph::L2ClipAttrs>(n.attrs);
                const int64_t width = out_shape.back();
                sycl_be::l2_clip(q_, in_f32(0), out, out_n / width, width, a.threshold, a.eps);
                return;
            }
            case OpKind::Snake: {
                const auto axis = static_cast<size_t>(std::get<graph::AxisAttrs>(n.attrs).axis);
                int64_t inner = 1;
                for (size_t d = axis + 1; d < out_shape.size(); ++d) inner *= out_shape[d];
                sycl_be::snake(q_, in_f32(0), in_f32(1), in_f32(2), out, out_n, out_shape[axis], inner);
                return;
            }
            case OpKind::RmsNorm: {
                const auto& a = std::get<graph::NormAttrs>(n.attrs);
                const float* w = n.inputs.size() == 2 ? in_f32(1) : nullptr;
                if (a.axis >= 0 && static_cast<size_t>(a.axis) + 1 < out_shape.size()) {  // each vector along it
                    const int64_t width = out_shape[static_cast<size_t>(a.axis)];
                    int64_t inner = 1;
                    for (size_t d = static_cast<size_t>(a.axis) + 1; d < out_shape.size(); ++d)
                        inner *= out_shape[d];
                    with_out([&](auto* y) {
                        sycl_be::rms_norm_strided(q_, in_f32(0), w, y, out_n / (width * inner), width, inner, a.eps);
                    });
                    return;
                }
                const int64_t width = out_shape.back();
                const int64_t w_rows = w != nullptr ? numel(in_shape(1)) / width : 1;
                const auto norm = [&](auto* y) {
                    sycl_be::rms_norm(q_, in_f32(0), w, static_cast<const float*>(nullptr), y, out_n / width, width,
                                      a.eps, w_rows);
                };
                if (p.half_normed[i] != 0) return norm(reinterpret_cast<half*>(out_raw));  // plan_half_normed
                with_out(norm);
                return;
            }
            case OpKind::Slice: {  // the aliasing case returned earlier: a copy
                const auto& a = std::get<graph::SliceAttrs>(n.attrs);
                const Dims& in = in_shape(0);
                const int64_t dim = in[static_cast<size_t>(a.axis)];
                const int64_t begin = a.begin < 0 ? a.begin + dim : a.begin;
                int64_t outer = 1;
                for (int d = 0; d < a.axis; ++d)
                    outer *= in[static_cast<size_t>(d)];
                const int64_t inner = numel(in) / (outer * dim);
                sycl_be::slice(q_, in_ptr(0), out_raw, dtype_size(in_dt(0)), outer, dim, begin,
                               out_shape[static_cast<size_t>(a.axis)], inner);
                return;
            }
            case OpKind::Transpose: {
                const auto& perm = std::get<graph::TransposeAttrs>(n.attrs).perm;
                const Dims& in = in_shape(0);
                XS_CHECK(in.size() <= static_cast<size_t>(sycl_be::kMaxRank), where(i), ": rank ", in.size(),
                         " exceeds ", sycl_be::kMaxRank);
                std::vector<int64_t> in_strides(in.size(), 1);
                for (size_t d = in.size(); d-- > 1;)
                    in_strides[d - 1] = in_strides[d] * in[d];
                sycl_be::Permute pm;
                pm.rank = static_cast<int>(in.size());
                for (size_t d = 0; d < in.size(); ++d) {
                    pm.out[d] = out_shape[d];
                    pm.stride[d] = in_strides[static_cast<size_t>(perm[d])];
                }
                sycl_be::transpose(q_, in_ptr(0), out_raw, dtype_size(in_dt(0)), out_n, pm);
                return;
            }
            case OpKind::Rope: {
                const Dims& x = in_shape(0);  // [T, H, D] or [T, L, H, D]: T * L rows
                const Dims& pos = in_shape(1);
                const int64_t rows = x.size() == 4 ? x[0] * x[1] : x[0];
                const int64_t heads = x[x.size() - 2], dim = x.back();
                const int64_t sections = pos.size() == x.size() - 1 ? pos.back() : 1;
                const auto& ra = std::get<graph::RopeAttrs>(n.attrs);
                const int64_t rotary = ra.rotary_dim == 0 ? dim : ra.rotary_dim;
                const auto* axes = n.inputs.size() == 4 ? reinterpret_cast<const int32_t*>(in_ptr(3)) : nullptr;
                with_out([&](auto* y) {
                    const auto run = [&](const auto* x) {
                        if (in_dt(1) == DType::I32) {
                            sycl_be::rope(q_, x, reinterpret_cast<const int32_t*>(in_ptr(1)), in_f32(2), y, rows,
                                          heads, dim, rotary, sections, axes, ra.interleaved);
                        } else {
                            sycl_be::rope(q_, x, reinterpret_cast<const int64_t*>(in_ptr(1)), in_f32(2), y, rows,
                                          heads, dim, rotary, sections, axes, ra.interleaved);
                        }
                    };
                    if (in_dt(0) == DType::F16) {  // plan_half_values: x and y in f16
                        if constexpr (std::is_same_v<std::remove_pointer_t<decltype(y)>, half>) {
                            run(reinterpret_cast<const half*>(in_ptr(0)));
                        } else {
                            fail(where(i), ": an f16 x with an f32 y");
                        }
                    } else {
                        run(in_f32(0));
                    }
                });
                return;
            }
            case OpKind::KvCache: {
                const int slot = std::get<graph::KvCacheAttrs>(n.attrs).slot;
                KvBuffers& b = kv_buffers(slot);
                if (seg_kv_ != nullptr && b.dtype == kKvCodes) {
                    const int64_t width = b.row / b.heads;
                    sycl_be::quantize_kv_segments(q_, kv_format_.k, in_f32(0), seg_kv_, false, seg_count_,
                                                  seg_max_tokens_, b.heads, width);
                    sycl_be::quantize_kv_segments(q_, kv_format_.v, in_f32(1), seg_kv_, true, seg_count_,
                                                  seg_max_tokens_, b.heads, width);
                    return;
                }
                if (seg_kv_ != nullptr) {
                    sycl_be::append_kv_segments(q_, in_f32(0), in_f32(1), seg_kv_, seg_count_, seg_max_tokens_, b.row);
                    return;
                }
                const int64_t count = step.tokens * b.row;
                const int64_t held = step.kv_len - step.tokens - kv_base(Value{static_cast<int32_t>(i), 0});
                const size_t offset = static_cast<size_t>(held * b.row);
                if (b.dtype == kKvCodes) {
                    const auto append = [&](bool values) {
                        const auto [codes, scales] = kv_codes_at(b, values, held * b.heads);
                        sycl_be::quantize_kv(q_, values ? kv_format_.v : kv_format_.k, in_f32(values ? 1 : 0), codes,
                                             scales, step.tokens * b.heads, b.row / b.heads);
                    };
                    append(false);
                    append(true);
                } else if (b.dtype == DType::F16) {
                    auto* k = reinterpret_cast<half*>(b.k.get()) + offset;
                    auto* v = reinterpret_cast<half*>(b.v.get()) + offset;
                    sycl_be::to_half(q_, in_f32(0), k, count);
                    sycl_be::to_half(q_, in_f32(1), v, count);
                } else {
                    q_.memcpy(reinterpret_cast<float*>(b.k.get()) + offset, in_f32(0), static_cast<size_t>(count) * 4);
                    q_.memcpy(reinterpret_cast<float*>(b.v.get()) + offset, in_f32(1), static_cast<size_t>(count) * 4);
                }
                return;
            }
            case OpKind::Attention: {
                const auto& a = std::get<graph::AttentionAttrs>(n.attrs);
                const Dims& qs = in_shape(0);
                const Dims& ks = in_shape(1);
                if (a.after_cache) {
                    int64_t cache = ks[0] == kL ? step.kv_len - kv_base(n.inputs[1]) : ks[0];
                    if (a.anchor_only) cache -= step.tokens - 1;
                    attention_after_cache(i, in_f32(0), in_ptr(1), in_ptr(2), in_f32(3), in_f32(4),
                                          n.inputs.size() == 6 ? in_f32(5) : nullptr, qs, cache, out);
                    return;
                }
                const int64_t k_len = [&]() -> int64_t {
                    if (ks[0] != kL || qs.size() == 4) return ks[0];
                    const Node& kn = graph_.node(n.inputs[1]);
                    if (kn.kind == OpKind::KvRead) {
                        const auto slot = static_cast<size_t>(std::get<graph::KvCacheAttrs>(kn.attrs).slot);
                        return shared_.kv[kv_slot_[slot]].len - kv_base(n.inputs[1]);
                    }
                    return step.kv_len - kv_base(n.inputs[1]);
                }();
                sycl_be::AttentionShape s = attention_shape(i, qs, ks, k_len);
                s.groups = nullptr;
                s.reach = nullptr;
                s.rel = nullptr;
                s.sink = nullptr;
                s.key_bias = nullptr;
                if (a.grouped) {
                    s.groups = reinterpret_cast<const int32_t*>(in_ptr(3));
                } else if (a.reaching) {
                    s.reach = reinterpret_cast<const int32_t*>(in_ptr(3));
                } else if (a.rel_extent > 0) {
                    s.rel = in_f32(3);
                    s.rel_extent = a.rel_extent;
                    s.sink = in_f32(4);
                } else if (n.inputs.size() == 4) {
                    s.key_bias = in_f32(3);
                }
                XS_CHECK(s.reach == nullptr || seg_attn_ == nullptr, where(i),
                         ": attention reaching ahead runs over one sequence's step, not segments of several");
                if (seg_attn_ != nullptr) {  // every segment's queries over its sequence's cache (segment_tables)
                    const int64_t step_rows = s.tokens;
                    s.tokens = seg_max_tokens_;
                    s.kv_len = step.kv_len;  // the most keys a segment's cache holds bound the split
                    const auto run = [&]<typename KV>() {
                        sycl_be::attention_segments<KV>(q_, *this, in_f32(0), seg_attn_, seg_count_, step_rows, out, s,
                                                        attention_, kv_format_);
                    };
                    if (in_dt(1) == kKvCodes) {
                        run.template operator()<void>();
                    } else if (in_dt(1) == DType::F16) {
                        run.template operator()<half>();
                    } else {
                        run.template operator()<float>();
                    }
                    return;
                }
                if (in_dt(1) == kKvCodes) {
                    const int slot = std::get<graph::KvCacheAttrs>(graph_.node(n.inputs[1]).attrs).slot;
                    const sycl_be::KvQuantized kv = kv_streams(kv_buffers(slot), 0);
                    if (precision_ == DType::F16) {
                        sycl_be::attention_quantized<half>(q_, *this, shared_.kv_scratch, in_f32(0), kv, out, s,
                                                           attention_);
                    } else {
                        sycl_be::attention_quantized<float>(q_, *this, shared_.kv_scratch, in_f32(0), kv, out, s,
                                                            attention_);
                    }
                } else {
                    // Keys and values in place, in two parts when the concats were fused away (attn_split_).
                    const int split = attn_split_[i];
                    const Value kv_k = split >= 0 ? reads_[i][1] : n.inputs[1];
                    const Value kv_v = split >= 0 ? reads_[i][2] : n.inputs[2];
                    sycl_be::KvSecond second;
                    if (split >= 0) {
                        second.k = ptr(p, reads_[i][static_cast<size_t>(split)]);
                        second.v = ptr(p, reads_[i][static_cast<size_t>(split) + 1]);
                        second.first_len = graph_.type(kv_k).shape[0];
                    }
                    if (dt(Value{static_cast<int32_t>(i), 0}) == DType::F16) {  // plan_half_values: a fused kernel
                        XS_CHECK(in_dt(0) == DType::F16 && dt(kv_k) == DType::F16, where(i),
                                 ": an f16 attention output needs q, k and v in f16");
                        sycl_be::attention_half_out(q_, *this, reinterpret_cast<const half*>(in_ptr(0)),
                                                    reinterpret_cast<const half*>(ptr(p, kv_k)),
                                                    reinterpret_cast<const half*>(ptr(p, kv_v)),
                                                    reinterpret_cast<half*>(out_raw), s, attention_, second);
                        return;
                    }
                    const auto run = [&](const auto* qp) {
                        if (dt(kv_k) == DType::F16) {
                            sycl_be::attention(q_, *this, qp, reinterpret_cast<const half*>(ptr(p, kv_k)),
                                               reinterpret_cast<const half*>(ptr(p, kv_v)), out, s, attention_, second);
                        } else {
                            sycl_be::attention(q_, *this, qp, reinterpret_cast<const float*>(ptr(p, kv_k)),
                                               reinterpret_cast<const float*>(ptr(p, kv_v)), out, s, attention_, second);
                        }
                    };
                    if (in_dt(0) == DType::F16) {
                        run(reinterpret_cast<const half*>(in_ptr(0)));
                    } else {
                        run(in_f32(0));
                    }
                }
                return;
            }
            case OpKind::SparseAttention:
                return sparse_attention(i, in_f32(0), in_f32(3), in_f32(6), in_f32(7),
                                        n.inputs.size() == 10 ? reinterpret_cast<const int32_t*>(in_ptr(9)) : nullptr,
                                        in_shape(0)[0], step, out);
            case OpKind::LayerNorm: {
                const int64_t width = out_shape.back();
                const bool affine = n.inputs.size() == 3;
                const float* w = affine ? read_f32(1) : nullptr;
                const float* b = affine ? read_f32(2) : nullptr;
                const float* shift = norm_shift_[i] != 0 ? read_f32(3) : nullptr;
                with_out([&](auto* y) {  // reads_: x, [w, b] and, with the Add folded in, its row
                    sycl_be::layer_norm(q_, read_f32(0), shift, w, b, y, out_n / width, width,
                                        std::get<graph::NormAttrs>(n.attrs).eps);
                });
                return;
            }
            case OpKind::GroupNorm: {
                const auto& a = std::get<graph::NormAttrs>(n.attrs);
                const int64_t n_b = out_shape[0], c = out_shape[1], spatial = out_shape[2] * out_shape[3];
                sycl_be::group_norm(q_, in_f32(0), in_f32(1), in_f32(2), out, n_b, c, spatial, a.groups, a.eps);
                return;
            }
            case OpKind::BiLstm: {
                const Dims& xs = in_shape(0);
                const int64_t t = xs[0], in_dim = xs[1], hidden = in_shape(2)[1];
                const auto in_f16 = [&](size_t k) { return reinterpret_cast<const half*>(in_ptr(k)); };
                if (dt(n.inputs[1]) == DType::F16) {
                    sycl_be::bilstm(q_, *this, in_f32(0), in_f16(1), in_f16(2), in_f32(3), in_f32(4), in_f16(5),
                                    in_f16(6), in_f32(7), in_f32(8), out, t, in_dim, hidden);
                } else {
                    sycl_be::bilstm(q_, *this, in_f32(0), in_f32(1), in_f32(2), in_f32(3), in_f32(4), in_f32(5),
                                    in_f32(6), in_f32(7), in_f32(8), out, t, in_dim, hidden);
                }
                return;
            }
            case OpKind::Concat: {
                if (mtp_prep_of_[i] >= 0) {  // fused MTP Gather + BufferGather + 2x RmsNorm + Concat
                    const MtpPrepPlan& mp = mtp_preps_[static_cast<size_t>(mtp_prep_of_[i])];
                    const Value emb = reads_[i][0], ids = reads_[i][1], w_e = reads_[i][2], h_at = reads_[i][3],
                                w_h = reads_[i][4];
                    sycl_be::SelectorTable tbl;
                    if (device_quantized(dt(emb))) {
                        tbl.quant = leaf_quant_[static_cast<size_t>(emb.node)];
                        tbl.dtype = tbl.quant.q4 ? DType::Q4 : DType::Q8;
                    } else {
                        tbl.dtype = dt(emb);
                        tbl.data = ptr(p, emb);
                    }
                    const auto& ba = std::get<graph::BufferAttrs>(graph_.nodes()[static_cast<size_t>(mp.bg_node)].attrs);
                    SyclShared::SharedBuffer& buf = shared_.buffer(ba, DType::F32, /*persistent=*/true);
                    const int64_t buf_rows = ba.shape[0];
                    const int64_t rows = out_shape[0];
                    const int64_t width = out_shape[1] / 2;
                    sycl_be::mtp_prep(q_, tbl, reinterpret_cast<const int32_t*>(ptr(p, ids)),
                                      reinterpret_cast<const float*>(ptr(p, w_e)), mp.eps_e,
                                      reinterpret_cast<const float*>(buf.mem.get()), buf_rows,
                                      reinterpret_cast<const int32_t*>(ptr(p, h_at)),
                                      reinterpret_cast<const float*>(ptr(p, w_h)), mp.eps_h, out, rows, width);
                    return;
                }
                const int axis = std::get<graph::AxisAttrs>(n.attrs).axis;
                const size_t esize = dtype_size(dt(Value{static_cast<int32_t>(i), 0}));
                int64_t outer = 1;
                for (int d = 0; d < axis; ++d)
                    outer *= out_shape[static_cast<size_t>(d)];
                const size_t out_row = static_cast<size_t>(out_n / outer) * esize;
                if (n.inputs.size() <= static_cast<size_t>(sycl_be::kConcatParts)) {
                    sycl_be::ConcatParts parts;  // one kernel: a copy per part costs a launch each
                    for (size_t k = 0; k < n.inputs.size(); ++k) {
                        parts.src[parts.count] = in_ptr(k);
                        parts.bytes[parts.count++] = static_cast<size_t>(numel(in_shape(k)) / outer) * esize;
                    }
                    sycl_be::concat(q_, parts, out_raw, outer);
                    return;
                }
                size_t offset = 0;
                for (size_t k = 0; k < n.inputs.size(); ++k) {
                    const size_t row = static_cast<size_t>(numel(in_shape(k)) / outer) * esize;
                    if (outer == 1) {
                        q_.memcpy(out_raw + offset, in_ptr(k), row);
                    } else {
                        q_.ext_oneapi_memcpy2d(out_raw + offset, out_row, in_ptr(k), row, row,
                                               static_cast<size_t>(outer));
                    }
                    offset += row;
                }
                return;
            }
            case OpKind::Softmax: {
                const int64_t width = out_shape.back();
                sycl_be::softmax(q_, in_f32(0), out, out_n / width, width);
                return;
            }
            case OpKind::PrevRow: {
                const int64_t rows = out_shape[0];
                sycl_be::prev_row(q_, in_f32(0), out, rows, rows > 0 ? out_n / rows : 0);
                return;
            }
            case OpKind::Conv2d: {
                const Dims& xs = in_shape(0);
                const Dims& ws = in_shape(1);
                const float* conv_bias = n.inputs.size() == 3 ? in_f32(2) : nullptr;
                if (conv_xmx_[i] == 1) {
                    sycl_be::conv_xmx(q_, in_f32(0), conv_w_[i], conv_bias, out, xs[1], out_shape[2], out_shape[3],
                                      ws[0], static_cast<int>(ws[2]),
                                      std::get<graph::Conv2dAttrs>(n.attrs).upsample == 2);
                    return;
                }
                if (conv_xmx_[i] == 2) {
                    const auto& a = std::get<graph::Conv2dAttrs>(n.attrs);
                    sycl_be::conv1d_xmx(q_, in_f32(0), conv_w_[i], conv_bias, out, xs[1], out_shape[3], ws[0],
                                        static_cast<int>(ws[3]), static_cast<int>(a.dilation_w),
                                        static_cast<int>(a.pad_left), static_cast<int>(a.pad_right));
                    return;
                }
                sycl_be::Conv2dShape s{xs[0], xs[1], xs[2], xs[3], ws[0], ws[2], ws[3], out_shape[2], out_shape[3],
                                       std::get<graph::Conv2dAttrs>(n.attrs)};
                const float* bias = n.inputs.size() == 3 ? in_f32(2) : nullptr;
                if (in_dt(1) == DType::F16) {
                    sycl_be::conv2d(q_, *this, in_f32(0), reinterpret_cast<const half*>(in_ptr(1)), bias, out, s,
                                    conv_band_);
                } else {
                    sycl_be::conv2d(q_, *this, in_f32(0), in_f32(1), bias, out, s, conv_band_);
                }
                return;
            }
            case OpKind::MhcRoute: {
                const auto& a = std::get<graph::MhcRouteAttrs>(n.attrs);
                const auto at = [&](int32_t k) {
                    return reinterpret_cast<float*>(ptr(p, Value{static_cast<int32_t>(i), k}));
                };
                sycl_be::mhc_route(q_, in_f32(0), n.inputs.size() == 2 ? in_f32(1) : nullptr, out, at(1), at(2),
                                   out_n / a.streams, a.streams, a.iterations);
                return;
            }
            case OpKind::StreamMix: {
                const Dims& m = in_shape(0);
                const int64_t p = m[m.size() - 2];
                const int64_t s = m.back();
                const int64_t d = out_shape.back();
                const bool outer = n.inputs.size() == 4;
                sycl_be::stream_mix(q_, in_f32(0), in_f32(1), outer ? in_f32(2) : nullptr, outer ? in_f32(3) : nullptr,
                                    out, out_n / (p * d), p, s, d);
                return;
            }
            case OpKind::GatedStreamRead: {
                const Dims& xs = in_shape(1);
                const int64_t s = xs[xs.size() - 2], d = xs.back();
                const float scale = std::get<graph::GatedStreamAttrs>(n.attrs).scale;
                if (up_mix_[i] >= 0) {  // the up matmul in its launch (plan_gated_residual); reads_: d, up, normed
                    const GatedRead& g = gated_reads_[static_cast<size_t>(up_mix_[i])];
                    const sycl_be::QuantWeight& up = leaf_quant_[static_cast<size_t>(g.up.node)];
                    const int64_t rank = graph_.type(g.up).shape[1];
                    if (p.half_normed[static_cast<size_t>(reads_[i][2].node)] != 0) {  // plan_half_normed
                        sycl_be::gated_up_mix(q_, *this, read_f32(0), g.a, up,
                                              reinterpret_cast<const half*>(ptr(p, reads_[i][2])), out, out_n / d, d,
                                              rank, scale);
                        return;
                    }
                    sycl_be::gated_up_mix(q_, *this, read_f32(0), g.a, up, read_f32(2), out, out_n / d, d, rank, scale);
                    return;
                }
                sycl_be::gated_stream_read(q_, in_f32(0), in_f32(1), out, out_n / d, s, d, scale);
                return;
            }
            case OpKind::GatedStreamWrite: {
                const auto& a = std::get<graph::GatedStreamAttrs>(n.attrs);
                const int64_t s = out_shape[out_shape.size() - 2], d = out_shape.back();
                const int64_t rows = out_n / (s * d);
                if (write_norm_[i] >= 0) {  // and the RmsNorm reading it (plan_gated_residual)
                    const Node& norm = graph_.nodes()[static_cast<size_t>(write_norm_[i])];
                    const Value normed{write_norm_[i], 0};
                    const auto* w = reinterpret_cast<const float*>(ptr(p, norm.inputs[1]));  // a leaf
                    const int64_t w_rows = numel(graph_.type(norm.inputs[1]).shape) / d;
                    const float eps = std::get<graph::NormAttrs>(norm.attrs).eps;
                    char* np = ptr(p, normed);
                    const bool f16 = dt(normed) == DType::F16 || p.half_normed[static_cast<size_t>(normed.node)] != 0;
                    if (sycl_be::gated_write_norm_fits(d, in_f32(0), in_f32(2), w, out, np)) {
                        if (f16) {
                            sycl_be::gated_write_norm(q_, in_f32(0), in_f32(1), in_f32(2), w, out,
                                                      reinterpret_cast<half*>(np), rows, s, d, w_rows, a.scale, a.gain,
                                                      eps);
                        } else {
                            sycl_be::gated_write_norm(q_, in_f32(0), in_f32(1), in_f32(2), w, out,
                                                      reinterpret_cast<float*>(np), rows, s, d, w_rows, a.scale,
                                                      a.gain, eps);
                        }
                        return;
                    }
                    sycl_be::gated_stream_write(q_, in_f32(0), in_f32(1), in_f32(2), out, rows, s, d, a.scale, a.gain);
                    const auto norm_out = [&](auto* y) {
                        sycl_be::rms_norm(q_, out, w, static_cast<const float*>(nullptr), y, rows * s, d, eps, w_rows);
                    };
                    if (f16) {
                        norm_out(reinterpret_cast<half*>(np));
                    } else {
                        norm_out(reinterpret_cast<float*>(np));
                    }
                    return;
                }
                sycl_be::gated_stream_write(q_, in_f32(0), in_f32(1), in_f32(2), out, rows, s, d, a.scale, a.gain);
                return;
            }
            case OpKind::TopK: {
                if (run_head(i, p)) return;  // a q8 head's argmax in two stages
                const int64_t width = in_shape(0).back();
                const int64_t k = std::get<graph::TopKAttrs>(n.attrs).k;
                auto* indices = reinterpret_cast<int32_t*>(ptr(p, Value{static_cast<int32_t>(i), 1}));
                const int64_t rows = numel(in_shape(0)) / width;
                const size_t scratch = sycl_be::topk_scratch(rows, width, k);
                sycl_be::topk(q_, in_f32(0), out, indices, rows, width, k, scratch > 0 ? get(scratch) : nullptr);
                return;
            }
            case OpKind::Sample: {
                const Dims& ls = in_shape(0);
                sycl_be::sample(q_, in_f32(0), in_f32(1), reinterpret_cast<int32_t*>(out_raw), ls[0], ls[1]);
                return;
            }
            case OpKind::Candidates: {
                const Dims& ls = in_shape(0);
                const auto output = [&](int j) { return at(Value{static_cast<int32_t>(i), j}); };
                sycl_be::candidates(q_, in_f32(0), in_f32(1), out, reinterpret_cast<int32_t*>(output(1)),
                                    reinterpret_cast<float*>(output(2)), reinterpret_cast<int32_t*>(output(3)), ls[0],
                                    ls[1], std::get<graph::TopKAttrs>(n.attrs).k,
                                    get(sycl_be::candidates_scratch(ls[0], ls[1])));
                return;
            }
            case OpKind::ReduceSum: {
                if (pair_dot_[i] != 0) {  // pairwise dot product in one launch (plan_pair_dot)
                    const Value a_v = reads_[i][0];
                    const Dims& a = p.shapes[static_cast<size_t>(a_v.node)][static_cast<size_t>(a_v.index)];
                    sycl_be::pair_dot(q_, read_f32(0), read_f32(1), out, a[0], a[1], a[2]);
                    return;
                }
                if (gather_dot_[i] != 0) {  // shortlist rescore in one launch (plan_gather_dot)
                    const Value x = reads_[i][0], w = reads_[i][1], ids = reads_[i][2];
                    const Dims& xs = p.shapes[static_cast<size_t>(x.node)][static_cast<size_t>(x.index)];
                    const Dims& is = p.shapes[static_cast<size_t>(ids.node)][static_cast<size_t>(ids.index)];
                    sycl_be::SelectorTable tbl;
                    if (device_quantized(dt(w))) {
                        tbl.quant = leaf_quant_[static_cast<size_t>(w.node)];
                        tbl.dtype = tbl.quant.q4 ? DType::Q4 : DType::Q8;
                    } else {
                        tbl.dtype = dt(w);
                        tbl.data = ptr(p, w);
                    }
                    sycl_be::gather_dot(q_, read_f32(0), tbl, reinterpret_cast<const int32_t*>(ptr(p, ids)), out,
                                        xs[0], is[1], xs[1]);
                    return;
                }
                const int axis = std::get<graph::AxisAttrs>(n.attrs).axis;
                const Dims& in = in_shape(0);
                int64_t outer = 1;
                for (int d = 0; d < axis; ++d)
                    outer *= in[static_cast<size_t>(d)];
                const int64_t dim = in[static_cast<size_t>(axis)];
                sycl_be::reduce_sum(q_, in_f32(0), out, outer, dim, numel(in) / (outer * dim));
                return;
            }
            case OpKind::ExpertMatMul: {
                const Dims& ws = in_shape(1);
                const Dims& is = in_shape(2);
                const bool per_slot = in_shape(0).size() == 3;
                if (device_quantized(in_dt(1))) {
                    const sycl_be::QuantWeight& w = leaf_quant_[static_cast<size_t>(n.inputs[1].node)];
                    const auto run = [&](const auto* idx) {
                        sycl_be::expert_matmul_bank(q_, *this, in_f32(0), per_slot, w, idx, out, is[0], is[1], ws[0],
                                                    ws[1], ws[2], quant_);
                    };
                    if (in_dt(2) == DType::I32) {
                        run(reinterpret_cast<const int32_t*>(in_ptr(2)));
                    } else {
                        run(reinterpret_cast<const int64_t*>(in_ptr(2)));
                    }
                    return;
                }
                // A bank in the GEMM's type (f16 at f16, f32 at f32) takes the grouped GEMM over many pairs.
                const bool gemm = is[0] * is[1] >= sycl_be::kExpertPairsGemm &&
                                  (in_dt(1) == DType::F16) == (precision_ != DType::F32);
                const auto run = [&](const auto* w) {
                    const auto with = [&](const auto* idx) {
                        if (gemm) {
                            sycl_be::expert_matmul_gemm(q_, *this, in_f32(0), per_slot, w, idx, out, is[0], is[1],
                                                        ws[0], ws[1], ws[2]);
                        } else {
                            sycl_be::expert_matmul(q_, in_f32(0), per_slot, w, idx, out, is[0], is[1], ws[0], ws[1],
                                                   ws[2]);
                        }
                    };
                    if (in_dt(2) == DType::I32) {
                        with(reinterpret_cast<const int32_t*>(in_ptr(2)));
                    } else {
                        with(reinterpret_cast<const int64_t*>(in_ptr(2)));
                    }
                };
                if (in_dt(1) == DType::F16) {
                    run(reinterpret_cast<const half*>(in_ptr(1)));
                } else {
                    run(in_f32(1));
                }
                return;
            }
            case OpKind::SignMatMul: {
                const int64_t rows = in_shape(1)[0];
                const int64_t k = in_shape(1)[1] * 32;
                sycl_be::sign_matmul(q_, in_f32(0), reinterpret_cast<const uint32_t*>(in_ptr(1)), in_f32(2), out,
                                     numel(in_shape(0)) / k, rows, k, get(sycl_be::sign_matmul_scratch(k)),
                                     attention_.xmx && precision_ != DType::F32);
                return;
            }
            case OpKind::CausalConv: {
                if (gdn_conv_[i] >= 0) return run_gdn_conv(i, p);
                if (seg_state_ != nullptr) {
                    sycl_be::causal_conv_segments(q_, in_f32(0), in_f32(1), seg_state_, seg_count_, seg_max_tokens_,
                                                  out, in_shape(0)[1], in_shape(1)[1], conv_silu_[i] != 0);
                    keep_segment_inputs({{in_f32(0), in_shape(0)[1]}});
                    return;
                }
                const auto slot = static_cast<size_t>(std::get<graph::StateAttrs>(n.attrs).slot);
                SharedFixed& f = shared_.fixed[fixed_slot_[slot]];
                settle(f);
                StateBuffers& st = f.state;
                const Dims& x = in_shape(0);
                sycl_be::causal_conv(q_, in_f32(0), in_f32(1), reinterpret_cast<const float*>(st.buf[st.cur].get()),
                                     reinterpret_cast<float*>(st.buf[1 - st.cur].get()), out, x[0], x[1],
                                     in_shape(1)[1], conv_silu_[i] != 0);
                if (rewinding_) {
                    f.channels = x[1];
                    f.kernel = in_shape(1)[1];
                    keep_inputs(f, {{in_f32(0), x[1]}}, x[0]);
                }
                return;
            }
            case OpKind::BufferWrite:
            case OpKind::BufferRead: {
                const auto& b = std::get<graph::BufferAttrs>(n.attrs);
                SyclShared::SharedBuffer& buf = shared_.buffer(b, precision_, /*persistent=*/false);
                const auto ax = static_cast<size_t>(b.axis);
                int64_t outer = 1, inner = 1;
                for (size_t d = 0; d < ax; ++d)
                    outer *= b.shape[d];
                for (size_t d = ax + 1; d < b.shape.size(); ++d)
                    inner *= b.shape[d];
                const auto* index = reinterpret_cast<const int32_t*>(in_ptr(n.kind == OpKind::BufferWrite ? 1 : 0));
                const auto go = [&](auto* mem) {
                    if (n.kind == OpKind::BufferWrite) {
                        sycl_be::buffer_write_rows(q_, in_f32(0), mem, outer, in_shape(0)[ax], b.shape[ax], inner,
                                                   index);
                    } else {
                        sycl_be::buffer_read_rows(q_, mem, out, outer, b.shape[ax], b.rows, inner, index);
                    }
                };
                if (buf.dtype == DType::F16) {
                    go(reinterpret_cast<half*>(buf.mem.get()));
                } else {
                    go(reinterpret_cast<float*>(buf.mem.get()));
                }
                if (n.kind == OpKind::BufferWrite) q_.memset(out_raw, 0, sizeof(int32_t));
                return;
            }
            case OpKind::BufferScatter:
            case OpKind::BufferGather: {
                const auto& b = std::get<graph::BufferAttrs>(n.attrs);
                SyclShared::SharedBuffer& buf = shared_.buffer(b, DType::F32, /*persistent=*/true);
                const int64_t dim = b.shape[0];
                const int64_t width = numel(b.shape) / dim;
                auto* mem = reinterpret_cast<float*>(buf.mem.get());
                if (n.kind == OpKind::BufferScatter) {
                    const auto* rows = reinterpret_cast<const int32_t*>(in_ptr(1));
                    sycl_be::buffer_scatter_rows(q_, in_f32(0), mem, in_shape(0)[0], dim, width, rows);
                    if (scatter_read_[i] != 0) q_.memset(out_raw, 0, sizeof(int32_t));
                } else {
                    const auto* rows = reinterpret_cast<const int32_t*>(in_ptr(0));
                    sycl_be::buffer_gather_rows(q_, mem, out, in_shape(0)[0], dim, width, rows);
                }
                return;
            }
            case OpKind::DynamicConv: {
                if (seg_state_ != nullptr) {
                    const Dims& taps = in_shape(2);
                    sycl_be::dynamic_conv_segments(q_, in_f32(0), in_f32(1), in_f32(2), seg_state_, seg_count_,
                                                   seg_max_tokens_, out, in_shape(0)[1], taps[2], taps[1]);
                    keep_segment_inputs({{in_f32(0), in_shape(0)[1]}});
                    return;
                }
                const auto slot = static_cast<size_t>(std::get<graph::StateAttrs>(n.attrs).slot);
                SharedFixed& f = shared_.fixed[fixed_slot_[slot]];
                settle(f);
                StateBuffers& st = f.state;
                const Dims& x = in_shape(0);
                const Dims& taps = in_shape(2);
                sycl_be::dynamic_conv(q_, in_f32(0), in_f32(1), in_f32(2),
                                      reinterpret_cast<const float*>(st.buf[st.cur].get()),
                                      reinterpret_cast<float*>(st.buf[1 - st.cur].get()), out, x[0], x[1], taps[2],
                                      taps[1]);
                if (rewinding_) {  // the window a cut leaves depends on x alone
                    f.channels = x[1];
                    f.kernel = taps[2];
                    keep_inputs(f, {{in_f32(0), x[1]}}, x[0]);
                }
                return;
            }
            case OpKind::GatedDelta: {
                if (gdn_[i] >= 0) return run_gdn_delta(i, p);
                const auto& a = std::get<graph::StateAttrs>(n.attrs);
                if (seg_state_ != nullptr) {
                    const Dims& qs = in_shape(0);
                    const Dims& vs = in_shape(2);
                    XS_CHECK(sycl_be::gated_delta_segments(q_, in_f32(0), in_f32(1), in_f32(2), in_f32(3), in_f32(4),
                                                           seg_state_, seg_count_, seg_max_tokens_, out, qs[1], vs[1],
                                                           qs[2], vs[2], a.qk_l2norm_eps),
                             where(i), ": no gated delta kernel over segments for this shape");
                    keep_segment_inputs({{in_f32(1), qs[1] * qs[2]}, {in_f32(2), vs[1] * vs[2]}, {in_f32(3), vs[1]},
                                         {in_f32(4), vs[1]}});
                    return;
                }
                SharedFixed& f = shared_.fixed[fixed_slot_[conv_states_ + static_cast<size_t>(a.slot)]];
                settle(f);
                StateBuffers& st = f.state;
                const Dims& qs = in_shape(0);
                const Dims& vs = in_shape(2);
                sycl_be::gated_delta(q_, in_f32(0), in_f32(1), in_f32(2), in_f32(3), in_f32(4),
                                     reinterpret_cast<const float*>(st.buf[st.cur].get()),
                                     reinterpret_cast<float*>(st.buf[1 - st.cur].get()), out, qs[0], qs[1], vs[1],
                                     qs[2], vs[2], a.qk_l2norm_eps);
                if (rewinding_) {
                    f.fused = false;
                    f.k_heads = qs[1];
                    f.v_heads = vs[1];
                    f.key_dim = qs[2];
                    f.value_dim = vs[2];
                    f.eps = a.qk_l2norm_eps;
                    keep_inputs(f, {{in_f32(1), qs[1] * qs[2]}, {in_f32(2), vs[1] * vs[2]}, {in_f32(3), vs[1]},
                                    {in_f32(4), vs[1]}},
                                qs[0]);
                }
                return;
            }
        }
        fail(where(i), ": unhandled op");
    }

    // CausalConv node i on the fused Gated DeltaNet path (plan_gdn): gdn_conv_prep into the node's memory, over the
    // step's rows, one segment's (rows_) or every segment's (seg_state_); the pending rows first, a short step's input
    // rows kept in the slot's log for the next step (gdn_log).
    void run_gdn_conv(size_t i, const Plan& p) {
        const GdnPlan& g = gdns_[static_cast<size_t>(gdn_conv_[i])];
        const Node& n = graph_.nodes()[i];
        const auto at = [&](const Value& v) {
            return reinterpret_cast<float*>(rows_ != nullptr ? at_rows(p, v) : ptr(p, v));
        };
        const float* x = at(n.inputs[0]);
        const float* w = at(n.inputs[1]);
        float* y = at(Value{static_cast<int32_t>(i), 0});
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(g.shape.dk));
        const int64_t channels = g.shape.channels();
        if (seg_state_ != nullptr) {  // keep_place gave each segment that keeps its rows a place in its slot
            sycl_be::gdn_conv_prep_segments(q_, g.shape, x, w, seg_state_, seg_count_, seg_max_tokens_, y, q_scale,
                                            g.eps);
            return;
        }
        const auto slot = static_cast<size_t>(std::get<graph::StateAttrs>(n.attrs).slot);
        SharedFixed& f = shared_.fixed[fixed_slot_[slot]];
        StateBuffers& st = f.state;
        const int64_t tokens = rows_ != nullptr ? rows_->count : numel(p.shapes[i][0]) / channels;
        fused_conv_keep(f, g);
        sycl_be::gdn_conv_prep(q_, g.shape, x, w, reinterpret_cast<const float*>(st.buf[st.cur].get()),
                               reinterpret_cast<float*>(st.buf[1 - st.cur].get()), y, tokens, q_scale, g.eps,
                               gdn_log(f, rewinding_));
    }
    // What a conv slot on the fused path needs: its shape (settle) and room for a held step's input rows.
    void fused_conv_keep(SharedFixed& f, const GdnPlan& g) {
        f.fused = true;
        f.channels = g.shape.channels();
        f.kernel = g.shape.kernel;
        if (shared_.rewind_tokens > 0) hold_logs(f, {f.channels});
    }

    // GatedDelta node i on the fused path: gated_delta_rows over its conv's rows, the gates formed from a and b, the
    // pending rows first, a short step's rows and raw gates kept in the slot's log for the next step (gdn_log); a long
    // step's whole chunks on the chunked scan.
    void run_gdn_delta(size_t i, const Plan& p) {
        const GdnPlan& g = gdns_[static_cast<size_t>(gdn_[i])];
        const Node& n = graph_.nodes()[i];
        const auto at = [&](const Value& v) {
            return reinterpret_cast<float*>(rows_ != nullptr ? at_rows(p, v) : ptr(p, v));
        };
        const float* y = at(Value{g.conv, 0});
        float* out = at(Value{static_cast<int32_t>(i), 0});
        const sycl_be::GdnGates gates{at(g.a), at(g.b), g.shape.v_heads, leaf_f32(g.dt_bias), leaf_f32(g.neg_a)};
        if (seg_state_ != nullptr) {
            sycl_be::gated_delta_rows_segments(q_, g.shape, y, gates, seg_state_, seg_count_, seg_max_tokens_, out);
            return;
        }
        const auto& a = std::get<graph::StateAttrs>(n.attrs);
        SharedFixed& f = shared_.fixed[fixed_slot_[conv_states_ + static_cast<size_t>(a.slot)]];
        StateBuffers& st = f.state;
        const int64_t tokens = rows_ != nullptr ? rows_->count : numel(p.shapes[i][0]) / (g.shape.v_heads * g.shape.dv);
        const auto* before = reinterpret_cast<const float*>(st.buf[st.cur].get());
        auto* after = reinterpret_cast<float*>(st.buf[1 - st.cur].get());
        fused_keep(f, g, gates);
        const sycl_be::GdnLog log = gdn_log(f, rewinding_);
        int64_t lead = tokens, chunks = 0;
        if (gdn_scan_runs(g, tokens)) sycl_be::gdn_scan_split(f.tokens, tokens, lead, chunks);
        if (chunks == 0) {
            sycl_be::gated_delta_rows(q_, g.shape, y, gates, before, after, out, tokens, log);
            return;
        }
        // the rows before the first whole chunk and after the last on the lanes kernel, the chunks between on the scan
        const int64_t c = g.shape.channels(), vw = g.shape.v_heads * g.shape.dv;
        const auto rows_from = [&](int64_t r) {
            sycl_be::GdnGates from = gates;
            from.a += r * gates.ld;
            from.b += r * gates.ld;
            return from;
        };
        const bool first = lead > 0 || log.pending > 0;  // the pending rows and the lead on the lanes kernel
        if (first) sycl_be::gated_delta_rows(q_, g.shape, y, gates, before, after, out, lead, log);
        sycl_be::gdn_scan(q_, *this, g.shape, y, gates, lead, chunks, first ? after : before, after, out);
        const int64_t done = lead + chunks * 64;
        if (done < tokens) {
            sycl_be::gated_delta_rows(q_, g.shape, y + done * c, rows_from(done), after, after, out + done * vw,
                                      tokens - done, {});
        }
    }

    // The gated norm's Mul node i of a GDN layer whose step runs in one launch (plan_gdn_core): gdn_decode_core over
    // the conv's input rows, the raw gates (or a and b's inputs) and z, into the Mul's memory, both slots' state and
    // logs as run_gdn_conv and run_gdn_delta would leave them.
    void run_gdn_core(size_t i, const Plan& p) {
        const GdnPlan& g = gdns_[static_cast<size_t>(core_[i])];
        const auto& nodes = graph_.nodes();
        const Node& conv = nodes[static_cast<size_t>(g.conv)];
        const Node& delta = nodes[static_cast<size_t>(g.delta)];
        const auto f32 = [&](const Value& v) { return reinterpret_cast<float*>(ptr(p, v)); };
        SharedFixed& fc =
            shared_.fixed[fixed_slot_[static_cast<size_t>(std::get<graph::StateAttrs>(conv.attrs).slot)]];
        SharedFixed& fr = shared_.fixed[fixed_slot_[conv_states_ + static_cast<size_t>(
                                            std::get<graph::StateAttrs>(delta.attrs).slot)]];
        const sycl_be::GdnGates gates{g.ab_x.node >= 0 ? nullptr : f32(g.a), g.ab_x.node >= 0 ? nullptr : f32(g.b),
                                      g.shape.v_heads, leaf_f32(g.dt_bias), leaf_f32(g.neg_a)};
        fused_conv_keep(fc, g);
        fused_keep(fr, g, gates);
        sycl_be::GdnCoreArgs args;
        args.x = f32(conv.inputs[0]);
        args.w = f32(conv.inputs[1]);
        args.window_in = reinterpret_cast<const float*>(fc.state.buf[fc.state.cur].get());
        args.window_out = reinterpret_cast<float*>(fc.state.buf[1 - fc.state.cur].get());
        args.conv_log = gdn_log(fc, rewinding_);
        args.state_in = reinterpret_cast<const float*>(fr.state.buf[fr.state.cur].get());
        args.state_out = reinterpret_cast<float*>(fr.state.buf[1 - fr.state.cur].get());
        args.log = gdn_log(fr, rewinding_);
        args.gates = gates;
        if (g.ab_x.node >= 0) {  // a and b made in the core (plan_gdn_core)
            args.gates.a = args.gates.b = nullptr;
            args.ab_x = f32(g.ab_x);
            args.wa = reinterpret_cast<const half*>(ptr(p, g.wa));
            args.wb = reinterpret_cast<const half*>(ptr(p, g.wb));
            args.hidden = graph_.type(g.wa).shape[1];
        }
        args.z = f32(g.z);
        args.norm_w = f32(g.norm_w);
        args.norm_eps = g.norm_eps;
        args.q_scale = 1.0f / std::sqrt(static_cast<float>(g.shape.dk));
        args.eps = g.eps;
        args.tokens = p.shapes[i][0][0];
        args.device_threads = core_threads();
        XS_CHECK(dt(conv.inputs[0]) == DType::F32 && dt(g.z) == DType::F32 &&
                     (g.ab_x.node >= 0 ? dt(g.ab_x) == DType::F32 : dt(g.a) == DType::F32 && dt(g.b) == DType::F32),
                 where(i), ": a Gated DeltaNet step's rows in f16");
        XS_CHECK(sycl_be::gdn_core_fits(g.shape, args.tokens, args.log.pending, args.device_threads) &&
                     args.conv_log.pending <= sycl_be::kGdnCorePending,
                 where(i), ": a Gated DeltaNet step the core does not take");
        char* out = ptr(p, Value{static_cast<int32_t>(i), 0});
        if (dtype_[i][0] == DType::F16) {
            sycl_be::gdn_decode_core(q_, g.shape, args, g.act, reinterpret_cast<half*>(out));
        } else {
            sycl_be::gdn_decode_core(q_, g.shape, args, g.act, reinterpret_cast<float*>(out));
        }
    }

    // Whether a step of `tokens` rows of GDN plan g takes the chunked scan for its whole chunks: an f16 session on the
    // matrix engines (gdn_scan_), the scan's heads (on an integrated GPU at most gdn_scan_heads_ of them), one
    // sequence's step (not a segment), not kept for a truncate, past gdn_scan_rows_.
    bool gdn_scan_runs(const GdnPlan& g, int64_t tokens) const {
        return gdn_scan_ && sycl_be::gdn_scan_fits(g.shape) && g.shape.v_heads <= gdn_scan_heads_ && rows_ == nullptr &&
               seg_state_ == nullptr && !rewinding_ && tokens >= gdn_scan_rows_;
    }

    // What a recurrent slot on the fused path needs to replay its kept rows (rewind): the shape, the gates' leaves, and
    // room for gdn_conv_prep's rows and the raw a and b.
    void fused_keep(SharedFixed& f, const GdnPlan& g, const sycl_be::GdnGates& gates) {
        f.fused = true;
        f.k_heads = g.shape.k_heads;
        f.v_heads = g.shape.v_heads;
        f.key_dim = g.shape.dk;
        f.value_dim = g.shape.dv;
        f.channels = g.shape.channels();
        f.kernel = g.shape.kernel;
        f.tiled = g.shape.tiled;
        f.dt_bias = gates.dt_bias;
        f.neg_a = gates.neg_a;
        if (shared_.rewind_tokens > 0) hold_logs(f, {g.shape.channels(), g.shape.v_heads, g.shape.v_heads});
    }
    const float* leaf_f32(const Value& v) const {
        return reinterpret_cast<const float*>(leaf_ptr_[static_cast<size_t>(v.node)]);
    }

    // SparseAttention node i: the kernels (sycl_qsa.h) are built for Qwen4-35B-A3B's shapes; anything else, and a cache
    // format they do not read, is refused by name.
    void check_sparse_attention(size_t i) const {
        using D = sycl_be::QsaDims;
        const Node& n = graph_.nodes()[i];
        const auto& a = std::get<graph::SparseAttentionAttrs>(n.attrs);
        const Dims& q = graph_.type(n.inputs[0]).shape;
        const Dims& k = graph_.type(n.inputs[1]).shape;
        const Dims& iq = graph_.type(n.inputs[3]).shape;
        const bool fits = q[1] == D::kQHeads && q[2] == D::kHeadDim && k[1] == D::kKvHeads && iq[1] == D::kIndexHeads &&
                          iq[2] == D::kIndexDim && a.group == D::kGroupTokens &&
                          a.budget == D::kBudgetGroups * D::kGroupTokens && a.rotary_dim <= D::kIndexDim;
        XS_CHECK(fits, where(i), ": the GPU's sparse attention is built for ", D::kQHeads, " query heads and ",
                 D::kKvHeads, " KV heads of ", D::kHeadDim, ", an indexer of ", D::kIndexHeads, " heads of ",
                 D::kIndexDim, ", groups of ", D::kGroupTokens, " and a budget of ",
                 D::kBudgetGroups * D::kGroupTokens, " tokens (Qwen4-35B-A3B); this one has ", q[1], " and ", k[1],
                 " of ", q[2], ", ", iq[1], " of ", iq[2], ", ", a.group, " and ", a.budget);
        if (dt(n.inputs[1]) == kKvCodes) {
            XS_CHECK(kv_format_.k == quant::KvFormat::I8 && kv_format_.v == quant::KvFormat::I8, where(i),
                     ": sparse attention reads an f16 or i8 KV cache, not ", quant::kv_format_name(kv_format_.k), " / ",
                     quant::kv_format_name(kv_format_.v), " (--kv-dtype auto or i8)");
        }
    }

    // What SparseAttention node i takes of the session's scratch for `tokens` queries over `keys` keys (its group keys
    // are its indexer slot's, SharedKv::keyed).
    struct QsaScratch {
        size_t positions = 0, choices = 0, kernel = 0;
        size_t total() const { return positions + choices + kernel; }
    };
    QsaScratch sparse_attention_scratch(size_t i, int64_t tokens, int64_t keys) const {
        const auto& a = std::get<graph::SparseAttentionAttrs>(graph_.nodes()[i].attrs);
        const int64_t groups = keys / a.group;
        QsaScratch b;
        b.positions = align_up(static_cast<size_t>(tokens) * sizeof(int32_t));
        b.choices = align_up(static_cast<size_t>(tokens * sycl_be::QsaDims::kBudgetGroups) * sizeof(int32_t));
        b.kernel =
            std::max(sycl_be::qsa_select_scratch_bytes(tokens, groups), sycl_be::qsa_attention_scratch_bytes(tokens));
        return b;
    }

    // SparseAttention node i read as causal attention of `tokens` queries over `keys` keys (graph.h: below its budget).
    sycl_be::AttentionShape sparse_dense_shape(size_t i, int64_t tokens, int64_t keys) const {
        const Node& n = graph_.nodes()[i];
        const Dims& q = graph_.type(n.inputs[0]).shape;
        sycl_be::AttentionShape s;
        s.tokens = tokens;
        s.q_heads = q[1];
        s.head_dim = q[2];
        s.kv_heads = graph_.type(n.inputs[1]).shape[1];
        s.kv_len = keys;
        s.scale = std::get<graph::SparseAttentionAttrs>(n.attrs).scale;
        return s;
    }

    // SparseAttention node i over its sequence's caches: the indexer keys of the groups completed since the last step
    // (the others kept in its indexer slot, SharedKv::keyed), the queries' choice of groups, attention over them
    // (sycl_qsa.h). qp [T, 16, 256], iq [T, 4, 128]; scratch from the session's. `pair_axes`: each frequency's axis
    // of the rows' positions (the node's slot of them), or null.
    void sparse_attention(size_t i, const float* qp, const float* iq, const float* key_norm, const float* inv_freq,
                          const int32_t* pair_axes, int64_t tokens, const Step& step, float* out) {
        const Node& n = graph_.nodes()[i];
        const auto& a = std::get<graph::SparseAttentionAttrs>(n.attrs);
        const auto slot = [&](size_t k) { return std::get<graph::KvCacheAttrs>(graph_.node(n.inputs[k]).attrs).slot; };
        const KvBuffers& kv = kv_buffers(slot(1));
        SharedKv& indexer = shared_.kv[kv_slot_[static_cast<size_t>(slot(4))]];
        KvBuffers& index = indexer.buf;
        const int64_t keys = step.kv_len - kv_base(n.inputs[1]);
        XS_CHECK(kv_base(n.inputs[1]) == 0 && kv_base(n.inputs[4]) == 0 && tokens <= keys, where(i),
                 ": sparse attention reads a whole cache");
        // Every query keeping all the groups it may pick (graph.h): causal attention over all its keys, on the paged
        // decode kernel for a few queries and the flash kernel for more. The group keys such a step does not make are
        // made by the first step past the budget.
        if (keys / a.group <= a.budget / a.group) {
            const sycl_be::AttentionShape s = sparse_dense_shape(i, tokens, keys);
            if (sycl_be::attention_esimd_runs(s, attention_, kv.dtype, kv_format_)) {
                if (kv.dtype == kKvCodes) {
                    sycl_be::attention_quantized<half>(q_, *this, shared_.kv_scratch, qp, kv_streams(kv, 0), out, s,
                                                       attention_);
                } else {
                    sycl_be::attention(q_, *this, qp, reinterpret_cast<const half*>(kv.k.get()),
                                       reinterpret_cast<const half*>(kv.v.get()), out, s, attention_);
                }
                return;
            }
        }
        const int64_t groups = keys / a.group, half_dim = index.row;  // a slot of one head, half of a key a row
        const QsaScratch b = sparse_attention_scratch(i, tokens, keys);
        const size_t pos_bytes = b.positions, sel_bytes = b.choices;
        // The group keys: those of whole groups of the rows the slot held before this step are still there (rows below
        // `keyed` have not changed since they were made); the rest, at most the step's, are made now.
        const auto kg_bytes = static_cast<size_t>(groups * 2 * half_dim) * sizeof(half);
        if (index.group_keys.bytes() < kg_bytes) {  // a slot another program grew (its own keys are made on growth)
            index.group_keys = DeviceBuffer();
            index.group_keys = DeviceBuffer(q_, static_cast<size_t>((index.capacity + a.group - 1) / a.group * 2 *
                                                                    half_dim) * sizeof(half));
            indexer.keyed = 0;
        }
        const int64_t first = std::min(indexer.keyed, indexer.len) / a.group;
        if (log::level() <= log::Level::Debug) {
            log::debug("sycl: sparse attention T=", tokens, " L=", keys, ": group keys ", first, " to ", groups,
                       ", scratch ", pos_bytes, " + ", sel_bytes, " + ", b.kernel, " bytes");
        }
        char* base = static_cast<char*>(get(b.total()));
        auto* kg = reinterpret_cast<half*>(index.group_keys.get());
        auto* pos = reinterpret_cast<int32_t*>(base);
        auto* sel = reinterpret_cast<int32_t*>(base + pos_bytes);
        void* scratch = base + pos_bytes + sel_bytes;
        sycl_be::QsaRowPositions at;  // the rows' rotary positions on several axes (f32), when the node has them
        if (pair_axes != nullptr) {
            const KvBuffers& rows = kv_buffers(slot(8));
            XS_CHECK(rows.dtype == DType::F32 && kv_base(n.inputs[8]) == 0, where(i), ": the rows' positions are ",
                     "read whole, in f32");
            at = {reinterpret_cast<const float*>(rows.k.get()), rows.row, pair_axes};
        }
        if (index.dtype == DType::F16) {
            sycl_be::qsa_group_keys(q_, reinterpret_cast<const half*>(index.k.get()),
                                    reinterpret_cast<const half*>(index.v.get()), key_norm, inv_freq, at, kg, first,
                                    groups, half_dim, a.group, a.rotary_dim, a.eps);
        } else {
            sycl_be::qsa_group_keys(q_, reinterpret_cast<const float*>(index.k.get()),
                                    reinterpret_cast<const float*>(index.v.get()), key_norm, inv_freq, at, kg, first,
                                    groups, half_dim, a.group, a.rotary_dim, a.eps);
        }
        indexer.keyed = groups * a.group;
        sycl_be::qsa_positions(q_, pos, tokens, keys - tokens);
        sycl_be::qsa_select(q_, iq, kg, pos, sel, tokens, groups, scratch);
        if (kv.dtype == kKvCodes) {
            const sycl_be::KvQuantized codes = kv_streams(kv, 0);
            sycl_be::qsa_attention<void>(q_, qp, nullptr, nullptr, &codes, sel, pos, out, tokens, keys, a.scale,
                                         scratch, attention_.qsa_decode_rows);
        } else {
            sycl_be::qsa_attention<half>(q_, qp, reinterpret_cast<const half*>(kv.k.get()),
                                         reinterpret_cast<const half*>(kv.v.get()), nullptr, sel, pos, out, tokens,
                                         keys, a.scale, scratch, attention_.qsa_decode_rows);
        }
    }

    // Attention node i's shape for q and k of shapes qs and ks with kv_len keys ([T, R, H, D] q: T * R queries over
    // N * R keys). Its optional operands are marked present by a placeholder address: the launch sets the real ones.
    // Attention over a cache's keys and then the step's (AttentionAttrs::after_cache): both copied into one buffer in
    // the cache's type, read by the paths of attention over one buffer.
    void attention_after_cache(size_t i, const float* qp, const char* k_cache, const char* v_cache, const float* k_step,
                               const float* v_step, const float* cache_bias, const Dims& qs, int64_t cache, float* out) {
        const Node& n = graph_.nodes()[i];
        const DType kv = dt(n.inputs[1]);
        XS_CHECK(kv == DType::F16 || kv == DType::F32, where(i),
                 ": after_cache attention requires float KV cache (use --kv-dtype f16 or f32)");
        const Dims& ks = graph_.type(n.inputs[1]).shape;
        const int64_t tokens = qs[0], row = ks[1] * ks[2], total = cache + tokens;
        const size_t elem = dtype_size(kv);
        const auto align = [](size_t b) { return (b + 255) & ~size_t{255}; };
        const size_t part = align(static_cast<size_t>(total * row) * elem);
        const size_t bias_bytes = cache_bias != nullptr ? align(static_cast<size_t>(total) * sizeof(float)) : 0;
        auto* base = static_cast<char*>(shared_.kv_scratch.get(2 * part + bias_bytes));
        char* k_all = base;
        char* v_all = base + part;
        const size_t cache_bytes = static_cast<size_t>(cache * row) * elem;
        if (cache_bytes > 0) {
            q_.memcpy(k_all, k_cache, cache_bytes);
            q_.memcpy(v_all, v_cache, cache_bytes);
        }
        if (kv == DType::F16) {
            sycl_be::to_half(q_, k_step, reinterpret_cast<half*>(k_all + cache_bytes), tokens * row);
            sycl_be::to_half(q_, v_step, reinterpret_cast<half*>(v_all + cache_bytes), tokens * row);
        } else {
            q_.memcpy(k_all + cache_bytes, k_step, static_cast<size_t>(tokens * row) * sizeof(float));
            q_.memcpy(v_all + cache_bytes, v_step, static_cast<size_t>(tokens * row) * sizeof(float));
        }
        sycl_be::AttentionShape s = attention_shape(i, qs, Dims{total, ks[1], ks[2]}, total);
        if (cache_bias != nullptr) {
            auto* bias = reinterpret_cast<float*>(base + 2 * part);
            q_.memcpy(bias, cache_bias, static_cast<size_t>(cache) * sizeof(float));
            q_.memset(bias + cache, 0, static_cast<size_t>(tokens) * sizeof(float));
            s.key_bias = bias;
        }
        if (kv == DType::F16) {
            sycl_be::attention(q_, *this, qp, reinterpret_cast<const half*>(k_all),
                               reinterpret_cast<const half*>(v_all), out, s, attention_);
        } else {
            sycl_be::attention(q_, *this, qp, reinterpret_cast<const float*>(k_all),
                               reinterpret_cast<const float*>(v_all), out, s, attention_);
        }
    }

    sycl_be::AttentionShape attention_shape(size_t i, const Dims& qs, const Dims& ks, int64_t kv_len) const {
        static const float kPresent[1] = {0.0f};
        const Node& n = graph_.nodes()[i];
        const auto& a = std::get<graph::AttentionAttrs>(n.attrs);
        const bool rows = qs.size() == 4;
        sycl_be::AttentionShape s;
        s.tokens = rows ? qs[0] * qs[1] : qs[0];
        s.q_heads = qs[qs.size() - 2];
        s.head_dim = qs.back();
        s.kv_len = rows ? ks[0] * ks[1] : kv_len;
        s.kv_heads = ks[ks.size() - 2];
        s.scale = a.scale;
        s.softcap = a.softcap;
        s.window = a.sliding_window;
        s.causal = a.causal;
        s.anchored = a.anchored;
        s.block = a.block < s.tokens ? a.block : 0;  // one block: every key
        const auto* present = reinterpret_cast<const int32_t*>(kPresent);
        if (a.grouped) {
            s.groups = present;
        } else if (a.reaching) {
            s.reach = present;
        } else if (a.rel_extent > 0) {
            s.rel = kPresent;
            s.rel_extent = a.rel_extent;
            s.sink = kPresent;
        } else if (n.inputs.size() == 4) {
            s.key_bias = kPresent;
        }
        return s;
    }

    // A packed GEMM group (plan_packed), from its first output node; the others were written there.
    void run_packed(size_t i, const Plan& p) {
        const PackedGroup& g = pk_groups_[static_cast<size_t>(pk_of_[i])];
        if (g.lead != static_cast<int32_t>(i)) return;
        const Value out0{g.parts[0].out, 0};
        const int64_t m = numel(p.shapes[static_cast<size_t>(g.parts[0].out)][0]) / g.parts[0].n;
        const half* x = nullptr;
        if (dt(g.x) == DType::F16) {
            x = reinterpret_cast<const half*>(ptr(p, g.x));
        } else {
            auto* t = static_cast<half*>(get(static_cast<size_t>(m * g.k) * sizeof(half)));
            sycl_be::to_half(q_, reinterpret_cast<const float*>(ptr(p, g.x)), t, m * g.k);
            x = t;
        }
        if (g.kind == PackedKind::FewParts) {
            std::vector<sycl_be::FewOut> outs;
            for (const PackedMember& pm : g.parts) {
                outs.push_back(sycl_be::FewOut{ptr(p, Value{pm.out, 0}), pm.n, dt(Value{pm.out, 0}) == DType::F16});
            }
            sycl_be::few_gemm_parts(q_, x, m, g.k, g.weights, g.few, outs);
            return;
        }
        if (g.kind == PackedKind::FewResidual) {
            XS_CHECK(dt(g.r) == DType::F32 && dt(g.g) == DType::F32 && dt(out0) == DType::F32,
                     "sycl: a gated residual in f16");
            sycl_be::few_gemm_residual(q_, x, m, g.k, g.weights, g.few, g.parts[0].n,
                                       reinterpret_cast<const float*>(ptr(p, g.r)),
                                       reinterpret_cast<const float*>(ptr(p, g.g)),
                                       reinterpret_cast<float*>(ptr(p, out0)));
            return;
        }
        std::vector<sycl_be::PackedPart> parts;
        for (const PackedMember& pm : g.parts) {
            parts.push_back(sycl_be::PackedPart{ptr(p, Value{pm.out, 0}),
                                                pm.bias.node >= 0 ? reinterpret_cast<const float*>(ptr(p, pm.bias))
                                                                  : nullptr,
                                                pm.n, pm.n});
        }
        if (g.epi == sycl_be::PackedEpi::AccF32) {  // the residual in place, or a copy of it first (mm_add_)
            const Value a = reads_[i][0];
            XS_CHECK(dt(a) == DType::F32 && dt(out0) == DType::F32, "sycl: a residual GEMM in f16");
            if (p.in_place[i] == 0) {
                q_.memcpy(parts[0].y, ptr(p, a), static_cast<size_t>(m * g.parts[0].n) * sizeof(float));
            }
            sycl_be::packed_gemm(q_, x, g.weights, parts, m, g.k, g.epi);
            return;
        }
        const bool f16 = dt(out0) == DType::F16;
        if (g.epi == sycl_be::PackedEpi::GeluF16) {
            if (f16) return sycl_be::packed_gemm(q_, x, g.weights, parts, m, g.k, g.epi);
            sycl_be::packed_gemm(q_, x, g.weights, parts, m, g.k, sycl_be::PackedEpi::F32);  // then GELU in place
            auto* y = static_cast<float*>(parts[0].y);
            sycl_be::unary(q_, sycl_be::UnaryOp::GeluTanh, y, y, m * g.parts[0].n, 0.0f, 0.0f);
            return;
        }
        sycl_be::packed_gemm(q_, x, g.weights, parts, m, g.k, f16 ? sycl_be::PackedEpi::F16 : sycl_be::PackedEpi::F32);
    }

    // A MoE block's launches (plan_moe), at its output node.
    void run_moe(size_t i, const Plan& p) {
        const MoePlan& m = moes_[static_cast<size_t>(moe_[i])];
        const sycl_be::MoeBlockWeights w = moe_weights(m);
        const int64_t rows = numel(p.shapes[static_cast<size_t>(m.x.node)][static_cast<size_t>(m.x.index)]) / m.hidden;
        void* scratch = get(sycl_be::moe_block_scratch(w, rows, quant_.w4a8));
        sycl_be::moe_block(q_, reinterpret_cast<const float*>(ptr(p, m.x)),
                           reinterpret_cast<const float*>(ptr(p, m.logits)), w,
                           reinterpret_cast<float*>(ptr(p, Value{static_cast<int32_t>(i), 0})), rows, scratch,
                           quant_.w4a8);
    }

    // What a profile groups node i under: its op, with what sets its cost.
    std::string profile_key(size_t i, const Plan& p, const Step& step) const {
        const Node& n = graph_.nodes()[i];
        std::string key(graph::op_name(n.kind));
        const auto shape = [&](size_t k) -> const Dims& {
            return p.shapes[static_cast<size_t>(n.inputs[k].node)][static_cast<size_t>(n.inputs[k].index)];
        };
        if (pk_of_[i] >= 0) {  // a packed GEMM (plan_packed): its parts' N
            const PackedGroup& g = pk_groups_[static_cast<size_t>(pk_of_[i])];
            key = g.kind == PackedKind::Packed ? "Packed" : g.kind == PackedKind::FewParts ? "Few" : "FewResidual";
            for (const PackedMember& pm : g.parts) key += str_cat(pm.out == g.parts[0].out ? " " : "+", pm.n);
            const char* epi[] = {"", "", " acc", " gelu"};
            return str_cat(key, "x", g.k, epi[static_cast<int>(g.epi)]);
        }
        if (n.kind == OpKind::TopK && live_now_ != nullptr && head_of_[i] >= 0 &&
            (*live_now_)[static_cast<size_t>(heads_[static_cast<size_t>(head_of_[i])].mm)] == kHeadMatMul &&
            head_runs(i, p)) {
            const HeadPlan& h = heads_[static_cast<size_t>(head_of_[i])];
            return str_cat("TwoStageHead ", h.n, "x", h.k, " q8 T=", numel(shape(0)) / h.n);
        }
        if (moe_[i] >= 0) {  // a MoE block's launches (plan_moe)
            const MoePlan& m = moes_[static_cast<size_t>(moe_[i])];
            return str_cat("MoeBlock ", m.experts, "x", m.inter, "x", m.hidden, m.shared_gate.valid() ? "+shared" : "",
                           " ", dtype_name(dt(m.gate_up)), " T=", p.shapes[i][0][0]);
        }
        if (geglu_[i] != 0) {  // a GEMM pair with its product (plan_geglu)
            const Dims& ws = p.shapes[static_cast<size_t>(reads_[i][1].node)][0];
            key = str_cat("GeGLU ", ws[0], "x", ws[1], " ", dtype_name(dt(reads_[i][1])));
        } else if (mm_add_[i] >= 0) {  // a residual add that runs the GEMM feeding it (plan_fusions)
            const Value w = reads_[i][2];
            const Dims& ws = p.shapes[static_cast<size_t>(w.node)][static_cast<size_t>(w.index)];
            key = str_cat("MatMul+Add ", ws[0], "x", ws[1], " ", dtype_name(dt(w)));
        } else if (n.kind == OpKind::MatMul && glu_of_[i] >= 0 &&
                   glu_run(static_cast<size_t>(glu_of_[i]), p) != sycl_be::GluPath::None) {  // plan_glu
            key = str_cat("MatMul GLU 2x", shape(1)[0], "x", shape(1)[1], " ", dtype_name(dt(n.inputs[1])));
        } else if (gather_dot_[i] != 0) {  // shortlist rescore in one launch (plan_gather_dot)
            const Dims& o = p.shapes[i][0];
            key = str_cat("GatherDot [", o[0], ",", o[1], "] ", dtype_name(dt(reads_[i][1])));
        } else if (mtp_prep_of_[i] >= 0) {  // fused MTP prep (plan_mtp_prep)
            const Dims& o = p.shapes[i][0];
            key = str_cat("MtpPrep [", o[0], ",", o[1], "]");
        } else if (n.kind == OpKind::MatMul) {
            const GatedDown g = gated_down_group(i, p, false);
            key = g.count > 0 ? "GatedDown" : key;  // plan_gated_residual: the parts in one split-K launch
            key += str_cat(" ", shape(1)[0]);
            for (int j = 1; j < g.count; ++j) key += str_cat("+", g.parts[j].n);
            if (g.count > 0 && g.dense.n > 0) key += str_cat("+", g.dense.n, " f16");
            key += str_cat("x", shape(1)[1], " ", dtype_name(dt(n.inputs[1])));
        } else if (n.kind == OpKind::GatedStreamRead && up_mix_[i] >= 0) {  // the up matmul in it (plan_gated_residual)
            const Value up = gated_reads_[static_cast<size_t>(up_mix_[i])].up;
            const Dims& ws = graph_.type(up).shape;
            key = str_cat("GatedRead+Up ", ws[0], "x", ws[1], " ", dtype_name(dt(up)), " T=", p.shapes[i][0][0]);
        } else if (n.kind == OpKind::GatedStreamWrite && write_norm_[i] >= 0) {  // and the norm (plan_gated_residual)
            key = str_cat("GatedWrite+RmsNorm T=", p.shapes[i][0][0]);
        } else if (selector_of_[i] >= 0) {  // DFlash 2 selector in one launch (plan_dflash_selector)
            const SelectorPlan& sp = selectors_[static_cast<size_t>(selector_of_[i])];
            key = str_cat("DFlashSelector [", sp.n, ",", sp.k, ",", sp.r, "]");
        } else if (pair_dot_[i] != 0) {  // pairwise dot product in one launch (plan_pair_dot)
            const Dims& o = p.shapes[i][0];
            key = str_cat("PairDot [", o[0], ",", o[1], ",", o[2], "]");
        } else if (gather_dot_[i] != 0) {  // shortlist rescore in one launch (plan_gather_dot)
            const Dims& o = p.shapes[i][0];
            key = str_cat("GatherDot [", o[0], ",", o[1], "] ", dtype_name(dt(reads_[i][1])));
        } else if (add_norm_[i] >= 0) {  // an Add and the RmsNorm of its sum (plan_add_norm)
            const Dims& o = p.shapes[i][0];
            key = str_cat("Add+RmsNorm [", o[0], ",", o[1], "]");
        } else if (core_[i] >= 0 && p.skip[static_cast<size_t>(gdns_[static_cast<size_t>(core_[i])].delta)] != 0) {
            const Dims& o = p.shapes[i][0];  // a GDN layer in one launch (plan_gdn_core)
            key = str_cat("GdnCore [", o[0], ",", o[1], ",", o[2], "]");
        } else if (adain_of_[i] >= 0) {
            const Dims& o = p.shapes[i][0];
            const int ak = adains_[static_cast<size_t>(adain_of_[i])].act_kind;
            key = str_cat(ak == 1 ? "AdaIN+Snake" : (ak == 2 ? "AdaIN+LeakyRelu" : "AdaIN"), " [",
                          numel(o) / o.back(), ",", o.back(), "]");
        } else if (n.kind == OpKind::Attention) {  // a cache's length only where steps are few (a kind per step else)
            key += str_cat(" T=", shape(0)[0] == kT ? step.tokens : shape(0)[0]);
            if (shape(1)[0] != kL || step.tokens > kFewTokens) {
                key += str_cat(" N=", shape(1)[0] == kL ? step.kv_len : shape(1)[0]);
            }
            key += str_cat(" D=", shape(0).back());
        } else {  // elementwise passes: by output shape, dtype and fusion
            const Dims& o = p.shapes[i][0];
            key += " [";
            for (size_t d = 0; d < o.size(); ++d) key += str_cat(d ? "," : "", o[d]);
            key += str_cat("] ", dtype_name(dtype_[i][0]), fused_[i] != Fused::No ? " fused" : "");
            if (ew_group_[i] >= 0) {
                key += str_cat(" program of ", ew_groups_[static_cast<size_t>(ew_group_[i])].steps.size());
            }
        }
        return key;
    }

    // XS_SYCL_PROFILE=1, a step of a few tokens, where a barrier per op would cost more than the op: what each kind
    // of op costs the device. Once the step has run, a kind's launches are recorded as one command graph and run
    // again several times back to back, with no host work and no wait between two of them. They compute what the step
    // computed: its plan gave every value memory of its own (build_plan), so each still reads the inputs it read.
    void profile_kinds(const Plan& p, const Step& step, const std::vector<char>* live) {
        std::map<std::string, std::vector<size_t>> kinds;
        for (size_t i = 0; i < graph_.nodes().size(); ++i) {
            if (launches(i, p, live)) kinds[profile_key(i, p, step)].push_back(i);
        }
        constexpr int kRepeats = 8;
        const auto timed = [&](const auto& run) {
            q_.wait();
            const auto start = std::chrono::steady_clock::now();
            for (int r = 0; r < kRepeats; ++r) run();
            q_.wait();
            const auto took = std::chrono::steady_clock::now() - start;
            return std::chrono::duration<double, std::milli>(took).count() / kRepeats;
        };
        for (const auto& [key, nodes] : kinds) {
            const auto launch_all = [&] {
                for (const size_t i : nodes) launch(i, p, step);
            };
            log::debug("sycl profile: ", key, " x", nodes.size());
            const auto recording = sycl_be::record(q_, launch_all);  // null: a kind a recording cannot hold
            Profiled& kind = decode_profile_.kinds[key];
            kind.ms += recording != nullptr ? timed([&] { sycl_be::replay(q_, *recording); }) : timed(launch_all);
            kind.launches += nodes.size();
        }
    }

    // XS_SYCL_TIMELINE: a run's kernels, one line each: run, node, label, profile key, input and output shapes, and the
    // device start and end (ns) of the op's last kernel. Ops between two lines launched nothing of their own.
    void write_timeline(const Plan& p, const Step& step, const std::vector<std::pair<size_t, sycl::event>>& kernels) {
        q_.wait();
        std::FILE* f = std::fopen(timeline_.c_str(), "a");
        XS_CHECK(f != nullptr, "sycl: cannot open ", timeline_);
        const auto dims = [](const Dims& d) {
            std::string s;
            for (size_t k = 0; k < d.size(); ++k) s += str_cat(k ? "x" : "", d[k]);
            return s;
        };
        for (const auto& [i, e] : kernels) {
            const Node& n = graph_.nodes()[i];
            std::string shapes;  // what the op reads (a residual add's GEMM operands too)
            for (const Value& v : mm_add_[i] >= 0 || geglu_[i] != 0 ? reads_[i] : n.inputs) {
                shapes += str_cat(dims(p.shapes[static_cast<size_t>(v.node)][static_cast<size_t>(v.index)]), ":",
                                  dtype_name(dt(v)), " ");
            }
            shapes += str_cat("-> ", dims(p.shapes[i][0]), ":", dtype_name(dtype_[i][0]));
            const auto start = e.get_profiling_info<sycl::info::event_profiling::command_start>();
            const auto end = e.get_profiling_info<sycl::info::event_profiling::command_end>();
            std::fprintf(f, "%d\t%zu\t%s\t%s\t%s\t%llu\t%llu\n", runs_, i, n.label.c_str(),
                         profile_key(i, p, step).c_str(), shapes.c_str(), static_cast<unsigned long long>(start),
                         static_cast<unsigned long long>(end));
        }
        std::fclose(f);
    }

    struct Profiled {  // over every profiled step
        double ms = 0;
        size_t launches = 0;
    };
    struct Profile {
        std::map<std::string, Profiled> kinds;
        int64_t steps = 0;
    };
    void report_profile() const {
        const auto report = [](const char* what, const Profile& profile) {
            if (profile.steps == 0) return;
            std::vector<std::pair<double, std::string>> rows;
            double total = 0;
            for (const auto& [key, kind] : profile.kinds) {
                rows.emplace_back(kind.ms / static_cast<double>(profile.steps),
                                  str_cat(key, " x", kind.launches / static_cast<size_t>(profile.steps)));
                total += rows.back().first;
            }
            std::sort(rows.rbegin(), rows.rend());
            log::info("sycl profile (", what, ", ", profile.steps, " steps): ", total, " ms/step");
            for (const auto& [v, k] : rows)
                log::info("  ", k, ": ", v, " ms/step");
        };
        report("steps of a few tokens", decode_profile_);
        report("longer steps", prefill_profile_);
    }

    const graph::Graph graph_;
    SyclShared& shared_;
    sycl::queue& q_;
    const sycl_be::AttentionPlan attention_;
    const sycl_be::QuantMatmulPlan quant_;  // how quantized matmuls run on this device (sycl_be::quant_path)
    const DType precision_;
    const quant::KvFormats kv_format_;  // of the KV slots that only attention reads (SessionOptions::kv)
    const int64_t max_context_;
    const bool window_kv_;  // SessionOptions::window_kv
    const int64_t conv_band_;  // bytes of unfolded patches a Conv2d pass holds (backend option conv_band)
    const bool gdn_scan_;          // the fused GDN path's whole chunks may take the chunked scan (gdn_scan_runs)
    const int64_t gdn_scan_rows_;  // from this many rows a step (backend option gdn)
    const int64_t gdn_scan_heads_;  // for layers of at most this many value heads
    // a GDN layer's short steps in one launch up to this many rows (backend option gdn_core; plan_gdn_core): -1 the
    // device's bound (sycl_be::gdn_core_rows), 0 never
    const int64_t gdn_core_rows_;
    const bool profiling_;
    const std::string timeline_;  // XS_SYCL_TIMELINE
    int runs_ = 0;                // of this program (its first is not on the timeline)
    const bool sync_;  // XS_SYCL_SYNC=1: wait after every op and name the op a device error comes from
    const bool trace_;  // XS_SYCL_TRACE=1 with XS_SYCL_SYNC=1: print every op before it runs
    bool l_dependent_ = false;
    std::vector<std::vector<DType>> dtype_;  // device dtype of every value
    // Fusions (plan_fusions): a fused activation runs inside its single consumer.
    enum class Fused : uint8_t { No, Skip, Alias };  // Skip: not run, no output; Alias: names its input's memory
    std::vector<Fused> fused_;
    std::vector<std::vector<Value>> reads_;  // what each node reads on the device (its inputs, or a fusion's)
    std::vector<int8_t> act_mul_;            // Mul run as act(reads[0]) * reads[1]: the UnaryOp, or -1
    std::vector<int8_t> geglu_;              // Mul run as geglu_gemm (plan_geglu): 1
    std::vector<uint8_t> packed_only_;       // a weight the device holds only packed (settle_packed)
    std::vector<uint8_t> packed_mm_;         // a matmul a packed kernel runs (GeGLU pairs, plan_packed)
    std::vector<uint8_t> conv_xmx_;          // a Conv2d conv_xmx runs (plan_conv_xmx)
    std::vector<char*> conv_w_;              // its packed weights (upload_conv_xmx)
    std::vector<char*> geglu_w_;             // a GeGLU Mul's packed weights
    struct PackedMember {
        int32_t out;  // the node whose value the part writes
        Value weight;
        Value bias;  // node -1: none
        int64_t n;
    };
    enum class PackedKind : uint8_t {
        Packed,       // sycl_be::packed_gemm
        FewParts,     // sycl_be::few_gemm_parts: each output its own dtype
        FewResidual,  // sycl_be::few_gemm_residual: out = r + g * (x @ W^T)
    };
    struct PackedGroup {  // plan_packed
        int32_t lead;     // the output node that runs the launch
        Value x;
        int64_t k;
        sycl_be::PackedEpi epi;  // AccF32, F16 (stores: f16 or f32 by the outputs' dtypes) or GeluF16
        std::vector<PackedMember> parts;
        PackedKind kind = PackedKind::Packed;
        Value r{-1, 0};  // FewResidual: the residual and the gate row
        Value g{-1, 0};
        char* weights = nullptr;  // upload_packed
        sycl_be::FewLayout few;
    };
    std::vector<sycl_be::FewLayout> geglu_few_;  // a few-row GeGLU Mul's layout
    std::vector<int32_t> pk_of_;  // an output node's PackedGroup, or -1
    std::vector<PackedGroup> pk_groups_;
    std::vector<uint8_t> conv_silu_;         // CausalConv that applies the SiLU after it
    std::vector<int32_t> norm_bias_;         // Add run as RmsNorm(node) + bias: the norm node, or -1
    std::vector<uint8_t> norm_shift_;        // LayerNorm run on x + a row, the Add folded in
    struct EwGroup {
        graph::ElementwiseGroup group;
        std::vector<sycl_be::EwStep> steps;  // its ops with their registers
    };
    std::vector<EwGroup> ew_groups_;  // trees of elementwise ops run as one program (plan_elementwise)
    std::vector<int32_t> ew_group_;            // the group a node runs (its root), or -1
    std::vector<int8_t> attn_split_;         // Attention over two-part keys and values: where k2 is in reads_, or -1
    std::vector<int32_t> mm_add_;            // Add run as a GEMM adding into the residual (the MatMul folded in), or -1
    std::vector<std::vector<int32_t>> mm_parts_;  // MatMul whose siblings run in its GEMV: all of them, itself first
    std::vector<int32_t> mm_leader_;         // MatMul run in a sibling's GEMV (mm_parts_): that sibling, or -1
    // A gated MLP's gate and up in one launch with act(gate) * up (plan_glu): the Mul's matmul that runs it, or -1;
    // a MatMul's GLU (its Mul), or -1
    std::vector<int32_t> glu_lead_;
    std::vector<int32_t> glu_of_;
    // Qwen4's gated residual (plan_gated_residual)
    std::vector<int32_t> write_norm_;  // GatedStreamWrite that also writes this RmsNorm's output, or -1
    std::vector<int32_t> norm_at_;     // RmsNorm written by that GatedStreamWrite (not launched itself), or -1
    struct GatedRead {                 // a GatedStreamRead run with its up matmul: out from silu(a d) @ up^T
        Value down;
        float a = 1.0f;
        Value up;
    };
    std::vector<GatedRead> gated_reads_;
    std::vector<int32_t> up_mix_;      // GatedStreamRead run as gated_up_mix: its GatedRead, or -1
    std::vector<uint8_t> gated_down_;  // MatMul leading a gated_down launch past the GEMV's rows (gated_down_group)
    std::vector<int32_t> gated_dense_;  // such a MatMul's f16 matmul of the same x in its launch (the inject), or -1
    std::vector<int32_t> gated_lead_;   // that f16 MatMul's lead, or -1
    struct HalfNormed {                // normed streams in f16 past the GEMV's rows (plan_half_normed)
        int32_t norm, flat, down;
    };
    std::vector<HalfNormed> half_normed_;
    std::vector<MoePlan> moes_;
    std::vector<int32_t> moe_;  // the output node of a block run as moe_block: its MoePlan, or -1
    std::vector<GdnPlan> gdns_;
    std::vector<int32_t> gdn_conv_;   // a CausalConv run as gdn_conv_prep (plan_gdn): its GdnPlan, or -1
    std::vector<int32_t> gdn_;        // a GatedDelta run as gated_delta_rows over that conv's rows: its GdnPlan, or -1
    std::vector<int32_t> norm_gate_;  // a Mul run as rms_norm_gated: the RmsNorm folded in, or -1
    std::vector<int32_t> core_;  // that Mul: its GDN layer's GdnPlan where a short step runs it in one launch, or -1
    std::vector<int32_t> add_norm_;  // an Add whose launch writes the RmsNorm of its sum too: that norm, or -1
    struct SelectorPlan {
        int64_t n = 0, k = 0, r = 0;
    };
    std::vector<SelectorPlan> selectors_;
    std::vector<int32_t> selector_of_;  // an Add run as dflash_selector (plan_dflash_selector): its SelectorPlan, or -1
    std::vector<uint8_t> pair_dot_;     // a ReduceSum run as pair_dot (plan_pair_dot)
    std::vector<uint8_t> gather_dot_;   // a ReduceSum/MatMul run as gather_dot (plan_gather_dot)
    struct MtpPrepPlan {
        int32_t bg_node = -1;
        float eps_e = 0.0f, eps_h = 0.0f;
    };
    std::vector<MtpPrepPlan> mtp_preps_;
    std::vector<int32_t> mtp_prep_of_;  // a Concat run as mtp_prep (plan_mtp_prep): its MtpPrepPlan, or -1
    struct AdainPlan {
        float eps = 1e-5f;
        float leaky_slope = 0.0f;
        int act_kind = 0;  // 0: identity, 1: Snake, 2: LeakyRelu
    };
    std::vector<AdainPlan> adains_;
    std::vector<int32_t> adain_of_;     // an Add/Snake/LeakyRelu run as instance_norm_adain (plan_adain), or -1
    std::vector<std::pair<int64_t, int64_t>> norm_swap_;  // and the head swap its x is read through, or {0, 0}
    std::vector<uint8_t> fixed_fused_;  // by fixed_slot_ index: the slot of a fused launch (SharedFixed::logs)
    std::vector<DeviceBuffer> leaves_;  // constants (weights are the session's: SyclShared)
    std::vector<char*> leaf_ptr_;  // by node index, weights and constants
    std::vector<sycl_be::QuantWeight> leaf_quant_;  // by node index, quantized weights
    std::vector<int64_t> keyed_group_;  // by graph slot: a SparseAttention's group size where it is its indexer's
    std::vector<size_t> kv_slot_;     // the shared KV slot of each of the graph's
    std::vector<size_t> fixed_slot_;  // the shared slot of each conv slot, then each recurrent slot
    size_t conv_states_ = 0;
    bool reads_kv_ = false;   // the program has a KvRead node
    bool writes_kv_ = false;  // the program has a KvCache node
    std::vector<uint8_t> kv_written_;  // 1 for each slot in kv_slot_ that a KvCache writes
    std::map<std::string, std::vector<char>> live_;  // live_for, by the requested outputs
    // Two-stage heads (plan_heads): TopK(1) of a MatMul by a q8 head that sycl_two_stage_head.cpp takes, its x and
    // weight, and the other nodes reading the MatMul (a run asking for them computes the q8 head); per node, the head
    // of a TopK or its MatMul (-1: none). In a run's live nodes (live_for) such a MatMul is kHeadMatMul where the TopK
    // alone reads it: its TopK then runs the two stages where the copy is made and the step's rows take it.
    struct HeadPlan {
        int32_t mm = -1, topk = -1;
        Value x, w;
        int64_t n = 0, k = 0;
        std::vector<int32_t> readers;
    };
    static constexpr char kHeadMatMul = 2;
    std::vector<HeadPlan> heads_;
    std::vector<int32_t> head_of_;
    const std::vector<char>* live_now_ = nullptr;  // the running step's live nodes (launch reads them)
    std::vector<size_t> heads_ran_;                // the running step's heads that ran in two stages
    bool heads_off_ = false;                       // a head's rows the copy did not certify: the q8 head itself
    int64_t head_rows_ = 0, head_misses_ = 0;      // rows taken in two stages, and those it did not certify
    bool rewinding_ = false;  // the running step keeps its conv and recurrent inputs (SharedFixed)
    // A launch over one segment's rows (run_segments): its rows, and the shapes its node reads (segment_shapes).
    const Rows* rows_ = nullptr;
    std::vector<Dims> seg_in_;
    Dims seg_out_;
    // A launch over every segment at once (segment_tables): the node's entries on the device, the step's segments and
    // the most rows one has; the tables, their host copies and where each node's entries start.
    const sycl_be::StateSegment* seg_state_ = nullptr;
    const sycl_be::KvSegment* seg_kv_ = nullptr;
    const sycl_be::AttentionSegment* seg_attn_ = nullptr;
    int64_t seg_count_ = 0, seg_max_tokens_ = 0;
    bool seg_keeps_ = false;  // a segment of the step keeps its conv and recurrent inputs (StateSegment::keep)
    DeviceBuffer seg_tables_;
    HostStaging seg_staging_{q_};  // the tables on their way to seg_tables_
    const sycl_be::StateSegment* seg_states_dev_ = nullptr;
    const sycl_be::KvSegment* seg_kv_dev_ = nullptr;
    const sycl_be::AttentionSegment* seg_attn_dev_ = nullptr;
    std::vector<sycl_be::StateSegment> seg_states_host_;
    std::vector<sycl_be::KvSegment> seg_kv_host_;
    std::vector<sycl_be::AttentionSegment> seg_attn_host_;
    std::vector<int64_t> seg_state_at_, seg_kv_at_, seg_attn_at_;
    std::vector<char> scatter_read_;  // per node: BufferScatter whose [1] i32 output is read or returned
    std::map<std::tuple<int64_t, int64_t, bool>, Plan> plans_;
    // The last run, for fetch: its plan, step, the nodes it launched (null: all), where its outputs' part of the
    // staging starts, and the workspace's use it was.
    struct LastRun {
        const Plan* plan = nullptr;
        Step step;
        const std::vector<char>* live = nullptr;
        size_t staged_at = 0;
        uint64_t use = 0;
    };
    LastRun last_;
    Profile decode_profile_, prefill_profile_;  // XS_SYCL_PROFILE=1: steps of a few tokens, longer ones
    std::set<int64_t> profiled_shapes_;         // step token counts seen (their first run is not profiled)
};

// A session: the shared state and its programs (backend.h).
class SyclSession final : public Session {
public:
    explicit SyclSession(std::unique_ptr<SyclShared> shared) : shared_(std::move(shared)) {}

    SyclShared& shared() { return *shared_; }
    void add(std::unique_ptr<SyclProgram> program) { programs_.push_back(std::move(program)); }

    // SessionOptions::max_step_tokens: the KV cache of the whole context and the arena of the largest step, allocated
    // now, so that a long prompt cannot run out of device memory halfway; refused by name when they do not fit. The
    // step's arena and scratch are the device's workspace (SyclWorkspace), which another session may hold already:
    // the bill counts the larger of the two.
    void reserve(const std::vector<int64_t>& steps, const std::string& device) {
        const auto lock = shared_->workspace->lock();
        const SyclWorkspace& ws = *shared_->workspace;
        const auto step_of = [&](size_t p) { return p < steps.size() ? steps[p] : int64_t{0}; };
        const auto sequences = static_cast<int64_t>(shared_->stored.size());
        struct Bill {
            // A sequence's KV slots that grow with the context, and the others; a step; the sequences.
            // scratch: the workspace's allocation for the largest request, `request`; kv_scratch: the session's own
            // for its largest, `kv_request` (a quantized cache decoded); buffers: persistent row-indexed buffers.
            int64_t growing = 0, fixed = 0, buffers = 0, arena = 0, scratch = 0, request = 0, kv_scratch = 0,
                    kv_request = 0;
            int64_t sequences = 1;
            int64_t staging = 0;  // pinned host memory, not the device's: a step's inputs and outputs (HostStaging)
            std::map<std::string, graph::BufferAttrs> row_buffers;
            int64_t kv() const { return sequences * (growing + fixed); }
            int64_t step() const {  // as the workspace and the kv_scratch allocate them
                return static_cast<int64_t>(SyclWorkspace::arena_allocation(static_cast<size_t>(arena))) + scratch +
                       kv_scratch;
            }
        };
        const auto bill = [&](int64_t context) {
            std::map<size_t, std::pair<int64_t, bool>> slots;
            Bill b;
            b.sequences = sequences;
            for (size_t p = 0; p < programs_.size(); ++p) {
                if (step_of(p) <= 0) continue;
                SyclProgram::Need n = programs_[p]->need(step_of(p), context);
                for (const auto& [slot, need] : n.slots) {  // a slot two programs write: its larger need
                    auto [it, fresh] = slots.emplace(slot, need);
                    if (!fresh) it->second.first = std::max(it->second.first, need.first);
                }
                for (const auto& [label, attrs] : n.buffers) {
                    auto [it, fresh] = b.row_buffers.emplace(label, attrs);
                    XS_CHECK(fresh || (it->second.shape == attrs.shape && it->second.axis == attrs.axis),
                             "sycl: buffer '", label, "' has two shapes across programs");
                }
                b.arena = std::max(b.arena, static_cast<int64_t>(n.arena));
                b.request = std::max(b.request, static_cast<int64_t>(n.scratch));
                b.kv_request = std::max(b.kv_request, static_cast<int64_t>(n.kv_scratch));
                b.staging = std::max(b.staging, static_cast<int64_t>(n.staging));
            }
            for (const auto& [slot, need] : slots) (need.second ? b.growing : b.fixed) += need.first;
            for (const auto& [label, attrs] : b.row_buffers) {
                if (shared_->buffers.count(label) == 0) {
                    b.buffers += numel(attrs.shape) * static_cast<int64_t>(sizeof(float));
                }
            }
            b.scratch = static_cast<int64_t>(SyclWorkspace::scratch_allocation(static_cast<size_t>(b.request)));
            b.kv_scratch = static_cast<int64_t>(GrowingScratch::allocation(static_cast<size_t>(b.kv_request)));
            return b;
        };
        const int64_t context = shared_->max_context;
        const Bill b = bill(context);
        const int64_t largest = *std::max_element(steps.begin(), steps.end());
        const DeviceTally& t = tally(shared_->q.get_device());
        const auto total = static_cast<int64_t>(t.limit);
        const auto held = static_cast<int64_t>(t.bytes.load());  // weights, and what other sessions hold
        const int64_t others = held - ws.bytes();                // all but the workspace
        const auto after = [&](const Bill& x) {  // what the device holds once the bill is reserved
            return others + x.kv() + x.buffers + x.kv_scratch +
                   ws.bytes_with(static_cast<size_t>(x.arena), static_cast<size_t>(x.request));
        };
        const auto refuse = [&](const std::string& why) {
            // The longest context, in steps of 1024 tokens, whose bill fits beside what is held (a step's arena
            // shrinks with the cache it reads).
            int64_t lo = 0, hi = context / 1024;
            while (lo < hi) {
                const int64_t mid = (lo + hi + 1) / 2;
                if (after(bill(mid * 1024)) <= total) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            fail("sycl: a context of ", context, " tokens (--ctx)", sequences > 1 ? str_cat(" in each of ", sequences,
                 " sequences") : "", " does not fit ", device, " (", gib(total), " GiB): ", gib(others),
                 " GiB in use (weights, media encoders), the KV cache ", gib(b.kv()), " GiB (",
                 b.growing / context, " bytes a token)",
                 b.buffers > 0 ? str_cat(", row buffers ", mib(b.buffers), " MiB") : "",
                 ", a step of ", std::min(largest, context), " tokens over it ",
                 gib(b.step()), " GiB", ws.bytes() > 0 ? str_cat(" (the device's step memory, which its other ",
                 "sessions share, holds ", gib(ws.bytes()), " GiB)") : "", why, "; at most ", lo * 1024,
                 " tokens fit (or fewer bytes a token, --kv-dtype i8 or turbo4, or a smaller step, --prefill-chunk)");
        };
        if (after(b) > total) refuse("");
        try {
            for (int64_t q = 0; q < sequences; ++q) {
                shared_->use(q);
                for (size_t p = 0; p < programs_.size(); ++p) {
                    if (step_of(p) > 0) programs_[p]->reserve_kv(step_of(p));
                }
            }
            shared_->use(0);
            for (const auto& [label, attrs] : b.row_buffers) {
                shared_->buffer(attrs, DType::F32, /*persistent=*/true);
            }
            shared_->ensure_arena(static_cast<size_t>(b.arena));
            if (b.request > 0) shared_->get(static_cast<size_t>(b.request));
            if (b.kv_request > 0) shared_->kv_scratch.get(static_cast<size_t>(b.kv_request));
        } catch (const Error& e) {
            refuse(str_cat(" (", e.what(), ")"));
        }
        shared_->staging.ensure(static_cast<size_t>(b.staging));
        log::info("sycl: reserved the KV cache of ", context, " tokens",
                  sequences > 1 ? str_cat(" for each of ", sequences, " sequences") : "", " (", gib(b.kv()),
                  " GiB)", b.buffers > 0 ? str_cat(", row buffers ", mib(b.buffers), " MiB") : "",
                  " and a step's ", gib(b.step()),
                  " GiB (the device's step memory, shared by its sessions: ", gib(ws.bytes()), " GiB); ",
                  gib(total - static_cast<int64_t>(t.bytes.load())), " GiB of ", device, " left; ",
                  mib(static_cast<int64_t>(shared_->staging.bytes())), " MiB of pinned host memory for a step's ",
                  "inputs and outputs");
    }

    // Session::reserve_run: the step memory of a stateless program's largest run that fits, in the workspace.
    int64_t reserve_run(size_t program, int64_t least, int64_t most) override {
        SyclProgram& p = at(program);
        XS_CHECK(p.stateless(), "sycl: reserve_run is for a program without state slots");
        XS_CHECK(least >= 1 && least <= most, "sycl: reserve_run of ", least, " to ", most, " tokens");
        const auto lock = shared_->workspace->lock();
        SyclWorkspace& ws = *shared_->workspace;
        const DeviceTally& t = tally(shared_->q.get_device());
        const auto fits = [&](int64_t tokens) {
            const SyclProgram::Need n = p.need(tokens, tokens);  // a new plan may take a little device memory
            log::debug("sycl: a run of ", tokens, " tokens: arena ", n.arena >> 20, " MiB, scratch ", n.scratch >> 20,
                       " MiB");
            const auto others = static_cast<int64_t>(t.bytes.load()) - ws.bytes();
            return others + ws.bytes_with(n.arena, n.scratch) + kLaterBytes <= static_cast<int64_t>(t.limit);
        };
        if (!fits(least)) return 0;
        int64_t lo = least, hi = most;  // a run's memory grows with its tokens
        while (lo < hi) {
            const int64_t mid = lo + (hi - lo + 1) / 2;
            if (fits(mid)) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        const SyclProgram::Need n = p.need(lo, lo);
        ws.ensure_arena(n.arena);
        if (n.scratch > 0) ws.scratch(n.scratch);
        shared_->staging.ensure(n.staging);
        return lo;
    }

    void run(size_t program, const TensorMap& inputs, TensorMap& outputs, std::span<const std::string> only) override {
        const auto lock = shared_->workspace->lock();
        last_program_ = program;
        at(program).run(inputs, outputs, only);
    }
    // The q4 copies of the programs' two-stage heads: with `on` whatever they take, else where each leaves
    // kHeadReserveBytes of the device beside what the session and the others hold.
    void make_heads(bool on) {
        const auto lock = shared_->workspace->lock();
        int64_t free_bytes = free_device_bytes();
        for (const auto& p : programs_) p->make_heads(free_bytes, on);
    }
    void fetch(std::span<const std::string> names, TensorMap& outputs) override {
        const auto lock = shared_->workspace->lock_reading();
        at(last_program_).fetch(names, outputs);
    }
    int64_t num_cached(size_t program) const override {
        XS_CHECK(program < programs_.size(), "sycl: no program ", program);
        return programs_[program]->cached();
    }
    void reset() override { shared_->reset(); }
    void release_scratch() override {
        const auto lock = shared_->workspace->lock();
        shared_->release_scratch();
    }
    int64_t free_device_bytes() const override {
        const DeviceTally& t = tally(shared_->q.get_device());
        return static_cast<int64_t>(t.limit) - static_cast<int64_t>(t.bytes.load());
    }
    void truncate(size_t program, int64_t n) override {  // a cut inside a short step replays it in the scratch
        const auto lock = shared_->workspace->lock();
        at(program).truncate(n);
    }
    StateSnapshot save_state(size_t program) const override { return at(program).save_state(); }
    void restore_state(size_t program, const StateSnapshot& snapshot) override {
        at(program).restore_state(snapshot);
    }
    void copy_prefix(size_t program, int64_t from, int64_t tokens) override {
        SyclShared& sh = *shared_;
        XS_CHECK(from >= 0 && from < static_cast<int64_t>(sh.stored.size()) && from != sh.current,
                 "sycl: no sequence ", from, " to copy from (", sh.stored.size(), " held, ", sh.current, " current)");
        at(program).copy_prefix(sh.stored[static_cast<size_t>(from)].kv, tokens);
    }
    void use(int64_t sequence) override { shared_->use(sequence); }
    int64_t current_sequence() const override { return shared_->current; }
    void run_segments(size_t program, std::span<const Segment> segments, const TensorMap& inputs, TensorMap& outputs,
                      std::span<const std::string> only) override {
        std::set<int64_t> seen;
        for (const Segment& s : segments) {
            XS_CHECK(s.tokens > 0 && seen.insert(s.sequence).second,
                     "sycl: segments must each be tokens of another sequence");
        }
        XS_CHECK(!segments.empty(), "sycl: a step of no segment");
        const auto lock = shared_->workspace->lock();
        last_program_ = program;
        at(program).run_segments(segments, inputs, outputs, only);
    }

    // Once the programs have declared their slots: the slots of `count` sequences, each empty, its conv and
    // recurrent state in buffers of its own.
    void hold_sequences(int64_t count) {
        XS_CHECK(count >= 1, "sycl: a session of ", count, " sequences");
        SyclShared& sh = *shared_;
        sh.stored.clear();
        sh.stored.resize(static_cast<size_t>(count));
        for (int64_t s = 1; s < count; ++s) {
            SyclShared::Slots& slots = sh.stored[static_cast<size_t>(s)];
            for (const SharedKv& k : sh.kv) {
                SharedKv copy;
                copy.spec = k.spec;
                copy.buf.heads = k.buf.heads;
                copy.buf.row = k.buf.row;
                copy.buf.dtype = k.buf.dtype;
                copy.typed = k.typed;
                copy.attention_only = k.attention_only;
                slots.kv.push_back(std::move(copy));
            }
            for (const SharedFixed& f : sh.fixed) {
                SharedFixed copy;
                copy.conv = f.conv;
                copy.label = f.label;
                copy.state.bytes = f.state.bytes;
                for (DeviceBuffer& b : copy.state.buf) {
                    b = DeviceBuffer(sh.q, f.state.bytes);
                    sh.q.memset(b.get(), 0, f.state.bytes);
                }
                copy.channels = f.channels;
                copy.kernel = f.kernel;
                copy.k_heads = f.k_heads;
                copy.v_heads = f.v_heads;
                copy.key_dim = f.key_dim;
                copy.value_dim = f.value_dim;
                copy.eps = f.eps;
                slots.fixed.push_back(std::move(copy));
            }
        }
        sh.q.wait();
    }

private:
    SyclProgram& at(size_t program) const {
        XS_CHECK(program < programs_.size(), "sycl: no program ", program, " (", programs_.size(), " compiled)");
        return *programs_[program];
    }

    std::unique_ptr<SyclShared> shared_;  // outlives the programs, which refer to it
    std::vector<std::unique_ptr<SyclProgram>> programs_;
    size_t last_program_ = 0;  // the program of the last run (fetch)
};

class SyclBackend final : public Backend {
public:
    SyclBackend() : devices_(gpu_devices()) {}

    std::string_view name() const override { return "sycl"; }

    std::vector<DeviceInfo> devices() const override {
        std::vector<DeviceInfo> out;
        for (size_t i = 0; i < devices_.size(); ++i) {
            DeviceInfo d;
            d.id = str_cat("GPU.", i);
            d.name = devices_[i].get_info<sycl::info::device::name>();
            d.memory_bytes = devices_[i].get_info<sycl::info::device::global_mem_size>();
            d.integrated = integrated_gpu(devices_[i]);
            out.push_back(std::move(d));
        }
        return out;
    }

    std::unique_ptr<Session> compile(std::span<const graph::Graph* const> programs, const WeightStore& weights,
                                     const SessionOptions& options) override {
        XS_CHECK(!programs.empty(), "sycl: compile without a program");
        for (const graph::Graph* graph : programs) graph->validate();
        XS_CHECK(options.rewind_tokens >= 0, "sycl rewind_tokens must not be negative");
        XS_CHECK(options.precision == DType::F16 || options.precision == DType::F32,
                 "sycl session precision must be f16 or f32, got ", dtype_name(options.precision));
        XS_CHECK(options.max_context > 0, "sycl max_context must be positive, got ", options.max_context);
        XS_CHECK(sycl_be::kv_formats_supported(options.kv), "sycl: a KV cache with keys in ",
                 quant::kv_format_name(options.kv.k), " and values in ", quant::kv_format_name(options.kv.v),
                 " is not supported: both take one format, or the keys i8 and the values a turbo format");
        sycl_be::AttentionPlan attention;
        std::string gemv = "auto";
        std::string moe = "auto";
        std::string two_stage = "auto";
        int64_t xmx_rows = -1;
        int64_t xmx_wide = -1;
        int64_t few_rows = -1;
        int64_t tiled_rows = -1;
        bool block_float = false;
        bool w4a8 = false;
        for (const auto& [key, value] : options.extra) {
            if (key == "block") {
                if (value != "auto" && value != "f16")
                    fail("sycl backend option block=", value, " is not one of auto, f16");
                block_float = value == "f16";
                continue;
            }
            if (key == "gemv") {
                if (value != "auto" && value != "vector" && value != "xmx")
                    fail("sycl backend option gemv=", value, " is not one of auto, vector, xmx");
                gemv = value;
                continue;
            }
            if (key == "gdn") {  // the fused Gated DeltaNet path's recurrence (SyclProgram reads it)
                if (value != "auto" && value != "scan" && value != "rows")
                    fail("sycl backend option gdn=", value, " is not one of auto, scan, rows");
                continue;
            }
            if (key == "gdn_core") {  // its short steps in one launch (SyclProgram reads it)
                const bool rows = !value.empty() && value.size() <= 2 &&
                                  value.find_first_not_of("0123456789") == std::string::npos;
                if (value != "auto" && value != "off" && !rows)
                    fail("sycl backend option gdn_core=", value, " is not one of auto, off or a row count");
                continue;
            }
            if (key == "moe") {
                if (value != "auto" && value != "block" && value != "ops")
                    fail("sycl backend option moe=", value, " is not one of auto, block, ops");
                moe = value;
                continue;
            }
            if (key == "two_stage_head") {
                if (value != "auto" && value != "on" && value != "off")
                    fail("sycl backend option two_stage_head=", value, " is not one of auto, on, off");
                two_stage = value;
                continue;
            }
            if (key == "w4a8") {
                if (value != "on" && value != "off")
                    fail("sycl backend option w4a8=", value, " is not one of on, off");
                w4a8 = value == "on";
                continue;
            }
            if (key == "xmx_rows") {
                const bool digits = !value.empty() && value.find_first_not_of("0123456789") == std::string::npos;
                xmx_rows = digits && value.size() <= 2 ? std::stoll(value) : -1;
                if (xmx_rows < sycl_be::kGemvMaxRows || xmx_rows > sycl_be::kXmxMaxRows) {
                    fail("sycl backend option xmx_rows=", value, " is not a row count of ", sycl_be::kGemvMaxRows,
                         " to ", sycl_be::kXmxMaxRows);
                }
                continue;
            }
            if (key == "xmx_wide") {
                const bool digits = !value.empty() && value.find_first_not_of("0123456789") == std::string::npos;
                XS_CHECK(digits && value.size() <= 15, "sycl backend option xmx_wide=", value,
                         " is not a count of weight elements");
                xmx_wide = std::stoll(value);
                continue;
            }
            if (key == "few_rows") {
                const bool digits = !value.empty() && value.find_first_not_of("0123456789") == std::string::npos;
                few_rows = digits && value.size() <= 3 ? std::stoll(value) : -1;
                if (few_rows < 0 || few_rows > sycl_be::kQuantGemmMaxRows) {
                    fail("sycl backend option few_rows=", value, " is not a row count of 0 to ",
                         sycl_be::kQuantGemmMaxRows);
                }
                continue;
            }
            if (key == "tiled_rows") {
                const bool digits = !value.empty() && value.find_first_not_of("0123456789") == std::string::npos;
                XS_CHECK(digits && value.size() <= 6, "sycl backend option tiled_rows=", value, " is not a row count");
                tiled_rows = std::stoll(value);
                continue;
            }
            if (key == "conv_band") {  // bytes of unfolded patches a Conv2d pass holds (SyclProgram reads it)
                const bool digits = !value.empty() && value.find_first_not_of("0123456789") == std::string::npos;
                XS_CHECK(digits && value.size() <= 12 && std::stoll(value) > 0, "sycl backend option conv_band=", value,
                         " is not a byte count");
                continue;
            }
            if (key == "kv_chunk") {  // keys a chunk of a quantized cache on the fused kernel (0: whole)
                const bool digits = !value.empty() && value.find_first_not_of("0123456789") == std::string::npos;
                XS_CHECK(digits && value.size() <= 9, "sycl backend option kv_chunk=", value, " is not a key count");
                attention.kv_chunk = std::stoll(value);
                continue;
            }
            if (key != "attention") {
                fail("sycl does not know backend option '", key,
                     "' (known: attention, block, conv_band, few_rows, gdn, gdn_core, gemv, kv_chunk, moe, tiled_rows, "
                     "two_stage_head, w4a8, xmx_rows, xmx_wide)");
            }
            if (value == "rows") {
                attention.path = sycl_be::AttentionPath::Rows;
            } else if (value == "gemm") {
                attention.path = sycl_be::AttentionPath::Gemm;
            } else if (value == "flash") {
                attention.path = sycl_be::AttentionPath::Flash;
            } else if (value == "paged") {
                attention.path = sycl_be::AttentionPath::Paged;
            } else if (value != "auto") {
                fail("sycl backend option attention=", value, " is not one of auto, rows, gemm, flash, paged");
            }
        }
        XS_CHECK(!devices_.empty(), "sycl: no Level Zero GPU found");
        size_t index = 0;
        if (!options.device.empty() && options.device != "GPU") {
            XS_CHECK(options.device.rfind("GPU.", 0) == 0, "sycl devices are GPU.<n>, got '", options.device, "'");
            index = static_cast<size_t>(std::stoul(options.device.substr(4)));
            XS_CHECK(index < devices_.size(), "sycl: no device ", options.device, " (", devices_.size(), " GPUs)");
        }
        auto it = queues_.find(index);
        if (it == queues_.end()) {
            // A context of this device alone: in the platform's default context (every GPU), device allocations of a
            // large model failed at 14 to 18 GiB of a 24 GiB card with two cards present.
            const sycl::property_list in_order{sycl::property::queue::in_order()};
            const sycl::property_list profiled{sycl::property::queue::in_order(),
                                               sycl::property::queue::enable_profiling()};
            sycl::queue q(sycl::context(devices_[index]), devices_[index],
                          timeline_path().empty() ? in_order : profiled);
            it = queues_.emplace(index, std::move(q)).first;
        }
        attention.xmx = sycl_be::xmx_device(devices_[index]);
        attention.f16_queries = attention.xmx && options.precision == DType::F16;
        attention.compute_units = devices_[index].get_info<sycl::info::device::max_compute_units>();
        attention.local_bytes = static_cast<int64_t>(devices_[index].get_info<sycl::info::device::local_mem_size>());
        if (integrated_gpu(devices_[index])) {
            attention.score_cache = kScoreCacheBytes;
            attention.qsa_decode_rows = 0;
        }
        std::shared_ptr<SyclWorkspace> workspace = workspaces_[index].lock();
        if (workspace == nullptr) {
            workspace = std::make_shared<SyclWorkspace>(it->second);
            workspaces_[index] = workspace;
        }
        auto session = std::make_unique<SyclSession>(
            std::make_unique<SyclShared>(it->second, workspace, options.max_context, options.rewind_tokens));
        const sycl_be::QuantMatmulPlan quant =
            quant_plan(devices_[index], attention, options.precision, gemv, xmx_rows, xmx_wide, few_rows, tiled_rows,
                       block_float, moe, w4a8);
        for (const graph::Graph* graph : programs) {
            session->add(std::make_unique<SyclProgram>(*graph, weights, options, session->shared(), attention, quant));
        }
        session->hold_sequences(options.sequences);
        if (!options.max_step_tokens.empty()) session->reserve(options.max_step_tokens, str_cat("GPU.", index));
        if (two_stage != "off") session->make_heads(two_stage == "on");
        return session;
    }

private:
    std::vector<sycl::device> devices_;
    std::map<size_t, sycl::queue> queues_;  // one in-order queue per device, shared by its sessions
    // The step memory of the device's sessions (SyclWorkspace), while one of them lives.
    std::map<size_t, std::weak_ptr<SyclWorkspace>> workspaces_;
};

}  // namespace

std::unique_ptr<Backend> make_sycl_backend() {
    return std::make_unique<SyclBackend>();
}

size_t sycl_device_bytes() { return g_device_bytes.load(); }

}  // namespace xs
