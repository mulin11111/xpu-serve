#include "backend/cpu_ref/cpu_backend.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <thread>
#include <utility>

#include "backend/cpu_ref/ops.h"
#include "backend/cpu_ref/thread_pool.h"
#include "quant/quant.h"
#include "util/error.h"
#include "util/half.h"

namespace xs {

namespace {

using graph::kL;
using graph::kT;
using graph::Node;
using graph::OpKind;
using graph::Value;

std::string cpu_model_name() {
    std::ifstream cpuinfo("/proc/cpuinfo");
    for (std::string line; std::getline(cpuinfo, line);) {
        if (line.rfind("model name", 0) != 0) continue;
        const size_t colon = line.find(':');
        if (colon != std::string::npos && colon + 2 <= line.size()) return line.substr(colon + 2);
    }
    return "CPU";
}

HostTensor weight_to_f32(const std::string& name, const TensorView& view) {
    HostTensor out(DType::F32, view.shape);
    const auto n = static_cast<size_t>(view.numel());
    switch (view.dtype) {
        case DType::F32:
            std::memcpy(out.raw(), view.data, n * sizeof(float));
            break;
        case DType::F16:
            convert_f16_to_f32(static_cast<const uint16_t*>(view.data), out.data<float>(), n);
            break;
        case DType::BF16:
            convert_bf16_to_f32(static_cast<const uint16_t*>(view.data), out.data<float>(), n);
            break;
        case DType::Q8:
        case DType::Q4:
        case DType::F8:
        case DType::F4:
        case DType::Block:
            quant::read_rows(view, 0, quant::matrix_rows(view.shape), out.data<float>());
            break;
        default:
            fail("cpu-ref: weight '", name, "' has dtype ", dtype_name(view.dtype),
                 "; supported: f32, f16, bf16, q8, q4, f8, f4, block formats");
    }
    return out;
}

HostTensor as_f32(const HostTensor& t) {
    if (t.dtype() == DType::F32) return t;
    return HostTensor::from_vector(DType::F32, t.shape(), t.to_f32());
}

// Float tensors become f32; integer tensors (ids, positions) keep their dtype.
HostTensor normalize_dtype(const HostTensor& t) {
    return is_float(t.dtype()) ? as_f32(t) : t;
}

void check_options(const SessionOptions& options) {
    XS_CHECK(options.device.empty() || options.device == "CPU", "cpu-ref has only device 'CPU', got '", options.device,
             "'");
    XS_CHECK(options.precision == DType::F32 || options.precision == DType::F16,
             "cpu-ref precision must be f32 or f16, got ", dtype_name(options.precision));
    XS_CHECK(options.max_context > 0, "cpu-ref max_context must be positive, got ", options.max_context);
    if (!options.extra.empty()) fail("cpu-ref does not know backend option '", options.extra.begin()->first, "'");
}

// Sizes of the symbolic dims in one run.
struct Step {
    int64_t tokens = 0;  // kT
    int64_t kv_len = 0;  // kL
};

// The state the programs of a session share, by slot label (backend.h).
struct KvSlotState {
    graph::KvSlot spec;
    std::vector<float> k, v;  // [len, heads, head_dim]
    int64_t len = 0;
};
struct FixedSlotState {  // a conv or recurrent slot
    bool conv = false;
    std::string label;
    size_t elements = 0;
    std::vector<float> state;  // committed
    int64_t tokens = 0;        // tokens it summarizes
    // The last step began at `base` tokens (-1: none since a reset) from the state `before`: truncate can undo it
    // whole. When it had at most rewind_tokens tokens (`replay`), its op's inputs are kept too (conv: x, w;
    // recurrent: q, k, v, g, beta), replayed by truncate for a count inside the step.
    int64_t base = -1;
    bool replay = false;
    std::vector<float> before;
    std::vector<HostTensor> inputs;
    float eps = 0.0f;
};
struct SharedState {
    std::vector<KvSlotState> kv;
    std::vector<FixedSlotState> fixed;
};
struct SessionBuffer {
    HostTensor data;
    int axis = 0;
    bool persistent = false;
};
using BufferMap = std::map<std::string, SessionBuffer>;

// Rows of a [outer, rows, inner] view: `count` from `from` of x to `to` of y.
void copy_axis_rows(const HostTensor& x, int64_t from, HostTensor& y, int64_t to, int64_t count, size_t axis) {
    const Dims& xs = x.shape();
    const Dims& ys = y.shape();
    int64_t outer = 1, inner = 1;
    for (size_t d = 0; d < axis; ++d)
        outer *= xs[d];
    for (size_t d = axis + 1; d < xs.size(); ++d)
        inner *= xs[d];
    XS_CHECK(from >= 0 && to >= 0 && count >= 0 && from + count <= xs[axis] && to + count <= ys[axis],
             "cpu-ref: buffer rows [", from, ", ", from + count, ") into [", to, ", ", to + count, ") of ",
             dims_to_string(xs), " and ", dims_to_string(ys));
    const float* src = x.data<float>();
    float* dst = y.data<float>();
    for (int64_t o = 0; o < outer; ++o) {
        std::copy_n(src + (o * xs[axis] + from) * inner, count * inner, dst + (o * ys[axis] + to) * inner);
    }
}

// One program (graph) of a session: its leaves, and which shared slots its slots are.
class CpuProgram {
  public:
    CpuProgram(graph::Graph graph, std::vector<HostTensor> leaves, std::shared_ptr<cpu_ref::ThreadPool> pool,
               SharedState& shared, BufferMap& buffers, int64_t max_context, quant::KvFormats kv,
               int64_t rewind_tokens)
        : graph_(std::move(graph)),
          leaves_(std::move(leaves)),
          last_use_(graph_.nodes().size(), 0),
          pool_(std::move(pool)),
          shared_(shared),
          buffers_(buffers),
          max_context_(max_context),
          kv_format_(kv),
          rewind_tokens_(rewind_tokens) {
        for (const graph::KvSlot& k : graph_.kv_slots()) {
            for (const quant::KvFormat f : {kv_format_.k, kv_format_.v}) {
                XS_CHECK(quant::kv_format_fits(f, k.head_dim), "cpu-ref: KV format ", quant::kv_format_name(f),
                         " needs a head_dim that is a multiple of 128; kv slot '", k.label, "' has ", k.head_dim);
            }
            kv_.push_back(kv_slot(k));
        }
        for (const graph::ConvSlot& c : graph_.conv_slots())
            conv_.push_back(fixed_slot(true, c.label, static_cast<size_t>((c.kernel - 1) * c.channels)));
        for (const graph::RecurrentSlot& r : graph_.recurrent_slots())
            recurrent_.push_back(fixed_slot(false, r.label, static_cast<size_t>(r.heads * r.key_dim * r.value_dim)));
        const auto& nodes = graph_.nodes();
        kv_written_.assign(kv_.size(), 0);
        for (size_t i = 0; i < nodes.size(); ++i) {
            for (const Value& in : nodes[i].inputs)
                last_use_[static_cast<size_t>(in.node)] = i;
            if (nodes[i].kind == OpKind::KvCache) {
                kv_written_[static_cast<size_t>(std::get<graph::KvCacheAttrs>(nodes[i].attrs).slot)] = 1;
                writes_kv_ = true;
            } else if (nodes[i].kind == OpKind::KvRead) {
                reads_kv_ = true;
            }
        }
        for (const auto& out : graph_.outputs())
            last_use_[static_cast<size_t>(out.value.node)] = nodes.size();
    }

    // The outputs named in `only` (all when it is empty) into `outputs`, the others into `held` when not null.
    void run(const TensorMap& inputs, TensorMap& outputs, std::span<const std::string> only, TensorMap* held) {
        const Step step = check_inputs(inputs);
        XS_CHECK(step.kv_len <= max_context_, "cpu-ref: ", step.kv_len, " tokens exceed max_context ", max_context_);
        for (const std::string& name : only) {
            XS_CHECK(std::any_of(graph_.outputs().begin(), graph_.outputs().end(),
                                 [&](const auto& out) { return out.name == name; }),
                     "cpu-ref: the program has no output '", name, "'");
        }
        const auto& nodes = graph_.nodes();
        std::vector<std::vector<HostTensor>> values(nodes.size());
        // Conv and recurrent ops update copies, committed only when the whole step succeeds; a short step keeps its
        // ops' inputs for truncate.
        const bool rewindable = step.tokens <= rewind_tokens_;
        std::vector<std::vector<float>> conv_state, recurrent_state;
        std::vector<std::vector<HostTensor>> conv_inputs(conv_.size()), recurrent_inputs(recurrent_.size());
        for (size_t c : conv_) conv_state.push_back(shared_.fixed[c].state);
        for (size_t r : recurrent_) recurrent_state.push_back(shared_.fixed[r].state);
        const int64_t before = cached();
        try {
            for (size_t i = 0; i < nodes.size(); ++i) {
                values[i] = eval_node(i, values, inputs, step, conv_state, recurrent_state, rewindable ? &conv_inputs : nullptr,
                                      rewindable ? &recurrent_inputs : nullptr);
                check_output_shapes(i, values[i], step);
                for (const Value& in : nodes[i].inputs) {
                    if (last_use_[static_cast<size_t>(in.node)] == i) values[static_cast<size_t>(in.node)].clear();
                }
            }
        } catch (...) {
            for (size_t j = 0; j < kv_.size(); ++j) {
                if (kv_written_[j]) resize_kv(shared_.kv[kv_[j]], before);
            }
            throw;
        }
        for (size_t j = 0; j < kv_.size(); ++j) {
            if (kv_written_[j]) shared_.kv[kv_[j]].len = step.kv_len;
        }
        const auto commit = [&](const std::vector<size_t>& slots, std::vector<std::vector<float>>& states,
                                std::vector<std::vector<HostTensor>>& kept) {
            for (size_t j = 0; j < slots.size(); ++j) {
                FixedSlotState& f = shared_.fixed[slots[j]];
                f.base = f.tokens;
                f.replay = rewindable;
                f.before = std::move(f.state);
                f.inputs = rewindable ? std::move(kept[j]) : std::vector<HostTensor>();
                f.state = std::move(states[j]);
                f.tokens += step.tokens;
            }
        };
        commit(conv_, conv_state, conv_inputs);
        commit(recurrent_, recurrent_state, recurrent_inputs);
        for (const auto& out : graph_.outputs()) {
            const bool asked = only.empty() || std::find(only.begin(), only.end(), out.name) != only.end();
            if (!asked && held == nullptr) continue;
            const HostTensor& t = values[static_cast<size_t>(out.value.node)][static_cast<size_t>(out.value.index)];
            (asked ? outputs : *held)[out.name] =
                is_leaf(nodes[static_cast<size_t>(out.value.node)].kind) ? t.clone() : t;
        }
    }

    bool segmented() const { return graph_.segmented(); }

    // Tokens in the slots this program writes (they agree after every run and truncate).
    int64_t cached() const {
        for (size_t j = 0; j < kv_.size(); ++j) {
            if (kv_written_[j]) return shared_.kv[kv_[j]].len;
        }
        if (!conv_.empty()) return shared_.fixed[conv_[0]].tokens;
        if (!recurrent_.empty()) return shared_.fixed[recurrent_[0]].tokens;
        return 0;
    }

    void truncate(int64_t n) {
        const int64_t have = cached();
        XS_CHECK(n >= 0 && n <= have, "cannot truncate to ", n, " tokens; ", have, " are cached");
        for (const std::vector<size_t>* slots : {&conv_, &recurrent_}) {  // checked first: a refusal changes nothing
            for (size_t i : *slots) {
                const FixedSlotState& f = shared_.fixed[i];
                XS_CHECK(n == f.tokens || n == 0 || (f.base >= 0 && (n == f.base || (f.replay && n > f.base))),
                         "cannot truncate to ", n, " tokens: conv and recurrent state summarize the whole sequence ",
                         "(the last step can be undone whole; a count inside it only when it had up to rewind_tokens ",
                         "tokens)");
            }
        }
        if (writes_kv_) {
            for (size_t j = 0; j < kv_.size(); ++j) {
                if (!kv_written_[j]) continue;
                resize_kv(shared_.kv[kv_[j]], n);
                shared_.kv[kv_[j]].len = n;
            }
        }
        for (const std::vector<size_t>* slots : {&conv_, &recurrent_}) {
            for (size_t i : *slots) rewind(shared_.fixed[i], n);
        }
    }

    // Backend::save_state: this backend keeps every key, so its snapshot is the conv and recurrent state, a part a
    // slot in declaration order.
    StateSnapshot save_state() const {
        StateSnapshot s;
        s.tokens = cached();
        for (const std::vector<size_t>* slots : {&conv_, &recurrent_}) {
            for (size_t i : *slots) {
                const std::vector<float>& st = shared_.fixed[i].state;
                const auto* bytes = reinterpret_cast<const uint8_t*>(st.data());
                s.parts.emplace_back(bytes, bytes + st.size() * sizeof(float));
            }
        }
        return s;
    }

    // Backend::copy_prefix: `from` is the source sequence's slots (this backend keeps every key: all are copied).
    void copy_prefix(const SharedState& from, int64_t tokens) {
        if (reads_kv_) return;
        for (size_t k : kv_) {
            XS_CHECK(from.kv[k].len >= tokens, "cpu-ref: kv slot '", from.kv[k].spec.label, "' of the source holds ",
                     from.kv[k].len, " tokens, ", tokens, " asked");
        }
        for (size_t k : kv_) {
            const KvSlotState& s = from.kv[k];
            KvSlotState& d = shared_.kv[k];
            const auto values = static_cast<size_t>(tokens * s.spec.num_kv_heads * s.spec.head_dim);
            d.k.assign(s.k.begin(), s.k.begin() + static_cast<std::ptrdiff_t>(std::min(values, s.k.size())));
            d.v.assign(s.v.begin(), s.v.begin() + static_cast<std::ptrdiff_t>(std::min(values, s.v.size())));
            d.len = tokens;
        }
    }

    void restore_state(const StateSnapshot& s) {
        XS_CHECK(s.parts.size() == conv_.size() + recurrent_.size(), "cpu-ref: a snapshot of ", s.parts.size(),
                 " slots for a program of ", conv_.size() + recurrent_.size());
        if (!reads_kv_) {
            for (size_t k : kv_) {
                XS_CHECK(shared_.kv[k].len >= s.tokens, "cpu-ref: kv slot '", shared_.kv[k].spec.label, "' holds ",
                         shared_.kv[k].len, " tokens, the snapshot ", s.tokens);
            }
        }
        size_t part = 0;
        for (const std::vector<size_t>* slots : {&conv_, &recurrent_}) {
            for (size_t i : *slots) {
                XS_CHECK(s.parts[part].size() == shared_.fixed[i].state.size() * sizeof(float),
                         "cpu-ref: a snapshot of another program's slots");
                ++part;
            }
        }
        if (!reads_kv_) {
            for (size_t k : kv_) {
                resize_kv(shared_.kv[k], s.tokens);
                shared_.kv[k].len = s.tokens;
            }
        }
        part = 0;
        for (const std::vector<size_t>* slots : {&conv_, &recurrent_}) {
            for (size_t i : *slots) {
                FixedSlotState& f = shared_.fixed[i];
                std::memcpy(f.state.data(), s.parts[part++].data(), f.state.size() * sizeof(float));
                f.tokens = s.tokens;
                f.base = -1;
                f.replay = false;
            }
        }
    }

  private:
    static bool is_leaf(OpKind kind) {
        return kind == OpKind::Input || kind == OpKind::Weight || kind == OpKind::Constant;
    }

    size_t kv_slot(const graph::KvSlot& spec) {
        for (size_t i = 0; i < shared_.kv.size(); ++i) {
            const graph::KvSlot& s = shared_.kv[i].spec;
            if (s.label != spec.label) continue;
            XS_CHECK(s.num_kv_heads == spec.num_kv_heads && s.head_dim == spec.head_dim, "kv slot '", spec.label,
                     "' is declared with two shapes");
            return i;
        }
        shared_.kv.push_back(KvSlotState{spec, {}, {}, 0});
        return shared_.kv.size() - 1;
    }

    size_t fixed_slot(bool conv, const std::string& label, size_t elements) {
        for (size_t i = 0; i < shared_.fixed.size(); ++i) {
            const FixedSlotState& f = shared_.fixed[i];
            if (f.conv != conv || f.label != label) continue;
            XS_CHECK(f.elements == elements, "state slot '", label, "' is declared with two sizes");
            return i;
        }
        FixedSlotState f;
        f.conv = conv;
        f.label = label;
        f.elements = elements;
        f.state.assign(elements, 0.0f);
        shared_.fixed.push_back(std::move(f));
        return shared_.fixed.size() - 1;
    }

    // Brings a conv or recurrent slot to `n` tokens: kept, zeroed, or replayed from the state before the last step.
    void rewind(FixedSlotState& f, int64_t n) const {
        if (n == f.tokens) return;
        if (n == 0) {
            std::fill(f.state.begin(), f.state.end(), 0.0f);
            f.tokens = 0;
            f.base = -1;
            return;
        }
        const int64_t m = n - f.base;  // truncate checked base <= n
        f.state = f.before;
        if (m > 0) {
            std::vector<HostTensor> head;
            for (size_t i = 0; i < f.inputs.size(); ++i) {
                const bool per_token = !(f.conv && i == 1);  // a conv's w is not per token
                head.push_back(per_token ? cpu_ref::slice(f.inputs[i], 0, 0, m) : f.inputs[i]);
            }
            if (f.conv && head.size() == 3) {
                cpu_ref::dynamic_conv(head[0], head[1], head[2], f.state);
            } else if (f.conv) {
                cpu_ref::causal_conv(head[0], head[1], f.state);
            } else {
                cpu_ref::gated_delta(*pool_, head[0], head[1], head[2], head[3], head[4], f.eps, f.state);
            }
        }
        f.tokens = n;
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
            XS_CHECK(known, "input '", name, "' is not a graph input");
        }
        Step step;
        bool have_tokens = false;
        for (const Value& v : graph_inputs) {
            const std::string& name = input_name(v);
            const auto it = inputs.find(name);
            XS_CHECK(it != inputs.end(), "missing graph input '", name, "'");
            const graph::TensorType& type = graph_.type(v);
            const HostTensor& t = it->second;
            XS_CHECK(t.dtype() == type.dtype, "input '", name, "' must be ", dtype_name(type.dtype), ", got ",
                     dtype_name(t.dtype()));
            XS_CHECK(t.rank() == type.shape.size(), "input '", name, "' must have shape ",
                     graph::shape_to_string(type.shape), ", got ", dims_to_string(t.shape()));
            for (size_t d = 0; d < type.shape.size(); ++d) {
                if (type.shape[d] != kT) continue;
                XS_CHECK(!have_tokens || t.dim(d) == step.tokens, "input '", name, "' has ", t.dim(d),
                         " tokens; another input has ", step.tokens);
                step.tokens = t.dim(d);
                have_tokens = true;
            }
        }
        XS_CHECK(!have_tokens || step.tokens >= graph_.min_tokens(), "a run of ", step.tokens,
                 " tokens; this program takes at least ", graph_.min_tokens());
        // A program writing KV extends its written slots by T; one only reading KV sees their length.
        step.kv_len = writes_kv_ ? cached() + step.tokens : (reads_kv_ ? shared_.kv[kv_[0]].len : cached() + step.tokens);
        for (const Value& v : graph_inputs) {
            const HostTensor& t = inputs.at(input_name(v));
            XS_CHECK(t.shape() == resolve(graph_.type(v).shape, step), "input '", input_name(v), "' must have shape ",
                     graph::shape_to_string(graph_.type(v).shape), " (T=", step.tokens, ", L=", step.kv_len, "), got ",
                     dims_to_string(t.shape()));
        }
        return step;
    }

    const std::string& input_name(Value v) const { return std::get<graph::InputAttrs>(graph_.node(v).attrs).name; }

    void check_output_shapes(size_t i, const std::vector<HostTensor>& produced, const Step& step) const {
        const Node& n = graph_.nodes()[i];
        Step s = step;
        if (n.kind == OpKind::KvRead) {
            s.kv_len = shared_.kv[kv_[static_cast<size_t>(std::get<graph::KvCacheAttrs>(n.attrs).slot)]].len;
        }
        for (size_t j = 0; j < n.outputs.size(); ++j) {
            const Dims expected = resolve(n.outputs[j].shape, s);
            XS_CHECK(produced[j].shape() == expected, "node ", i, " (", n.label, ": ", graph::op_name(n.kind),
                     ") produced ", dims_to_string(produced[j].shape()), ", expected ", dims_to_string(expected));
        }
    }

    std::vector<HostTensor> eval_node(size_t i, const std::vector<std::vector<HostTensor>>& values,
                                      const TensorMap& inputs, const Step& step,
                                      std::vector<std::vector<float>>& conv_state,
                                      std::vector<std::vector<float>>& recurrent_state,
                                      std::vector<std::vector<HostTensor>>* conv_inputs,
                                      std::vector<std::vector<HostTensor>>* recurrent_inputs) {
        const Node& n = graph_.nodes()[i];
        const auto in = [&](size_t k) -> const HostTensor& {
            const Value& v = n.inputs[k];
            return values[static_cast<size_t>(v.node)][static_cast<size_t>(v.index)];
        };
        const auto f32 = [&](size_t k) { return as_f32(in(k)); };
        const auto buffer = [&](const graph::BufferAttrs& b, bool persistent) -> HostTensor& {
            auto [it, fresh] = buffers_.try_emplace(b.label);
            if (fresh) {
                it->second.data = HostTensor(DType::F32, b.shape);
                it->second.axis = b.axis;
                it->second.persistent = persistent;
                std::fill_n(it->second.data.data<float>(), it->second.data.numel(), 0.0f);
            }
            XS_CHECK(it->second.data.shape() == b.shape && it->second.axis == b.axis &&
                         it->second.persistent == persistent,
                     "cpu-ref: buffer '", b.label, "' is ", dims_to_string(it->second.data.shape()),
                     " along axis ", it->second.axis, ", node ", i, " takes it as ", dims_to_string(b.shape),
                     " along axis ", b.axis);
            return it->second.data;
        };
        switch (n.kind) {
            case OpKind::BufferWrite: {
                const auto& b = std::get<graph::BufferAttrs>(n.attrs);
                const int32_t* p = in(1).data<int32_t>();
                copy_axis_rows(f32(0), p[0], buffer(b, false), p[2], p[1], static_cast<size_t>(b.axis));
                return {HostTensor::from_vector(DType::I32, {1}, std::vector<int32_t>{0})};
            }
            case OpKind::BufferRead: {
                const auto& b = std::get<graph::BufferAttrs>(n.attrs);
                Dims shape = b.shape;
                shape[static_cast<size_t>(b.axis)] = b.rows;
                HostTensor out(DType::F32, shape);
                copy_axis_rows(buffer(b, false), in(0).data<int32_t>()[0], out, 0, b.rows, static_cast<size_t>(b.axis));
                return {out};
            }
            case OpKind::BufferScatter: {
                const auto& b = std::get<graph::BufferAttrs>(n.attrs);
                const HostTensor x = f32(0);
                const HostTensor& rows = in(1);
                HostTensor& buf = buffer(b, true);
                const int64_t r_count = x.dim(0), dim = b.shape[0], width = buf.numel() / dim;
                const int32_t* idx = rows.data<int32_t>();
                for (int64_t r = 0; r < r_count; ++r) {
                    if (idx[r] < 0) continue;
                    XS_CHECK(idx[r] < dim, "cpu-ref: buffer_scatter '", b.label, "' row ", idx[r], " of ", dim);
                    std::copy_n(x.data<float>() + r * width, width, buf.data<float>() + idx[r] * width);
                }
                return {HostTensor::from_vector(DType::I32, {1}, std::vector<int32_t>{0})};
            }
            case OpKind::BufferGather: {
                const auto& b = std::get<graph::BufferAttrs>(n.attrs);
                const HostTensor& rows = in(0);
                const HostTensor& buf = buffer(b, true);
                const int64_t r_count = rows.dim(0), dim = b.shape[0], width = buf.numel() / dim;
                Dims shape = b.shape;
                shape[0] = r_count;
                HostTensor out(DType::F32, shape);
                const int32_t* idx = rows.data<int32_t>();
                for (int64_t r = 0; r < r_count; ++r) {
                    XS_CHECK(idx[r] >= 0 && idx[r] < dim, "cpu-ref: buffer_gather '", b.label, "' row ", idx[r],
                             " of ", dim);
                    std::copy_n(buf.data<float>() + idx[r] * width, width, out.data<float>() + r * width);
                }
                return {out};
            }
            case OpKind::Input:
                return {normalize_dtype(inputs.at(std::get<graph::InputAttrs>(n.attrs).name))};
            case OpKind::Weight:
            case OpKind::Constant:
                return {leaves_[i]};
            case OpKind::Gather:
                return {cpu_ref::gather(in(0).dtype() == DType::I32 ? in(0) : f32(0), in(1))};
            case OpKind::MatMul:
                return {cpu_ref::matmul(*pool_, f32(0), f32(1))};
            case OpKind::Add:
                return {cpu_ref::add(f32(0), f32(1))};
            case OpKind::Mul:
                return {cpu_ref::mul(f32(0), f32(1))};
            case OpKind::Scale:
                return {cpu_ref::scale(f32(0), std::get<graph::ScaleAttrs>(n.attrs).factor)};
            case OpKind::Tanh:
                return {cpu_ref::tanh(f32(0))};
            case OpKind::GeluTanh:
                return {cpu_ref::gelu_tanh(f32(0))};
            case OpKind::Gelu:
                return {cpu_ref::gelu(f32(0))};
            case OpKind::Softcap:
                return {cpu_ref::softcap(f32(0), std::get<graph::SoftcapAttrs>(n.attrs).cap)};
            case OpKind::Sigmoid:
                return {cpu_ref::sigmoid(f32(0))};
            case OpKind::Silu:
                return {cpu_ref::silu(f32(0))};
            case OpKind::Softplus:
                return {cpu_ref::softplus(f32(0))};
            case OpKind::LeakyRelu:
                return {cpu_ref::leaky_relu(f32(0), std::get<graph::ScaleAttrs>(n.attrs).factor)};
            case OpKind::SignedSqrt:
                return {cpu_ref::signed_sqrt(f32(0), std::get<graph::NormAttrs>(n.attrs).eps)};
            case OpKind::Clamp: {
                const auto& a = std::get<graph::ClampAttrs>(n.attrs);
                return {cpu_ref::clamp(f32(0), a.lo, a.hi)};
            }
            case OpKind::L2Clip: {
                const auto& a = std::get<graph::L2ClipAttrs>(n.attrs);
                return {cpu_ref::l2_clip(f32(0), a.threshold, a.eps)};
            }
            case OpKind::Snake:
                return {cpu_ref::snake(f32(0), f32(1), f32(2), std::get<graph::AxisAttrs>(n.attrs).axis)};
            case OpKind::RmsNorm: {
                const auto& a = std::get<graph::NormAttrs>(n.attrs);
                if (n.inputs.size() == 1) return {cpu_ref::rms_norm(f32(0), nullptr, a.eps, a.axis)};
                const HostTensor weight = f32(1);
                return {cpu_ref::rms_norm(f32(0), &weight, a.eps, a.axis)};
            }
            case OpKind::Reshape:
                return {cpu_ref::reshape(in(0), resolve(std::get<graph::ReshapeAttrs>(n.attrs).shape, step))};
            case OpKind::Slice: {
                const auto& a = std::get<graph::SliceAttrs>(n.attrs);
                return {cpu_ref::slice(in(0), a.axis, a.begin, a.end)};
            }
            case OpKind::Transpose:
                return {cpu_ref::transpose(in(0), std::get<graph::TransposeAttrs>(n.attrs).perm)};
            case OpKind::Rope: {
                // [T, L, H, D] with positions [T, L(, S)]: T * L rows of [H, D].
                const HostTensor x = f32(0);
                const Dims shape = x.shape();
                const int64_t rows = shape.size() == 4 ? shape[0] * shape[1] : shape[0];
                const HostTensor& pos = in(1);
                const bool axial = pos.rank() + 1 == shape.size();
                const HostTensor flat_pos = pos.reshaped(axial ? Dims{rows, pos.shape().back()} : Dims{rows});
                const HostTensor flat_x = x.reshaped({rows, shape[shape.size() - 2], shape.back()});
                const auto& ra = std::get<graph::RopeAttrs>(n.attrs);
                const HostTensor out = cpu_ref::rope(flat_x, flat_pos, f32(2), ra.rotary_dim,
                                                     n.inputs.size() == 4 ? &in(3) : nullptr, ra.interleaved);
                return {out.reshaped(shape)};
            }
            case OpKind::CausalConv: {
                const auto slot = static_cast<size_t>(std::get<graph::StateAttrs>(n.attrs).slot);
                if (conv_inputs != nullptr) (*conv_inputs)[slot] = {f32(0), f32(1)};
                return {cpu_ref::causal_conv(f32(0), f32(1), conv_state[slot])};
            }
            case OpKind::DynamicConv: {
                const auto slot = static_cast<size_t>(std::get<graph::StateAttrs>(n.attrs).slot);
                if (conv_inputs != nullptr) (*conv_inputs)[slot] = {f32(0), f32(1), f32(2)};
                return {cpu_ref::dynamic_conv(f32(0), f32(1), f32(2), conv_state[slot])};
            }
            case OpKind::GatedDelta: {
                const auto& a = std::get<graph::StateAttrs>(n.attrs);
                const auto slot = static_cast<size_t>(a.slot);
                if (recurrent_inputs != nullptr) {
                    (*recurrent_inputs)[slot] = {f32(0), f32(1), f32(2), f32(3), f32(4)};
                    shared_.fixed[recurrent_[slot]].eps = a.qk_l2norm_eps;
                }
                return {cpu_ref::gated_delta(*pool_, f32(0), f32(1), f32(2), f32(3), f32(4), a.qk_l2norm_eps,
                                             recurrent_state[slot])};
            }
            case OpKind::KvCache: {
                auto [k_all, v_all] = append_kv(std::get<graph::KvCacheAttrs>(n.attrs).slot, f32(0), f32(1), step);
                return {std::move(k_all), std::move(v_all)};
            }
            case OpKind::KvRead: {
                const KvSlotState& s = shared_.kv[kv_[static_cast<size_t>(std::get<graph::KvCacheAttrs>(n.attrs).slot)]];
                const Dims shape{s.len, s.spec.num_kv_heads, s.spec.head_dim};
                return {HostTensor::from_vector(DType::F32, shape, s.k), HostTensor::from_vector(DType::F32, shape, s.v)};
            }
            case OpKind::SparseAttention: {
                const bool positioned = n.inputs.size() == 10;  // the rows' positions on several axes
                const HostTensor at = positioned ? f32(8) : HostTensor();
                return {cpu_ref::sparse_attention(*pool_, f32(0), f32(1), f32(2), f32(3), f32(4), f32(5), f32(6),
                                                  f32(7), std::get<graph::SparseAttentionAttrs>(n.attrs),
                                                  positioned ? &at : nullptr, positioned ? &in(9) : nullptr)};
            }
            case OpKind::Attention: {
                const auto& a = std::get<graph::AttentionAttrs>(n.attrs);
                if (in(0).rank() == 4) {  // T * R queries over N * R keys
                    const Dims qs = in(0).shape(), ks = in(1).shape();
                    const auto rows = [](const Dims& d) { return Dims{d[0] * d[1], d[2], d[3]}; };
                    const HostTensor bias = n.inputs.size() == 4 ? f32(3).reshaped({ks[0] * ks[1]}) : HostTensor();
                    const HostTensor out =
                        cpu_ref::attention(*pool_, f32(0).reshaped(rows(qs)), f32(1).reshaped(rows(ks)),
                                           f32(2).reshaped(rows(ks)), a, n.inputs.size() == 4 ? &bias : nullptr);
                    return {out.reshaped(qs)};
                }
                if (a.after_cache) {  // the cache's keys, then the step's: one attention over both
                    HostTensor k_cache = f32(1), v_cache = f32(2);
                    if (a.anchor_only) {
                        const int64_t keep = k_cache.dim(0) - step.tokens + 1;
                        XS_CHECK(keep >= 1 && keep <= k_cache.dim(0), "after_cache anchor_only: invalid keep ", keep,
                                 " for cache len ", k_cache.dim(0), " and step tokens ", step.tokens);
                        k_cache = cpu_ref::slice(k_cache, 0, 0, keep);
                        v_cache = cpu_ref::slice(v_cache, 0, 0, keep);
                    }
                    const HostTensor k = cpu_ref::concat({k_cache, f32(3)}, 0);
                    const HostTensor v = cpu_ref::concat({v_cache, f32(4)}, 0);
                    graph::AttentionAttrs plain = a;
                    plain.after_cache = false;
                    plain.anchor_only = false;
                    if (n.inputs.size() == 5) return {cpu_ref::attention(*pool_, f32(0), k, v, plain)};
                    HostTensor bias(DType::F32, {k.dim(0)});
                    const HostTensor cache_bias = f32(5);
                    std::fill(bias.data<float>(), bias.data<float>() + bias.numel(), 0.0f);
                    std::copy_n(cache_bias.data<float>(), std::min(cache_bias.numel(), k_cache.dim(0)), bias.data<float>());
                    return {cpu_ref::attention(*pool_, f32(0), k, v, plain, &bias)};
                }
                if (a.grouped) return {cpu_ref::attention(*pool_, f32(0), f32(1), f32(2), a, nullptr, &in(3))};
                if (a.reaching) {
                    return {cpu_ref::attention(*pool_, f32(0), f32(1), f32(2), a, nullptr, nullptr, nullptr, nullptr,
                                               &in(3))};
                }
                if (a.rel_extent > 0) {
                    const HostTensor rel = f32(3), sink = f32(4);
                    return {cpu_ref::attention(*pool_, f32(0), f32(1), f32(2), a, nullptr, nullptr, &rel, &sink)};
                }
                if (n.inputs.size() == 4) {
                    const HostTensor bias = f32(3);
                    return {cpu_ref::attention(*pool_, f32(0), f32(1), f32(2), a, &bias)};
                }
                return {cpu_ref::attention(*pool_, f32(0), f32(1), f32(2), a)};
            }
            case OpKind::LayerNorm: {
                const float eps = std::get<graph::NormAttrs>(n.attrs).eps;
                if (n.inputs.size() == 1) return {cpu_ref::layer_norm(f32(0), nullptr, nullptr, eps)};
                const HostTensor w = f32(1), b = f32(2);
                return {cpu_ref::layer_norm(f32(0), &w, &b, eps)};
            }
            case OpKind::GroupNorm: {
                const auto& a = std::get<graph::NormAttrs>(n.attrs);
                return {cpu_ref::group_norm(f32(0), f32(1), f32(2), a.groups, a.eps)};
            }
            case OpKind::BiLstm:
                return {cpu_ref::bilstm(*pool_, f32(0), f32(1), f32(2), f32(3), f32(4), f32(5), f32(6), f32(7),
                                        f32(8))};
            case OpKind::Concat: {
                std::vector<HostTensor> parts;
                for (size_t k = 0; k < n.inputs.size(); ++k)
                    parts.push_back(in(k).dtype() == DType::I32 || in(k).dtype() == DType::I64 ? in(k) : f32(k));
                return {cpu_ref::concat(parts, std::get<graph::AxisAttrs>(n.attrs).axis)};
            }
            case OpKind::Div:
                return {cpu_ref::div(f32(0), f32(1))};
            case OpKind::Softmax:
                return {cpu_ref::softmax(f32(0))};
            case OpKind::TopK: {
                auto [top_values, top_indices] = cpu_ref::topk(f32(0), std::get<graph::TopKAttrs>(n.attrs).k);
                return {std::move(top_values), std::move(top_indices)};
            }
            case OpKind::Sample:
                return {cpu_ref::sample(f32(0), f32(1))};
            case OpKind::Candidates:
                return cpu_ref::candidates(f32(0), f32(1), std::get<graph::TopKAttrs>(n.attrs).k);
            case OpKind::ReduceSum:
                return {cpu_ref::reduce_sum(f32(0), std::get<graph::AxisAttrs>(n.attrs).axis)};
            case OpKind::ExpertMatMul:
                return {cpu_ref::expert_matmul(*pool_, f32(0), f32(1), in(2))};
            case OpKind::SignMatMul:
                return {cpu_ref::sign_matmul(*pool_, f32(0), in(1), f32(2))};
            case OpKind::PrevRow:
                return {cpu_ref::prev_row(f32(0))};
            case OpKind::MhcRoute: {
                const auto& a = std::get<graph::MhcRouteAttrs>(n.attrs);
                if (n.inputs.size() == 2) {
                    const HostTensor bias = f32(1);
                    return cpu_ref::mhc_route(f32(0), &bias, a.streams, a.iterations);
                }
                return cpu_ref::mhc_route(f32(0), nullptr, a.streams, a.iterations);
            }
            case OpKind::Conv2d: {
                const auto& a = std::get<graph::Conv2dAttrs>(n.attrs);
                if (n.inputs.size() == 3) {
                    const HostTensor bias = f32(2);
                    return {cpu_ref::conv2d(*pool_, f32(0), f32(1), &bias, a)};
                }
                return {cpu_ref::conv2d(*pool_, f32(0), f32(1), nullptr, a)};
            }
            case OpKind::StreamMix:
                if (n.inputs.size() == 4) {
                    const HostTensor a = f32(2), y = f32(3);
                    return {cpu_ref::stream_mix(f32(0), f32(1), &a, &y)};
                }
                return {cpu_ref::stream_mix(f32(0), f32(1))};
            case OpKind::GatedStreamRead:
                return {cpu_ref::gated_stream_read(f32(0), f32(1), std::get<graph::GatedStreamAttrs>(n.attrs))};
            case OpKind::GatedStreamWrite:
                return {
                    cpu_ref::gated_stream_write(f32(0), f32(1), f32(2), std::get<graph::GatedStreamAttrs>(n.attrs))};
        }
        fail("cpu-ref: unhandled op ", graph::op_name(n.kind));
    }

    // Appends this step's k, v ([T, Hkv, D]) to the slot and returns the full [L, Hkv, D] tensors.
    std::pair<HostTensor, HostTensor> append_kv(int slot, const HostTensor& k, const HostTensor& v, const Step& step) {
        KvSlotState& state = shared_.kv[kv_[static_cast<size_t>(slot)]];
        const graph::KvSlot& s = state.spec;
        const auto row = static_cast<size_t>(s.num_kv_heads * s.head_dim);
        state.k.resize(static_cast<size_t>(step.kv_len) * row);
        state.v.resize(static_cast<size_t>(step.kv_len) * row);
        const size_t past = static_cast<size_t>(step.kv_len - step.tokens) * row;
        std::copy(k.data<float>(), k.data<float>() + k.numel(), state.k.begin() + static_cast<std::ptrdiff_t>(past));
        std::copy(v.data<float>(), v.data<float>() + v.numel(), state.v.begin() + static_cast<std::ptrdiff_t>(past));
        const int64_t rows = k.numel() / s.head_dim;
        quant::round_trip_kv(kv_format_.k, state.k.data() + past, rows, s.head_dim);
        quant::round_trip_kv(kv_format_.v, state.v.data() + past, rows, s.head_dim);
        const Dims shape{step.kv_len, s.num_kv_heads, s.head_dim};
        return {HostTensor::from_vector(DType::F32, shape, state.k),
                HostTensor::from_vector(DType::F32, shape, state.v)};
    }

    static void resize_kv(KvSlotState& s, int64_t tokens) {
        const auto size = static_cast<size_t>(tokens * s.spec.num_kv_heads * s.spec.head_dim);
        s.k.resize(std::min(size, s.k.size()));
        s.v.resize(std::min(size, s.v.size()));
    }

    const graph::Graph graph_;
    const std::vector<HostTensor> leaves_;  // f32 weights and normalized constants by node index; empty otherwise
    std::vector<size_t> last_use_;          // index of the last node reading each node; outputs live to the end
    const std::shared_ptr<cpu_ref::ThreadPool> pool_;
    SharedState& shared_;
    BufferMap& buffers_;
    const int64_t max_context_;
    const quant::KvFormats kv_format_;  // the cache holds each appended row as the value its format stores
    const int64_t rewind_tokens_;
    bool reads_kv_ = false;               // the program has a KvRead node
    bool writes_kv_ = false;              // the program has a KvCache node
    std::vector<uint8_t> kv_written_;     // 1 for each slot in kv_ that a KvCache writes
    std::vector<size_t> kv_, conv_, recurrent_;  // the shared slot of each of the graph's slots
};

class CpuSession final : public Session {
  public:
    CpuSession() = default;

    void add(std::unique_ptr<CpuProgram> program) { programs_.push_back(std::move(program)); }
    SharedState& shared() { return shared_; }
    BufferMap& buffers() { return buffers_; }

    void run(size_t program, const TensorMap& inputs, TensorMap& outputs, std::span<const std::string> only) override {
        held_.clear();  // cpu-ref computes every output: the ones not asked for are kept for fetch
        at(program).run(inputs, outputs, only, &held_);
    }
    int64_t num_cached(size_t program) const override {
        XS_CHECK(program < programs_.size(), "cpu-ref: no program ", program);
        return programs_[program]->cached();
    }
    void reset() override {
        for (KvSlotState& k : shared_.kv) {
            k.k.clear();
            k.v.clear();
            k.len = 0;
        }
        for (FixedSlotState& f : shared_.fixed) {
            std::fill(f.state.begin(), f.state.end(), 0.0f);
            f.tokens = 0;
            f.base = -1;
        }
    }
    void truncate(size_t program, int64_t n) override { at(program).truncate(n); }
    StateSnapshot save_state(size_t program) const override { return at(program).save_state(); }
    void restore_state(size_t program, const StateSnapshot& snapshot) override {
        at(program).restore_state(snapshot);
    }
    void copy_prefix(size_t program, int64_t from, int64_t tokens) override {
        XS_CHECK(from >= 0 && from < static_cast<int64_t>(stored_.size()) && from != current_, "cpu-ref: no sequence ",
                 from, " to copy from (", stored_.size(), " held, ", current_, " current)");
        at(program).copy_prefix(stored_[static_cast<size_t>(from)], tokens);
    }
    int64_t current_sequence() const override { return current_; }
    void release_scratch() override {
        for (auto it = buffers_.begin(); it != buffers_.end();) {
            it = it->second.persistent ? std::next(it) : buffers_.erase(it);
        }
    }
    // A step over several sequences runs their segments one after another: the definition of such a step.
    void run_segments(size_t program, std::span<const Segment> segments, const TensorMap& inputs, TensorMap& outputs,
                      std::span<const std::string> only) override {
        XS_CHECK(at(program).segmented(), "cpu-ref: program ", program, " does not allow segments");
        Session::run_segments(program, segments, inputs, outputs, only);
    }
    void use(int64_t sequence) override {
        XS_CHECK(sequence >= 0 && sequence < static_cast<int64_t>(stored_.size()), "cpu-ref: no sequence ", sequence,
                 " (", stored_.size(), " held)");
        if (sequence == current_) return;
        stored_[static_cast<size_t>(current_)] = std::move(shared_);
        shared_ = std::move(stored_[static_cast<size_t>(sequence)]);
        current_ = sequence;
    }
    // Once the programs have declared their slots: the slots of `count` sequences, each empty.
    void hold_sequences(int64_t count) {
        XS_CHECK(count >= 1, "cpu-ref: a session of ", count, " sequences");
        stored_.assign(static_cast<size_t>(count), shared_);
    }

  private:
    CpuProgram& at(size_t program) const {
        XS_CHECK(program < programs_.size(), "cpu-ref: no program ", program, " (", programs_.size(), " compiled)");
        return *programs_[program];
    }

    SharedState shared_;  // the current sequence's; before the programs, which refer to it
    BufferMap buffers_;   // session-wide buffers, by label (never swapped on use())
    std::vector<SharedState> stored_;  // by sequence; the current one's moved into shared_
    int64_t current_ = 0;
    std::vector<std::unique_ptr<CpuProgram>> programs_;
};

class CpuBackend final : public Backend {
  public:
    CpuBackend()
        : pool_(std::make_shared<cpu_ref::ThreadPool>(std::max(1u, std::thread::hardware_concurrency()) - 1)) {}

    std::string_view name() const override { return "cpu-ref"; }

    std::vector<DeviceInfo> devices() const override { return {DeviceInfo{"CPU", cpu_model_name(), 0, false}}; }

    // Computation is always f32 whatever options.precision says: this backend is the accuracy oracle.
    std::unique_ptr<Session> compile(std::span<const graph::Graph* const> programs, const WeightStore& weights,
                                     const SessionOptions& options) override {
        check_options(options);
        XS_CHECK(!programs.empty(), "cpu-ref: compile without a program");
        auto session = std::make_unique<CpuSession>();
        for (const graph::Graph* graph : programs) {
            graph->validate();
            const auto& nodes = graph->nodes();
            std::vector<HostTensor> leaves(nodes.size());
            for (size_t i = 0; i < nodes.size(); ++i) {
                const Node& n = nodes[i];
                if (n.kind == OpKind::Weight) {
                    const std::string& name = std::get<graph::WeightAttrs>(n.attrs).name;
                    const TensorView& view = weights.get(name);
                    XS_CHECK(view.shape == n.outputs[0].shape, "weight '", name, "' has shape ",
                             dims_to_string(view.shape), " but the graph was built for ",
                             dims_to_string(n.outputs[0].shape));
                    leaves[i] = weight_to_f32(name, view);
                } else if (n.kind == OpKind::Constant) {
                    leaves[i] = normalize_dtype(std::get<graph::ConstantAttrs>(n.attrs).value);
                }
            }
            session->add(std::make_unique<CpuProgram>(*graph, std::move(leaves), pool_, session->shared(),
                                                      session->buffers(), options.max_context, options.kv,
                                                      options.rewind_tokens));
        }
        session->hold_sequences(options.sequences);
        return session;
    }

  private:
    std::shared_ptr<cpu_ref::ThreadPool> pool_;
};

}  // namespace

std::unique_ptr<Backend> make_cpu_ref_backend() {
    return std::make_unique<CpuBackend>();
}

}  // namespace xs
