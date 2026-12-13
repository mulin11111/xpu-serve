#include "graph/graph.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <set>
#include <sstream>

#include "util/error.h"

namespace xs::graph {

std::string dim_to_string(int64_t d) {
    if (d == kT) return "T";
    if (d == kL) return "L";
    return std::to_string(d);
}

std::string shape_to_string(const Dims& dims) {
    std::string s = "[";
    for (size_t i = 0; i < dims.size(); ++i) {
        if (i) s += ", ";
        s += dim_to_string(dims[i]);
    }
    return s + "]";
}

std::string_view op_name(OpKind kind) {
    switch (kind) {
        case OpKind::Input: return "Input";
        case OpKind::Weight: return "Weight";
        case OpKind::Constant: return "Constant";
        case OpKind::Gather: return "Gather";
        case OpKind::MatMul: return "MatMul";
        case OpKind::Add: return "Add";
        case OpKind::Mul: return "Mul";
        case OpKind::Scale: return "Scale";
        case OpKind::Tanh: return "Tanh";
        case OpKind::GeluTanh: return "GeluTanh";
        case OpKind::Gelu: return "Gelu";
        case OpKind::Softcap: return "Softcap";
        case OpKind::Sigmoid: return "Sigmoid";
        case OpKind::Silu: return "Silu";
        case OpKind::Softplus: return "Softplus";
        case OpKind::LeakyRelu: return "LeakyRelu";
        case OpKind::Clamp: return "Clamp";
        case OpKind::SignedSqrt: return "SignedSqrt";
        case OpKind::RmsNorm: return "RmsNorm";
        case OpKind::Reshape: return "Reshape";
        case OpKind::Slice: return "Slice";
        case OpKind::Transpose: return "Transpose";
        case OpKind::Rope: return "Rope";
        case OpKind::KvCache: return "KvCache";
        case OpKind::KvRead: return "KvRead";
        case OpKind::Attention: return "Attention";
        case OpKind::CausalConv: return "CausalConv";
        case OpKind::GatedDelta: return "GatedDelta";
        case OpKind::Div: return "Div";
        case OpKind::Softmax: return "Softmax";
        case OpKind::TopK: return "TopK";
        case OpKind::ReduceSum: return "ReduceSum";
        case OpKind::ExpertMatMul: return "ExpertMatMul";
        case OpKind::SignMatMul: return "SignMatMul";
        case OpKind::PrevRow: return "PrevRow";
        case OpKind::LayerNorm: return "LayerNorm";
        case OpKind::Concat: return "Concat";
        case OpKind::MhcRoute: return "MhcRoute";
        case OpKind::Conv2d: return "Conv2d";
        case OpKind::StreamMix: return "StreamMix";
        case OpKind::L2Clip: return "L2Clip";
        case OpKind::DynamicConv: return "DynamicConv";
        case OpKind::BufferWrite: return "BufferWrite";
        case OpKind::BufferRead: return "BufferRead";
        case OpKind::BufferScatter: return "BufferScatter";
        case OpKind::BufferGather: return "BufferGather";
        case OpKind::Snake: return "Snake";
        case OpKind::Sample: return "Sample";
        case OpKind::Candidates: return "Candidates";
        case OpKind::BiLstm: return "BiLstm";
        case OpKind::GroupNorm: return "GroupNorm";
        case OpKind::SparseAttention: return "SparseAttention";
        case OpKind::GatedStreamRead: return "GatedStreamRead";
        case OpKind::GatedStreamWrite: return "GatedStreamWrite";
    }
    return "?";
}

namespace {

bool is_symbol(int64_t d) { return d == kT || d == kL; }
bool is_int(DType t) { return t == DType::I32 || t == DType::I64; }

// Static product and multiset of symbols of a shape.
std::pair<int64_t, std::multiset<int64_t>> split_shape(const Dims& dims) {
    int64_t product = 1;
    std::multiset<int64_t> symbols;
    for (int64_t d : dims) {
        if (is_symbol(d)) {
            symbols.insert(d);
        } else {
            product *= d;
        }
    }
    return {product, symbols};
}

}  // namespace

const Node& Graph::node(Value v) const {
    XS_CHECK(v.node >= 0 && static_cast<size_t>(v.node) < nodes_.size(), "invalid value (node ", v.node, ")");
    return nodes_[static_cast<size_t>(v.node)];
}

const TensorType& Graph::type(Value v) const {
    const Node& n = node(v);
    XS_CHECK(v.index >= 0 && static_cast<size_t>(v.index) < n.outputs.size(), "node ", v.node, " has no output ",
             v.index);
    return n.outputs[static_cast<size_t>(v.index)];
}

std::string Graph::where(Value v) const {
    const Node& n = node(v);
    return str_cat("node ", v.node, " (", n.label.empty() ? "-" : n.label, ": ", op_name(n.kind), ")");
}

Value Graph::add_node(OpKind kind, std::vector<Value> inputs, Attrs attrs, std::vector<TensorType> outputs,
                      std::string_view what) {
    for (const Value& in : inputs) (void)type(in);  // validates references
    Node n;
    n.kind = kind;
    n.inputs = std::move(inputs);
    n.attrs = std::move(attrs);
    n.outputs = std::move(outputs);
    n.label = scope_;
    if (!what.empty()) n.label += (n.label.empty() ? "" : ".") + std::string(what);
    nodes_.push_back(std::move(n));
    return Value{static_cast<int32_t>(nodes_.size() - 1), 0};
}

void Graph::set_min_tokens(int64_t tokens) {
    XS_CHECK(tokens >= 1, "a graph's least tokens a run must be at least 1, got ", tokens);
    min_tokens_ = tokens;
}

Graph Graph::rewritten(const Rewrite& after) const {
    Graph out;
    out.kv_slots_ = kv_slots_;
    out.conv_slots_ = conv_slots_;
    out.recurrent_slots_ = recurrent_slots_;
    out.segmented_ = segmented_;
    out.min_tokens_ = min_tokens_;
    std::vector<std::vector<Value>> map(nodes_.size());  // each node's outputs in the copy
    for (size_t i = 0; i < nodes_.size(); ++i) {
        const Node& n = nodes_[i];
        Node copy = n;
        for (Value& in : copy.inputs) in = map[static_cast<size_t>(in.node)][static_cast<size_t>(in.index)];
        out.nodes_.push_back(std::move(copy));
        const auto at = static_cast<int32_t>(out.nodes_.size() - 1);
        for (size_t k = 0; k < n.outputs.size(); ++k) map[i].push_back(Value{at, static_cast<int32_t>(k)});
        if (n.outputs.empty()) continue;
        out.scope_ = n.label;
        map[i][0] = after(out, n, map[i][0]);
        out.scope_.clear();
    }
    for (const GraphOutput& o : outputs_) {
        out.outputs_.push_back({o.name, map[static_cast<size_t>(o.value.node)][static_cast<size_t>(o.value.index)]});
    }
    return out;
}

std::string Graph::cut_input(Value v) { return str_cat("cut.", v.node, ".", v.index); }

Graph Graph::extracted(const std::vector<GraphOutput>& outputs, const WeightStore* weights, int32_t from) const {
    const auto leaf = [&](int32_t n) {
        const OpKind k = nodes_[static_cast<size_t>(n)].kind;
        return k == OpKind::Input || k == OpKind::Weight || k == OpKind::Constant;
    };
    std::vector<char> need(nodes_.size(), 0);
    std::set<std::pair<int32_t, int32_t>> cut;  // values computed before `from` that the copy reads
    std::vector<int32_t> open;
    for (const GraphOutput& o : outputs) {
        XS_CHECK(o.value.node >= 0 && static_cast<size_t>(o.value.node) < nodes_.size(), "extracted: output '", o.name,
                 "' is not a value of this graph");
        XS_CHECK(o.value.node >= from || leaf(o.value.node), "extracted: output '", o.name, "' is computed before ",
                 "node ", from);
        open.push_back(o.value.node);
    }
    while (!open.empty()) {
        const int32_t n = open.back();
        open.pop_back();
        if (need[static_cast<size_t>(n)]) continue;
        need[static_cast<size_t>(n)] = 1;
        for (const Value& in : nodes_[static_cast<size_t>(n)].inputs) {
            if (in.node < from && !leaf(in.node)) {
                cut.emplace(in.node, in.index);
            } else {
                open.push_back(in.node);
            }
        }
    }
    Graph out;
    out.min_tokens_ = min_tokens_;
    std::vector<int32_t> map(nodes_.size(), -1);
    std::map<std::pair<int32_t, int32_t>, Value> fed;  // a cut value -> its input in the copy
    for (const auto& [node, index] : cut) {
        const TensorType& t = nodes_[static_cast<size_t>(node)].outputs[static_cast<size_t>(index)];
        Node in;
        in.kind = OpKind::Input;
        in.attrs = InputAttrs{cut_input(Value{node, index})};
        in.outputs = {t};
        in.label = cut_input(Value{node, index});
        out.nodes_.push_back(std::move(in));
        fed[{node, index}] = Value{static_cast<int32_t>(out.nodes_.size() - 1), 0};
    }
    std::map<int, int> kv, conv, recurrent;  // old slot -> new
    const auto renumber = [](std::map<int, int>& slots, int old, auto& list, const auto& source) {
        auto [it, added] = slots.emplace(old, static_cast<int>(list.size()));
        if (added) list.push_back(source[static_cast<size_t>(old)]);
        return it->second;
    };
    for (size_t i = 0; i < nodes_.size(); ++i) {
        if (!need[i]) continue;
        Node copy = nodes_[i];
        for (Value& in : copy.inputs) {
            if (const auto it = fed.find({in.node, in.index}); it != fed.end()) {
                in = it->second;
            } else {
                in.node = map[static_cast<size_t>(in.node)];
            }
        }
        if (copy.kind == OpKind::KvCache || copy.kind == OpKind::KvRead) {
            int& slot = std::get<KvCacheAttrs>(copy.attrs).slot;
            slot = renumber(kv, slot, out.kv_slots_, kv_slots_);
        } else if (copy.kind == OpKind::CausalConv || copy.kind == OpKind::DynamicConv) {
            int& slot = std::get<StateAttrs>(copy.attrs).slot;
            slot = renumber(conv, slot, out.conv_slots_, conv_slots_);
        } else if (copy.kind == OpKind::GatedDelta) {
            int& slot = std::get<StateAttrs>(copy.attrs).slot;
            slot = renumber(recurrent, slot, out.recurrent_slots_, recurrent_slots_);
        } else if (copy.kind == OpKind::Weight && weights != nullptr) {
            const std::string& name = std::get<WeightAttrs>(copy.attrs).name;
            const TensorView& v = weights->get(name);
            XS_CHECK(v.shape == copy.outputs[0].shape, "extracted: weight '", name, "' is stored as ",
                     shape_to_string(v.shape), ", the graph reads ", shape_to_string(copy.outputs[0].shape));
            copy.outputs[0].dtype = v.dtype;
        }
        out.nodes_.push_back(std::move(copy));
        map[i] = static_cast<int32_t>(out.nodes_.size() - 1);
    }
    for (const GraphOutput& o : outputs) {
        out.outputs_.push_back({o.name, Value{map[static_cast<size_t>(o.value.node)], o.value.index}});
    }
    return out;
}

std::vector<char> Graph::weight_only() const {
    std::vector<char> fixed(nodes_.size(), 0);
    for (size_t i = 0; i < nodes_.size(); ++i) {
        const Node& n = nodes_[i];
        switch (n.kind) {
            case OpKind::Weight:
            case OpKind::Constant:
                fixed[i] = 1;
                continue;
            case OpKind::Input:
            case OpKind::KvCache:
            case OpKind::KvRead:
            case OpKind::CausalConv:
            case OpKind::DynamicConv:
            case OpKind::GatedDelta:
            case OpKind::BufferWrite:
            case OpKind::BufferRead:
            case OpKind::BufferScatter:
            case OpKind::BufferGather:
                continue;
            default:
                fixed[i] = std::all_of(n.inputs.begin(), n.inputs.end(),
                                       [&](const Value& v) { return fixed[static_cast<size_t>(v.node)] != 0; });
        }
    }
    return fixed;
}

Graph Graph::part(std::span<const int32_t> nodes, const std::vector<GraphOutput>& outputs) const {
    const std::vector<char> fixed = weight_only();
    const auto copied = [&](int32_t n) {  // a node a part copies rather than takes or is fed
        return fixed[static_cast<size_t>(n)] != 0 || nodes_[static_cast<size_t>(n)].kind == OpKind::Input;
    };
    std::vector<char> take(nodes_.size(), 0);
    for (size_t i = 0; i < nodes.size(); ++i) {
        const int32_t n = nodes[i];
        XS_CHECK(n >= 0 && static_cast<size_t>(n) < nodes_.size() && (i == 0 || n > nodes[i - 1]), "part: node ", n,
                 " is not a node of the graph in order");
        XS_CHECK(!copied(n), "part: ", where(Value{n, 0}), " is a leaf or computed from weights alone");
        take[static_cast<size_t>(n)] = 1;
    }
    std::vector<char> copy(nodes_.size(), 0);
    std::set<std::pair<int32_t, int32_t>> cut;  // values the part is fed
    std::vector<int32_t> open;
    const auto read = [&](Value v) {
        if (take[static_cast<size_t>(v.node)]) return;
        if (copied(v.node)) {
            open.push_back(v.node);
        } else {
            cut.emplace(v.node, v.index);
        }
    };
    for (const int32_t n : nodes) {
        for (const Value& in : nodes_[static_cast<size_t>(n)].inputs) read(in);
    }
    for (const GraphOutput& o : outputs) {
        XS_CHECK(o.value.node >= 0 && static_cast<size_t>(o.value.node) < nodes_.size() &&
                     (take[static_cast<size_t>(o.value.node)] || copied(o.value.node)),
                 "part: output '", o.name, "' is computed by none of its nodes");
        read(o.value);
    }
    while (!open.empty()) {  // weight_only nodes read only such nodes and leaves
        const int32_t n = open.back();
        open.pop_back();
        if (copy[static_cast<size_t>(n)]) continue;
        copy[static_cast<size_t>(n)] = 1;
        for (const Value& in : nodes_[static_cast<size_t>(n)].inputs) open.push_back(in.node);
    }
    Graph out;
    out.segmented_ = segmented_;
    out.min_tokens_ = min_tokens_;
    std::map<std::pair<int32_t, int32_t>, Value> fed;
    for (const auto& [node, index] : cut) {
        Node in;
        in.kind = OpKind::Input;
        in.attrs = InputAttrs{cut_input(Value{node, index})};
        in.outputs = {nodes_[static_cast<size_t>(node)].outputs[static_cast<size_t>(index)]};
        in.label = cut_input(Value{node, index});
        out.nodes_.push_back(std::move(in));
        fed[{node, index}] = Value{static_cast<int32_t>(out.nodes_.size() - 1), 0};
    }
    std::vector<int32_t> map(nodes_.size(), -1);
    std::map<int, int> kv, conv, recurrent;  // old slot -> new
    const auto renumber = [](std::map<int, int>& slots, int old, auto& list, const auto& source) {
        auto [it, added] = slots.emplace(old, static_cast<int>(list.size()));
        if (added) list.push_back(source[static_cast<size_t>(old)]);
        return it->second;
    };
    for (size_t i = 0; i < nodes_.size(); ++i) {
        if (!take[i] && !copy[i]) continue;
        Node node = nodes_[i];
        for (Value& in : node.inputs) {
            if (const auto it = fed.find({in.node, in.index}); it != fed.end()) {
                in = it->second;
            } else {
                in.node = map[static_cast<size_t>(in.node)];
            }
        }
        if (node.kind == OpKind::KvCache || node.kind == OpKind::KvRead) {
            int& slot = std::get<KvCacheAttrs>(node.attrs).slot;
            slot = renumber(kv, slot, out.kv_slots_, kv_slots_);
        } else if (node.kind == OpKind::CausalConv || node.kind == OpKind::DynamicConv) {
            int& slot = std::get<StateAttrs>(node.attrs).slot;
            slot = renumber(conv, slot, out.conv_slots_, conv_slots_);
        } else if (node.kind == OpKind::GatedDelta) {
            int& slot = std::get<StateAttrs>(node.attrs).slot;
            slot = renumber(recurrent, slot, out.recurrent_slots_, recurrent_slots_);
        }
        out.nodes_.push_back(std::move(node));
        map[i] = static_cast<int32_t>(out.nodes_.size() - 1);
    }
    for (const GraphOutput& o : outputs) {
        out.outputs_.push_back({o.name, Value{map[static_cast<size_t>(o.value.node)], o.value.index}});
    }
    return out;
}

Graph::Scope::Scope(Graph& g, std::string_view name) : g_(g), prev_size_(g.scope_.size()) {
    if (!g_.scope_.empty()) g_.scope_ += '.';
    g_.scope_ += name;
}

Graph::Scope::~Scope() { g_.scope_.resize(prev_size_); }

Value Graph::input(const std::string& name, DType dtype, Dims shape) {
    for (const Node& n : nodes_) {
        if (n.kind == OpKind::Input && std::get<InputAttrs>(n.attrs).name == name) fail("duplicate graph input '", name, "'");
    }
    for (int64_t d : shape) XS_CHECK(d >= 0 || is_symbol(d), "input '", name, "' has invalid dim ", d);
    return add_node(OpKind::Input, {}, InputAttrs{name}, {TensorType{dtype, std::move(shape)}}, name);
}

Value Graph::weight(const WeightStore& store, const std::string& name) {
    for (size_t i = 0; i < nodes_.size(); ++i) {  // one node per weight, so backends upload it once
        const Node& n = nodes_[i];
        if (n.kind == OpKind::Weight && std::get<WeightAttrs>(n.attrs).name == name) {
            return Value{static_cast<int32_t>(i), 0};
        }
    }
    const TensorView& t = store.get(name);
    Node n;
    n.kind = OpKind::Weight;
    n.attrs = WeightAttrs{name};
    n.outputs = {TensorType{t.dtype, t.shape}};
    n.label = name;
    nodes_.push_back(std::move(n));
    return Value{static_cast<int32_t>(nodes_.size() - 1), 0};
}

Value Graph::constant(HostTensor value) {
    XS_CHECK(!value.empty(), "constant without data");
    TensorType t{value.dtype(), value.shape()};
    return add_node(OpKind::Constant, {}, ConstantAttrs{std::move(value)}, {std::move(t)}, "const");
}

Value Graph::gather(Value table, Value ids) {
    const TensorType& tt = type(table);
    const TensorType& it = type(ids);
    XS_CHECK(tt.shape.size() == 2, "gather table must be 2-D, got ", shape_to_string(tt.shape), " at ", where(table));
    XS_CHECK(!it.shape.empty() && is_int(it.dtype), "gather ids must be an integer tensor, got ", dtype_name(it.dtype),
             shape_to_string(it.shape));
    XS_CHECK(!is_int(tt.dtype) || tt.dtype == DType::I32, "an integer gather table must be i32, got ",
             dtype_name(tt.dtype), " at ", where(table));
    const DType out = tt.dtype == DType::I32 ? DType::I32 : DType::F32;
    Dims shape = it.shape;
    shape.push_back(tt.shape[1]);
    return add_node(OpKind::Gather, {table, ids}, {}, {TensorType{out, std::move(shape)}}, "gather");
}

Value Graph::matmul(Value x, Value w) {
    const TensorType& xt = type(x);
    const TensorType& wt = type(w);
    XS_CHECK(wt.shape.size() == 2, "matmul weight must be 2-D [out, in], got ", shape_to_string(wt.shape), " at ",
             where(w));
    XS_CHECK(!xt.shape.empty() && xt.shape.back() == wt.shape[1], "matmul ", shape_to_string(xt.shape), " x ",
             shape_to_string(wt.shape), "^T: inner dims differ (", where(x), ", ", where(w), ")");
    Dims out = xt.shape;
    out.back() = wt.shape[0];
    return add_node(OpKind::MatMul, {x, w}, {}, {TensorType{DType::F32, std::move(out)}}, "matmul");
}

Value Graph::elementwise_binary(OpKind kind, Value a, Value b) {
    const Dims& as = type(a).shape;
    const Dims& bs = type(b).shape;
    const size_t rank = std::max(as.size(), bs.size());
    Dims out(rank);
    for (size_t i = 0; i < rank; ++i) {
        const int64_t da = i < rank - as.size() ? 1 : as[i - (rank - as.size())];
        const int64_t db = i < rank - bs.size() ? 1 : bs[i - (rank - bs.size())];
        if (da == db) {
            out[i] = da;
        } else if (da == 1) {
            out[i] = db;
        } else if (db == 1) {
            out[i] = da;
        } else {
            fail(op_name(kind), " cannot broadcast ", shape_to_string(as), " with ", shape_to_string(bs), " (",
                 where(a), ", ", where(b), ")");
        }
    }
    return add_node(kind, {a, b}, {}, {TensorType{DType::F32, std::move(out)}},
                    kind == OpKind::Add ? "add" : kind == OpKind::Mul ? "mul" : "div");
}

Value Graph::add(Value a, Value b) { return elementwise_binary(OpKind::Add, a, b); }
Value Graph::mul(Value a, Value b) { return elementwise_binary(OpKind::Mul, a, b); }
Value Graph::div(Value a, Value b) { return elementwise_binary(OpKind::Div, a, b); }

Value Graph::softmax(Value x) {
    XS_CHECK(!type(x).shape.empty(), "softmax of a scalar at ", where(x));
    return add_node(OpKind::Softmax, {x}, {}, {TensorType{DType::F32, type(x).shape}}, "softmax");
}

std::pair<Value, Value> Graph::topk(Value x, int64_t k) {
    const Dims& s = type(x).shape;
    XS_CHECK(!s.empty() && !is_symbol(s.back()) && k >= 1 && k <= s.back(), "topk ", k, " of ", shape_to_string(s),
             " at ", where(x), ": the last axis must be static and hold at least k values");
    Dims out = s;
    out.back() = k;
    const Value v = add_node(OpKind::TopK, {x}, TopKAttrs{k}, {TensorType{DType::F32, out}, TensorType{DType::I32, out}},
                             "topk");
    return {v, Value{v.node, 1}};
}

Value Graph::reduce_sum(Value x, int axis) {
    const Dims& s = type(x).shape;
    XS_CHECK(axis >= 0 && static_cast<size_t>(axis) < s.size() && s.size() >= 2, "reduce_sum over axis ", axis, " of ",
             shape_to_string(s), " at ", where(x));
    Dims out = s;
    out.erase(out.begin() + axis);
    return add_node(OpKind::ReduceSum, {x}, AxisAttrs{axis}, {TensorType{DType::F32, out}}, "reduce_sum");
}

Value Graph::expert_matmul(Value x, Value w, Value idx) {
    const Dims& xs = type(x).shape;
    const Dims& ws = type(w).shape;
    const Dims& is = type(idx).shape;
    XS_CHECK(ws.size() == 3, "expert_matmul weight must be [E, N, K], got ", shape_to_string(ws), " at ", where(w));
    XS_CHECK(is.size() == 2 && is_int(type(idx).dtype), "expert_matmul indices must be [T, S] int, got ",
             dtype_name(type(idx).dtype), shape_to_string(is));
    XS_CHECK((xs.size() == 2 || (xs.size() == 3 && xs[1] == is[1])) && xs[0] == is[0] && xs.back() == ws[2],
             "expert_matmul x ", shape_to_string(xs), " does not fit indices ", shape_to_string(is), " and weight ",
             shape_to_string(ws));
    return add_node(OpKind::ExpertMatMul, {x, w, idx}, {}, {TensorType{DType::F32, {is[0], is[1], ws[1]}}},
                    "expert_matmul");
}

Value Graph::sign_matmul(Value x, Value signs, Value scales) {
    const Dims& xs = type(x).shape;
    const Dims& ss = type(signs).shape;
    XS_CHECK(ss.size() == 2 && type(signs).dtype == DType::I32, "sign_matmul signs must be [N, K / 32] i32, got ",
             dtype_name(type(signs).dtype), shape_to_string(ss), " at ", where(signs));
    XS_CHECK(type(scales).shape == Dims{ss[0]} && is_float(type(scales).dtype), "sign_matmul scales must be [",
             ss[0], "] floats, got ", dtype_name(type(scales).dtype), shape_to_string(type(scales).shape));
    XS_CHECK(!xs.empty() && xs.back() == ss[1] * 32, "sign_matmul x ", shape_to_string(xs), " does not fit signs ",
             shape_to_string(ss), " (32 columns a word)");
    Dims out = xs;
    out.back() = ss[0];
    return add_node(OpKind::SignMatMul, {x, signs, scales}, {}, {TensorType{DType::F32, std::move(out)}}, "sign_matmul");
}

Value Graph::prev_row(Value x) {
    const TensorType& xt = type(x);
    XS_CHECK(!xt.shape.empty() && is_float(xt.dtype), "prev_row needs float rows, got ", dtype_name(xt.dtype),
             shape_to_string(xt.shape), " at ", where(x));
    return add_node(OpKind::PrevRow, {x}, {}, {TensorType{DType::F32, xt.shape}}, "prev_row");
}

Value Graph::elementwise_unary(OpKind kind, Value x, Attrs attrs) {
    TensorType t{DType::F32, type(x).shape};
    std::string what(op_name(kind));
    std::transform(what.begin(), what.end(), what.begin(), [](unsigned char c) { return std::tolower(c); });
    return add_node(kind, {x}, std::move(attrs), {std::move(t)}, what);
}

Value Graph::scale(Value x, float factor) { return elementwise_unary(OpKind::Scale, x, ScaleAttrs{factor}); }
Value Graph::tanh(Value x) { return elementwise_unary(OpKind::Tanh, x, {}); }
Value Graph::gelu_tanh(Value x) { return elementwise_unary(OpKind::GeluTanh, x, {}); }
Value Graph::gelu(Value x) { return elementwise_unary(OpKind::Gelu, x, {}); }

Value Graph::softcap(Value x, float cap) {
    XS_CHECK(cap > 0.0f, "softcap must be positive, got ", cap);
    return elementwise_unary(OpKind::Softcap, x, SoftcapAttrs{cap});
}

Value Graph::sigmoid(Value x) { return elementwise_unary(OpKind::Sigmoid, x, {}); }
Value Graph::silu(Value x) { return elementwise_unary(OpKind::Silu, x, {}); }
Value Graph::softplus(Value x) { return elementwise_unary(OpKind::Softplus, x, {}); }

Value Graph::leaky_relu(Value x, float negative_slope) {
    return elementwise_unary(OpKind::LeakyRelu, x, ScaleAttrs{negative_slope});
}

Value Graph::clamp(Value x, float lo, float hi) {
    XS_CHECK(!std::isnan(lo) && !std::isnan(hi) && lo <= hi, "clamp bounds [", lo, ", ", hi, "] are invalid at ",
             where(x));
    return elementwise_unary(OpKind::Clamp, x, ClampAttrs{lo, hi});
}

Value Graph::signed_sqrt(Value x, float eps) {
    XS_CHECK(eps >= 0.0f, "signed_sqrt eps must not be negative, got ", eps, " at ", where(x));
    return elementwise_unary(OpKind::SignedSqrt, x, NormAttrs{eps});
}

Value Graph::rms_norm(Value x, float eps) {
    XS_CHECK(!type(x).shape.empty(), "rms_norm of a scalar at ", where(x));
    return add_node(OpKind::RmsNorm, {x}, NormAttrs{eps}, {TensorType{DType::F32, type(x).shape}}, "rms_norm");
}

Value Graph::rms_norm(Value x, Value weight, float eps) {
    const Dims& xs = type(x).shape;
    const Dims& ws = type(weight).shape;
    const bool trailing =
        !ws.empty() && ws.size() <= xs.size() && std::equal(ws.begin(), ws.end(), xs.end() - ws.size());
    XS_CHECK(trailing && !is_symbol(ws.front()), "rms_norm weight ", shape_to_string(ws),
             " does not match the trailing dims of ", shape_to_string(xs), " (", where(weight), ")");
    return add_node(OpKind::RmsNorm, {x, weight}, NormAttrs{eps}, {TensorType{DType::F32, xs}}, "rms_norm");
}

Value Graph::rms_norm_over(Value x, Value weight, int axis, float eps) {
    const Dims& xs = type(x).shape;
    const Dims& ws = type(weight).shape;
    const auto rank = static_cast<int>(xs.size());
    XS_CHECK(axis >= 0 && axis + 1 < rank && ws.size() == 1 && ws[0] == xs[static_cast<size_t>(axis)] &&
                 xs[static_cast<size_t>(axis)] > 0,
             "rms_norm over axis ", axis, " of ", shape_to_string(xs), " with a weight ", shape_to_string(ws),
             ": an axis before the last, of a static size the weight's (", where(weight), ")");
    return add_node(OpKind::RmsNorm, {x, weight}, NormAttrs{eps, axis}, {TensorType{DType::F32, xs}}, "rms_norm");
}

Value Graph::snake(Value x, Value alpha, Value beta, int axis) {
    const Dims& xs = type(x).shape;
    const auto rank = static_cast<int>(xs.size());
    const bool ok = axis >= 0 && axis < rank && xs[static_cast<size_t>(axis)] > 0 &&
                    type(alpha).shape == Dims{xs[static_cast<size_t>(axis)]} && type(beta).shape == type(alpha).shape;
    XS_CHECK(ok, "snake over axis ", axis, " of ", shape_to_string(xs), " with alpha ",
             shape_to_string(type(alpha).shape), " and beta ", shape_to_string(type(beta).shape),
             ": an axis of a static size, alpha and beta one value along it (", where(x), ")");
    return add_node(OpKind::Snake, {x, alpha, beta}, AxisAttrs{axis}, {TensorType{DType::F32, xs}}, "snake");
}

Value Graph::sample(Value logits, Value draws) {
    const Dims& ls = type(logits).shape;
    const Dims& ds = type(draws).shape;
    XS_CHECK(ls.size() == 2 && !is_symbol(ls[0]) && !is_symbol(ls[1]) && ls[1] > 0 && ds == (Dims{ls[0], 4}) &&
                 type(draws).dtype == DType::F32,
             "sample takes logits [R, N] and draws [R, 4] f32, both static; got ", shape_to_string(ls), " and ",
             shape_to_string(ds), " at ", where(logits));
    return add_node(OpKind::Sample, {logits, draws}, {}, {TensorType{DType::I32, {ls[0]}}}, "sample");
}

Graph::CandidateValues Graph::candidates(Value logits, Value draws, int64_t k) {
    const Dims& ls = type(logits).shape;
    const Dims& ds = type(draws).shape;
    XS_CHECK(ls.size() == 2 && !is_symbol(ls[1]) && k >= 1 && k <= ls[1] && ds == (Dims{ls[0], 4}) &&
                 type(logits).dtype == DType::F32 && type(draws).dtype == DType::F32,
             "candidates take logits [R, N] f32 (N static, at least k = ", k, ") and draws [R, 4] f32; got ",
             shape_to_string(ls), " and ", shape_to_string(ds), " at ", where(logits));
    const Value v = add_node(OpKind::Candidates, {logits, draws}, TopKAttrs{k},
                             {TensorType{DType::F32, {ls[0], k}}, TensorType{DType::I32, {ls[0], k}},
                              TensorType{DType::F32, {ls[0], 6}}, TensorType{DType::I32, {ls[0]}}},
                             "candidates");
    return {v, Value{v.node, 1}, Value{v.node, 2}, Value{v.node, 3}};
}

namespace {

void check_buffer(const std::string& label, const Dims& shape, int axis) {
    XS_CHECK(!label.empty() && !shape.empty() && axis >= 0 && static_cast<size_t>(axis) < shape.size() &&
                 std::all_of(shape.begin(), shape.end(), [](int64_t d) { return d > 0; }),
             "buffer '", label, "' of ", shape_to_string(shape), " along axis ", axis,
             ": a label, a static shape and one of its axes");
}

}  // namespace

Value Graph::buffer_write(const std::string& label, Dims shape, int axis, Value x, Value place) {
    check_buffer(label, shape, axis);
    const TensorType& t = type(x);
    Dims expect = shape;
    expect[static_cast<size_t>(axis)] = t.shape.size() == shape.size() ? t.shape[static_cast<size_t>(axis)] : -3;
    XS_CHECK(t.dtype == DType::F32 && t.shape == expect && expect[static_cast<size_t>(axis)] > 0 &&
                 type(place).dtype == DType::I32 && type(place).shape == Dims{3},
             "buffer_write '", label, "' of ", shape_to_string(shape), ": x f32 of that shape but along axis ", axis,
             " (", shape_to_string(t.shape), ") and place [3] i32 (", where(place), ")");
    return add_node(OpKind::BufferWrite, {x, place}, BufferAttrs{label, std::move(shape), axis, 0},
                    {TensorType{DType::I32, {1}}}, "buffer_write");
}

Value Graph::buffer_read(const std::string& label, Dims shape, int axis, int64_t rows, Value at) {
    check_buffer(label, shape, axis);
    XS_CHECK(rows > 0 && rows <= shape[static_cast<size_t>(axis)] && type(at).dtype == DType::I32 &&
                 type(at).shape == Dims{1},
             "buffer_read '", label, "' of ", shape_to_string(shape), ": 1 to ", shape[static_cast<size_t>(axis)],
             " rows (", rows, ") from at [1] i32 (", where(at), ")");
    Dims out = shape;
    out[static_cast<size_t>(axis)] = rows;
    return add_node(OpKind::BufferRead, {at}, BufferAttrs{label, std::move(shape), axis, rows},
                    {TensorType{DType::F32, out}}, "buffer_read");
}

Value Graph::buffer_scatter(const std::string& label, Dims shape, Value x, Value rows) {
    check_buffer(label, shape, 0);
    const TensorType& xt = type(x);
    const TensorType& rt = type(rows);
    const int64_t r = xt.shape.empty() ? -3 : xt.shape[0];
    Dims expect = shape;
    expect[0] = r;
    XS_CHECK(xt.dtype == DType::F32 && xt.shape == expect && (r > 0 || r == kT) && rt.dtype == DType::I32 &&
                 rt.shape == Dims{r},
             "buffer_scatter '", label, "' of ", shape_to_string(shape), ": x f32 [R, ...] (",
             shape_to_string(xt.shape), ") and rows [R] i32 (", where(rows), ")");
    return add_node(OpKind::BufferScatter, {x, rows}, BufferAttrs{label, std::move(shape), 0, 0},
                    {TensorType{DType::I32, {1}}}, "buffer_scatter");
}

Value Graph::buffer_gather(const std::string& label, Dims shape, Value rows) {
    check_buffer(label, shape, 0);
    const TensorType& rt = type(rows);
    const int64_t r = rt.shape.size() == 1 ? rt.shape[0] : -3;
    XS_CHECK(rt.dtype == DType::I32 && (r > 0 || r == kT), "buffer_gather '", label, "' of ", shape_to_string(shape),
             ": rows [R] i32 (R > 0 or kT), got ", dtype_name(rt.dtype), shape_to_string(rt.shape), " (", where(rows),
             ")");
    Dims out = shape;
    out[0] = r;
    return add_node(OpKind::BufferGather, {rows}, BufferAttrs{label, std::move(shape), 0, 0},
                    {TensorType{DType::F32, out}}, "buffer_gather");
}

Value Graph::l2_clip(Value x, float threshold, float eps) {
    XS_CHECK(!type(x).shape.empty() && type(x).shape.back() > 0 && threshold > 0.0f && eps >= 0.0f,
             "l2_clip takes x [..., D] and a positive threshold, got ", shape_to_string(type(x).shape), " and ",
             threshold);
    return elementwise_unary(OpKind::L2Clip, x, L2ClipAttrs{threshold, eps});
}

Value Graph::layer_norm(Value x, float eps) {
    const Dims& xs = type(x).shape;
    XS_CHECK(!xs.empty(), "layer_norm of a scalar at ", where(x));
    return add_node(OpKind::LayerNorm, {x}, NormAttrs{eps}, {TensorType{DType::F32, xs}}, "layer_norm");
}

Value Graph::layer_norm(Value x, Value weight, Value bias, float eps) {
    const Dims& xs = type(x).shape;
    for (const Value p : {weight, bias}) {
        const Dims& ps = type(p).shape;
        XS_CHECK(!xs.empty() && ps.size() == 1 && ps[0] == xs.back(), "layer_norm parameter ", shape_to_string(ps),
                 " does not match the last dim of ", shape_to_string(xs), " (", where(p), ")");
    }
    return add_node(OpKind::LayerNorm, {x, weight, bias}, NormAttrs{eps}, {TensorType{DType::F32, xs}}, "layer_norm");
}

Value Graph::group_norm(Value x, Value weight, Value bias, int num_groups, float eps) {
    const Dims& xs = type(x).shape;
    XS_CHECK(xs.size() == 4 && xs[1] > 0 && num_groups >= 1 && xs[1] % num_groups == 0,
             "group_norm expects [N, C, H, W] with num_groups dividing C, got ", shape_to_string(xs), " and groups=",
             num_groups, " at ", where(x));
    for (const Value p : {weight, bias}) {
        const Dims& ps = type(p).shape;
        XS_CHECK(ps.size() == 1 && ps[0] == xs[1], "group_norm parameter ", shape_to_string(ps),
                 " does not match channels of ", shape_to_string(xs), " (", where(p), ")");
    }
    NormAttrs attrs;
    attrs.eps = eps;
    attrs.groups = num_groups;
    return add_node(OpKind::GroupNorm, {x, weight, bias}, attrs, {TensorType{DType::F32, xs}}, "group_norm");
}

Value Graph::concat(const std::vector<Value>& parts, int axis) {
    XS_CHECK(parts.size() >= 2, "concat needs at least two parts");
    const TensorType& first = type(parts[0]);
    XS_CHECK(axis >= 0 && static_cast<size_t>(axis) < first.shape.size(), "concat axis ", axis, " of ",
             shape_to_string(first.shape), " (", where(parts[0]), ")");
    Dims out = first.shape;
    out[static_cast<size_t>(axis)] = 0;
    for (const Value p : parts) {
        const TensorType& t = type(p);
        XS_CHECK(t.dtype == first.dtype && t.shape.size() == first.shape.size(), "concat parts differ: ",
                 shape_to_string(first.shape), " ", dtype_name(first.dtype), " and ", shape_to_string(t.shape), " ",
                 dtype_name(t.dtype), " (", where(p), ")");
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d == static_cast<size_t>(axis)) {
                XS_CHECK(!is_symbol(t.shape[d]), "concat axis ", axis, " must be static, got ", shape_to_string(t.shape),
                         " (", where(p), ")");
                out[d] += t.shape[d];
            } else {
                XS_CHECK(t.shape[d] == first.shape[d], "concat parts differ off the axis: ", shape_to_string(first.shape),
                         " and ", shape_to_string(t.shape), " (", where(p), ")");
            }
        }
    }
    return add_node(OpKind::Concat, parts, AxisAttrs{axis}, {TensorType{first.dtype, out}}, "concat");
}

MhcMaps Graph::mhc_route(Value z, Value bias, int64_t streams, int iterations) {
    const TensorType& zt = type(z);
    const int64_t width = 2 * streams + streams * streams;
    XS_CHECK(streams >= 1 && streams <= 8 && iterations >= 1, "mhc_route of ", streams, " streams (1 to 8) and ",
             iterations, " iterations (at least 1)");
    XS_CHECK(is_float(zt.dtype) && !zt.shape.empty() && zt.shape.back() == width, "mhc_route of ", streams,
             " streams needs floats [..., ", width, "], got ", dtype_name(zt.dtype), shape_to_string(zt.shape), " at ",
             where(z));
    std::vector<Value> inputs{z};
    if (bias.valid()) {
        XS_CHECK(is_float(type(bias).dtype) && type(bias).shape == Dims{width}, "mhc_route bias must be [", width,
                 "] floats, got ", shape_to_string(type(bias).shape), " at ", where(bias));
        inputs.push_back(bias);
    }
    Dims lead(zt.shape.begin(), zt.shape.end() - 1);
    Dims maps = lead, mix = lead;
    maps.push_back(streams);
    mix.push_back(streams);
    mix.push_back(streams);
    std::vector<TensorType> outputs{TensorType{DType::F32, maps}, TensorType{DType::F32, maps},
                                    TensorType{DType::F32, mix}};
    const Value pre = add_node(OpKind::MhcRoute, std::move(inputs), MhcRouteAttrs{streams, iterations},
                               std::move(outputs), "mhc_route");
    return {pre, Value{pre.node, 1}, Value{pre.node, 2}};
}

Value Graph::conv2d(Value x, Value w, Value bias, const Conv2dAttrs& a) {
    const Dims& xs = type(x).shape;
    const Dims& ws = type(w).shape;
    const bool dynamic_1d = xs.size() == 4 && xs[2] == 1 && xs[3] == kT && a.stride_w == 1 && a.upsample == 1 &&
                            a.pad_left + a.pad_right == a.dilation_w * (ws[3] - 1);
    XS_CHECK(is_float(type(x).dtype) && xs.size() == 4 && !is_symbol(xs[1]) && !is_symbol(xs[2]) &&
                 (!is_symbol(xs[3]) || dynamic_1d),
             "conv2d x must be floats [N, C, H, W] (N may be symbolic, or W=kT for same-length 1-D conv), got ",
             shape_to_string(xs), " at ", where(x));
    XS_CHECK(is_float(type(w).dtype) && ws.size() == 4, "conv2d w must be floats [O, C / groups, KH, KW], got ",
             shape_to_string(ws), " at ", where(w));
    XS_CHECK(a.groups >= 1 && xs[1] % a.groups == 0 && ws[0] % a.groups == 0 && ws[1] == xs[1] / a.groups,
             "conv2d of ", a.groups, " groups: x has ", xs[1], " channels and w is ", shape_to_string(ws), " at ",
             where(w));
    XS_CHECK(a.stride_h >= 1 && a.stride_w >= 1 && a.dilation_h >= 1 && a.dilation_w >= 1 && a.pad_top >= 0 &&
                 a.pad_bottom >= 0 && a.pad_left >= 0 && a.pad_right >= 0 && a.upsample >= 1,
             "conv2d strides, dilations and the upsampling factor must be positive and paddings not negative");
    const int64_t h = xs[2] * a.upsample;
    const int64_t ho = (h + a.pad_top + a.pad_bottom - a.dilation_h * (ws[2] - 1) - 1) / a.stride_h + 1;
    const int64_t wo =
        dynamic_1d ? kT : (xs[3] * a.upsample + a.pad_left + a.pad_right - a.dilation_w * (ws[3] - 1) - 1) / a.stride_w + 1;
    XS_CHECK(ho >= 1 && (dynamic_1d || wo >= 1), "conv2d of a ", ws[2], "x", ws[3], " kernel over ", xs[2], "x", xs[3],
             " (padded) leaves no output at ", where(x));
    std::vector<Value> inputs{x, w};
    if (bias.valid()) {
        XS_CHECK(is_float(type(bias).dtype) && type(bias).shape == Dims{ws[0]}, "conv2d bias must be [", ws[0],
                 "] floats, got ", shape_to_string(type(bias).shape), " at ", where(bias));
        inputs.push_back(bias);
    }
    return add_node(OpKind::Conv2d, std::move(inputs), a, {TensorType{DType::F32, Dims{xs[0], ws[0], ho, wo}}},
                    "conv2d");
}

Value Graph::bilstm(Value x, Value w_ih, Value w_hh, Value b_ih, Value b_hh, Value w_ih_r, Value w_hh_r, Value b_ih_r,
                    Value b_hh_r) {
    const Dims& xs = type(x).shape;
    XS_CHECK(is_float(type(x).dtype) && xs.size() == 2 && !is_symbol(xs[1]), "bilstm x must be floats [T, I], got ",
             shape_to_string(xs), " at ", where(x));
    const int64_t in_dim = xs[1];
    const Dims& ws = type(w_hh).shape;
    XS_CHECK(is_float(type(w_hh).dtype) && ws.size() == 2 && ws[0] == 4 * ws[1] && ws[1] >= 1,
             "bilstm w_hh must be floats [4H, H], got ", shape_to_string(ws), " at ", where(w_hh));
    const int64_t h = ws[1];
    for (const Value v : {w_ih, w_ih_r}) {
        XS_CHECK(is_float(type(v).dtype) && type(v).shape == (Dims{4 * h, in_dim}), "bilstm w_ih must be [", 4 * h,
                 ", ", in_dim, "], got ", shape_to_string(type(v).shape), " at ", where(v));
    }
    XS_CHECK(is_float(type(w_hh_r).dtype) && type(w_hh_r).shape == (Dims{4 * h, h}), "bilstm w_hh_r must be [", 4 * h,
             ", ", h, "], got ", shape_to_string(type(w_hh_r).shape), " at ", where(w_hh_r));
    for (const Value v : {b_ih, b_hh, b_ih_r, b_hh_r}) {
        XS_CHECK(is_float(type(v).dtype) && type(v).shape == (Dims{4 * h}), "bilstm bias must be [", 4 * h, "], got ",
                 shape_to_string(type(v).shape), " at ", where(v));
    }
    return add_node(OpKind::BiLstm, {x, w_ih, w_hh, b_ih, b_hh, w_ih_r, w_hh_r, b_ih_r, b_hh_r}, {},
                    {TensorType{DType::F32, Dims{xs[0], 2 * h}}}, "bilstm");
}

namespace {

// StreamMix operands: m [..., P, S], x [..., S, D] with the same leading dims; the output [..., P, D].
Dims stream_mix_shape(const Graph& g, Value m, Value x) {
    const Dims& ms = g.type(m).shape;
    const Dims& xs = g.type(x).shape;
    XS_CHECK(is_float(g.type(m).dtype) && is_float(g.type(x).dtype) && ms.size() >= 2 && ms.size() == xs.size() &&
                 std::equal(ms.begin(), ms.end() - 2, xs.begin()) && ms.back() == xs[xs.size() - 2] &&
                 !is_symbol(ms.back()) && !is_symbol(ms[ms.size() - 2]) && !is_symbol(xs.back()),
             "stream_mix needs m [..., P, S] and x [..., S, D] floats with the same leading dims, got ",
             shape_to_string(ms), " and ", shape_to_string(xs));
    Dims out = ms;
    out.back() = xs.back();
    return out;
}

}  // namespace

Value Graph::gated_stream_read(Value u, Value x, float scale) {
    const Dims& xs = type(x).shape;
    XS_CHECK(xs.size() >= 2 && type(u).shape == xs && is_float(type(u).dtype) && is_float(type(x).dtype),
             "gated_stream_read u and x must be floats of one shape [..., S, D], got ", shape_to_string(type(u).shape),
             " and ", shape_to_string(xs), " at ", where(x));
    Dims out(xs.begin(), xs.end() - 2);
    out.push_back(xs.back());
    return add_node(OpKind::GatedStreamRead, {u, x}, GatedStreamAttrs{scale, 1.0f},
                    {TensorType{DType::F32, std::move(out)}}, "gated_stream_read");
}

Value Graph::gated_stream_write(Value r, Value v, Value y, float scale, float gain) {
    const Dims& rs = type(r).shape;
    XS_CHECK(rs.size() >= 2, "gated_stream_write r must be [..., S, D], got ", shape_to_string(rs), " at ", where(r));
    const Dims v_shape(rs.begin(), rs.end() - 1);
    Dims y_shape(rs.begin(), rs.end() - 2);
    y_shape.push_back(rs.back());
    XS_CHECK(is_float(type(r).dtype) && is_float(type(v).dtype) && type(v).shape == v_shape &&
                 is_float(type(y).dtype) && type(y).shape == y_shape,
             "gated_stream_write v must be ", shape_to_string(v_shape), " and y ", shape_to_string(y_shape),
             " floats, got ", shape_to_string(type(v).shape), " and ", shape_to_string(type(y).shape), " at ",
             where(r));
    return add_node(OpKind::GatedStreamWrite, {r, v, y}, GatedStreamAttrs{scale, gain}, {TensorType{DType::F32, rs}},
                    "gated_stream_write");
}

Value Graph::stream_mix(Value m, Value x) {
    Dims out = stream_mix_shape(*this, m, x);
    return add_node(OpKind::StreamMix, {m, x}, {}, {TensorType{DType::F32, std::move(out)}}, "stream_mix");
}

Value Graph::stream_mix(Value m, Value x, Value a, Value y) {
    Dims out = stream_mix_shape(*this, m, x);
    const Dims a_shape(out.begin(), out.end() - 1);
    Dims y_shape(out.begin(), out.end() - 2);
    y_shape.push_back(out.back());
    XS_CHECK(is_float(type(a).dtype) && type(a).shape == a_shape && is_float(type(y).dtype) && type(y).shape == y_shape,
             "stream_mix a must be ", shape_to_string(a_shape), " and y ", shape_to_string(y_shape), " floats, got ",
             shape_to_string(type(a).shape), " and ", shape_to_string(type(y).shape), " at ", where(a));
    return add_node(OpKind::StreamMix, {m, x, a, y}, {}, {TensorType{DType::F32, std::move(out)}}, "stream_mix");
}

Value Graph::reshape(Value x, Dims shape) {
    const TensorType& xt = type(x);
    for (int64_t d : shape) XS_CHECK(d >= 0 || is_symbol(d), "reshape target has invalid dim ", d);
    const auto [in_prod, in_syms] = split_shape(xt.shape);
    const auto [out_prod, out_syms] = split_shape(shape);
    XS_CHECK(in_prod == out_prod && in_syms == out_syms, "reshape ", shape_to_string(xt.shape), " -> ",
             shape_to_string(shape), " changes the element count (", where(x), ")");
    return add_node(OpKind::Reshape, {x}, ReshapeAttrs{shape}, {TensorType{xt.dtype, shape}}, "reshape");
}

Value Graph::slice(Value x, int axis, int64_t begin, int64_t end) {
    const TensorType& xt = type(x);
    const int rank = static_cast<int>(xt.shape.size());
    XS_CHECK(axis >= 0 && axis < rank, "slice axis ", axis, " out of range for ", shape_to_string(xt.shape));
    const int64_t dim = xt.shape[static_cast<size_t>(axis)];
    int64_t size = 0;
    if (is_symbol(dim)) {
        const bool last_n = begin < 0 && end == kSliceEnd;
        const bool first_n = dim == kT && begin == 0 && end > 0 && end != kSliceEnd;
        XS_CHECK(last_n || first_n, "slice of symbolic axis ", dim_to_string(dim),
                 " supports only the last n (begin < 0, end = kSliceEnd) or first n (begin = 0, end > 0 on T) at ",
                 where(x));
        size = last_n ? -begin : end;
    } else {
        const int64_t b = begin < 0 ? begin + dim : begin;
        const int64_t e = end == kSliceEnd ? dim : (end < 0 ? end + dim : end);
        XS_CHECK(b >= 0 && b < e && e <= dim, "slice [", begin, ", ", end, ") out of range for dim ", dim, " at ",
                 where(x));
        size = e - b;
    }
    Dims out = xt.shape;
    out[static_cast<size_t>(axis)] = size;
    return add_node(OpKind::Slice, {x}, SliceAttrs{axis, begin, end}, {TensorType{xt.dtype, std::move(out)}},
                    "slice");
}

Value Graph::transpose(Value x, std::vector<int> perm) {
    const TensorType& xt = type(x);
    XS_CHECK(perm.size() == xt.shape.size(), "transpose of ", shape_to_string(xt.shape), " needs ", xt.shape.size(),
             " axes, got ", perm.size(), " at ", where(x));
    std::vector<bool> seen(perm.size(), false);
    Dims out(perm.size());
    for (size_t i = 0; i < perm.size(); ++i) {
        const int axis = perm[i];
        XS_CHECK(axis >= 0 && static_cast<size_t>(axis) < perm.size() && !seen[static_cast<size_t>(axis)],
                 "transpose permutation is not a permutation of 0..", perm.size() - 1, " at ", where(x));
        seen[static_cast<size_t>(axis)] = true;
        out[i] = xt.shape[static_cast<size_t>(axis)];
    }
    return add_node(OpKind::Transpose, {x}, TransposeAttrs{std::move(perm)}, {TensorType{xt.dtype, std::move(out)}},
                    "transpose");
}

Value Graph::rope(Value x, Value positions, Value inv_freq, int64_t rotary_dim, Value pair_axes, bool interleaved) {
    const Dims& xs = type(x).shape;
    const TensorType& pt = type(positions);
    const TensorType& ft = type(inv_freq);
    // x [T, H, D], or [T, L, H, D] (L rows a token: a merged token's patches) with positions led by [T, L].
    XS_CHECK((xs.size() == 3 || (xs.size() == 4 && xs[1] > 0)) && (xs[0] == kT || xs[0] > 0),
             "rope input must be [T, heads, head_dim] or [T, rows, heads, head_dim], got ", shape_to_string(xs));
    const size_t lead = xs.size() - 2;
    const int64_t head_dim = xs.back();
    const int64_t rotated = rotary_dim == 0 ? head_dim : rotary_dim;
    XS_CHECK(rotated > 0 && rotated <= head_dim, "rope rotary_dim ", rotary_dim, " out of range for head_dim ",
             head_dim);
    const bool axial = pt.shape.size() == lead + 1;
    XS_CHECK(is_int(pt.dtype) && (pt.shape.size() == lead || (axial && pt.shape.back() > 0)) &&
                 std::equal(xs.begin(), xs.begin() + static_cast<std::ptrdiff_t>(lead), pt.shape.begin()),
             "rope positions must be the input's leading dims, [T] or [T, rows], and a sections axis or none, int; "
             "got ", dtype_name(pt.dtype), shape_to_string(pt.shape), " for ", shape_to_string(xs));
    const int64_t sections = axial ? pt.shape.back() : 1;
    if (pair_axes.valid()) {
        const TensorType& at = type(pair_axes);
        XS_CHECK(axial && rotated % 2 == 0 && is_int(at.dtype) && at.shape == Dims{rotated / 2} &&
                     ft.shape == Dims{rotated / 2} && ft.dtype == DType::F32,
                 "multimodal rope takes positions [T, axes], inv_freq [R/2] f32 and pair_axes [R/2] int for ",
                 rotated, " rotated channels; got positions ", shape_to_string(pt.shape), ", inv_freq ",
                 shape_to_string(ft.shape), ", pair_axes ", dtype_name(at.dtype), shape_to_string(at.shape));
        const Node& source = nodes_[static_cast<size_t>(pair_axes.node)];
        if (source.kind == OpKind::Constant) {
            const HostTensor& table = std::get<ConstantAttrs>(source.attrs).value;
            for (int64_t j = 0; j < table.numel(); ++j) {
                const int64_t a = table.dtype() == DType::I32 ? table.data<int32_t>()[j] : table.data<int64_t>()[j];
                XS_CHECK(a >= 0 && a < sections, "rope pair_axes[", j, "] = ", a, " is not one of the ", sections,
                         " position axes");
            }
        }
        return add_node(OpKind::Rope, {x, positions, inv_freq, pair_axes},
                        RopeAttrs{rotary_dim == head_dim ? 0 : rotary_dim, interleaved}, {TensorType{DType::F32, xs}},
                        "rope");
    }
    XS_CHECK(rotated % (2 * sections) == 0, "rope rotary dim ", rotated, " does not split into ", sections,
             " sections of even width");
    const int64_t pairs = rotated / (2 * sections);
    XS_CHECK(ft.shape == Dims{pairs} && ft.dtype == DType::F32, "rope inv_freq must be [", pairs, "] f32, got ",
             dtype_name(ft.dtype), shape_to_string(ft.shape));
    return add_node(OpKind::Rope, {x, positions, inv_freq},
                    RopeAttrs{rotary_dim == head_dim ? 0 : rotary_dim, interleaved}, {TensorType{DType::F32, xs}},
                    "rope");
}

int Graph::add_kv_slot(int64_t num_kv_heads, int64_t head_dim, int64_t sliding_window, std::string label) {
    XS_CHECK(num_kv_heads > 0 && head_dim > 0 && sliding_window >= 0, "invalid kv slot ", label);
    kv_slots_.push_back(KvSlot{num_kv_heads, head_dim, sliding_window, std::move(label)});
    return static_cast<int>(kv_slots_.size() - 1);
}

std::pair<Value, Value> Graph::kv_cache(int slot, Value k, Value v) {
    XS_CHECK(slot >= 0 && static_cast<size_t>(slot) < kv_slots_.size(), "unknown kv slot ", slot);
    const KvSlot& s = kv_slots_[static_cast<size_t>(slot)];
    const Dims& ks = type(k).shape;
    const Dims& vs = type(v).shape;
    const bool valid_t = ks.size() == 3 && (ks[0] == kT || ks[0] > 0) && ks[1] == s.num_kv_heads &&
                         ks[2] == s.head_dim && vs == ks;
    XS_CHECK(valid_t, "kv_cache slot ", slot, " (", s.label, ") expects k, v [T, ", s.num_kv_heads, ", ", s.head_dim,
             "], got ", shape_to_string(ks), " and ", shape_to_string(vs));
    const TensorType all{DType::F32, {kL, s.num_kv_heads, s.head_dim}};
    const Value out = add_node(OpKind::KvCache, {k, v}, KvCacheAttrs{slot}, {all, all}, "kv_cache");
    return {Value{out.node, 0}, Value{out.node, 1}};
}

std::pair<Value, Value> Graph::kv_read(int slot) {
    XS_CHECK(slot >= 0 && static_cast<size_t>(slot) < kv_slots_.size(), "unknown kv slot ", slot);
    const KvSlot& s = kv_slots_[static_cast<size_t>(slot)];
    const TensorType all{DType::F32, {kL, s.num_kv_heads, s.head_dim}};
    const Value out = add_node(OpKind::KvRead, {}, KvCacheAttrs{slot}, {all, all}, "kv_read");
    return {Value{out.node, 0}, Value{out.node, 1}};
}

Value Graph::sparse_attention(Value q, Value k_all, Value v_all, Value iq, Value ik, Value iv, Value key_norm,
                              Value inv_freq, const SparseAttentionAttrs& attrs, Value at, Value pair_axes) {
    const Dims& qs = type(q).shape;
    const Dims& ks = type(k_all).shape;
    const Dims& is = type(iq).shape;
    const Dims& iks = type(ik).shape;
    XS_CHECK(qs.size() == 3 && qs[0] == kT && ks.size() == 3 && ks[0] == kL && ks == type(v_all).shape &&
                 ks[2] == qs[2] && qs[1] % ks[1] == 0,
             "sparse attention takes q [T, heads, head_dim] and k / v [L, kv_heads, head_dim] (heads a multiple of "
             "kv_heads), got ", shape_to_string(qs), " and ", shape_to_string(ks));
    XS_CHECK(is.size() == 3 && is[0] == kT && iks.size() == 3 && iks[0] == kL && iks[1] == 1 &&
                 iks == type(iv).shape && 2 * iks[2] == is[2],
             "sparse attention takes index queries [T, heads, Di] and index keys ik / iv [L, 1, Di / 2], got ",
             shape_to_string(is), " and ", shape_to_string(iks));
    XS_CHECK(type(key_norm).shape == Dims{is[2]}, "sparse attention's key norm must be [", is[2], "], got ",
             shape_to_string(type(key_norm).shape));
    XS_CHECK(attrs.group >= 1 && attrs.budget >= attrs.group && attrs.budget % attrs.group == 0 &&
                 attrs.rotary_dim > 0 && attrs.rotary_dim % 2 == 0 && attrs.rotary_dim <= is[2] &&
                 type(inv_freq).shape == Dims{attrs.rotary_dim / 2},
             "sparse attention: group ", attrs.group, ", budget ", attrs.budget, ", rotary dims ", attrs.rotary_dim,
             " and inv_freq ", shape_to_string(type(inv_freq).shape), " do not fit index heads of ", is[2]);
    std::vector<Value> operands{q, k_all, v_all, iq, ik, iv, key_norm, inv_freq};
    XS_CHECK(at.valid() == pair_axes.valid(), "sparse attention takes the rows' positions (at) and pair_axes ",
             "together");
    if (at.valid()) {
        const Dims& as = type(at).shape;
        const TensorType& xt = type(pair_axes);
        XS_CHECK(as.size() == 3 && as[0] == kL && as[1] == 1 && as[2] > 0 && type(at).dtype == DType::F32 &&
                     is_int(xt.dtype) && xt.shape == Dims{attrs.rotary_dim / 2},
                 "sparse attention takes the rows' positions at [L, 1, axes] f32 and pair_axes [", attrs.rotary_dim / 2,
                 "] int, got ", dtype_name(type(at).dtype), shape_to_string(as), " and ", dtype_name(xt.dtype),
                 shape_to_string(xt.shape));
        const Node& source = nodes_[static_cast<size_t>(pair_axes.node)];
        if (source.kind == OpKind::Constant) {
            const HostTensor& table = std::get<ConstantAttrs>(source.attrs).value;
            for (int64_t j = 0; j < table.numel(); ++j) {
                const int64_t a = table.dtype() == DType::I32 ? table.data<int32_t>()[j] : table.data<int64_t>()[j];
                XS_CHECK(a >= 0 && a < as[2], "sparse attention pair_axes[", j, "] = ", a, " is not one of the ", as[2],
                         " position axes");
            }
        }
        operands.push_back(at);
        operands.push_back(pair_axes);
    }
    return add_node(OpKind::SparseAttention, std::move(operands), attrs, {TensorType{DType::F32, qs}},
                    "sparse_attention");
}

Value Graph::attention(Value q, Value k_all, Value v_all, const AttentionAttrs& attrs) {
    if (type(q).shape.size() == 4) {  // rows of several a token: one sequence of T * L queries over N * L keys
        const Dims& qs = type(q).shape;
        const Dims& ks = type(k_all).shape;
        XS_CHECK(!attrs.causal && attrs.sliding_window == 0 && attrs.block == 0 && !attrs.grouped && qs[1] > 0 &&
                     ks.size() == 4 && ks == type(v_all).shape && ks[1] == qs[1] && ks[3] == qs[3] &&
                     qs[2] % ks[2] == 0,
                 "attention over q [T, rows, heads, head_dim] is non-causal, without a window, block or groups, "
                 "over k / v [N, rows, kv_heads, head_dim] of as many rows; got ", shape_to_string(qs), " and ",
                 shape_to_string(ks));
        return add_node(OpKind::Attention, {q, k_all, v_all}, attrs, {TensorType{DType::F32, qs}}, "attention");
    }
    const Dims& qs = type(q).shape;
    const Dims& ks = type(k_all).shape;
    const Dims& vs = type(v_all).shape;
    XS_CHECK(qs.size() == 3 && (qs[0] == kT || qs[0] > 0),
             "attention q must be [T, heads, head_dim], got ", shape_to_string(qs));
    if (attrs.causal) {
        XS_CHECK(ks.size() == 3 && ks[0] == kL && ks == vs,
                 "causal attention k/v must be [L, kv_heads, head_dim] and equal, got ", shape_to_string(ks), " and ",
                 shape_to_string(vs));
    } else {
        XS_CHECK(ks.size() == 3 && ks == vs, "attention k/v must be [N, kv_heads, head_dim] and equal, got ",
                 shape_to_string(ks), " and ", shape_to_string(vs));
        XS_CHECK(attrs.sliding_window == 0 || (qs[0] == kT && (ks[0] == kL || ks[0] == kT)),
                 "non-causal attention with a sliding window takes q [T, ...] and k/v [L, ...] or [T, ...], got ",
                 shape_to_string(qs), " and ", shape_to_string(ks));
    }
    XS_CHECK(!attrs.anchored || (!attrs.causal && attrs.sliding_window > 0 && qs[0] == kT && ks[0] == kL),
             "attention with an anchored window is not causal and takes q [T, ...] and k/v [L, ...], got ",
             shape_to_string(qs), " and ", shape_to_string(ks));
    XS_CHECK(ks[2] == qs[2], "attention head_dim differs: q ", qs[2], ", k ", ks[2]);
    XS_CHECK(qs[1] % ks[1] == 0, "attention heads ", qs[1], " not a multiple of kv heads ", ks[1]);
    XS_CHECK(attrs.sliding_window >= 0 && attrs.softcap >= 0.0f && attrs.block >= 0, "invalid attention attributes");
    XS_CHECK(!attrs.grouped, "attention in groups takes the tokens' groups (attention_in_groups)");
    XS_CHECK(!attrs.after_cache, "attention after a cache takes the step's keys and values (attention_after_cache)");
    XS_CHECK(!attrs.reaching, "attention reaching ahead takes each query's reach (attention_reaching)");
    XS_CHECK(attrs.rel_extent == 0, "attention with a relative bias takes it and its sink (attention_relative)");
    if (attrs.block > 0) {
        XS_CHECK(!attrs.causal && attrs.sliding_window == 0 && qs[0] > 0 && ks[0] == qs[0] && qs[0] % attrs.block == 0,
                 "attention within blocks of ", attrs.block, " takes non-causal q, k and v of one static length, a "
                 "multiple of the block, without a window; got q ", shape_to_string(qs), " and k ", shape_to_string(ks));
    }
    return add_node(OpKind::Attention, {q, k_all, v_all}, attrs, {TensorType{DType::F32, qs}}, "attention");
}

Value Graph::attention(Value q, Value k, Value v, Value key_bias, const AttentionAttrs& attrs) {
    XS_CHECK(!attrs.causal && !attrs.grouped, "attention with a key bias must not be causal or in groups");
    const Value out = attention(q, k, v, attrs);
    const TensorType& bt = type(key_bias);
    const Dims& ks = type(k).shape;
    const Dims per_key = ks.size() == 4 ? Dims{ks[0], ks[1]} : Dims{ks[0]};  // one a key: a token, or each of its rows
    XS_CHECK(bt.dtype == DType::F32 && bt.shape == per_key, "attention key_bias must be f32 ",
             shape_to_string(per_key), ", got ", shape_to_string(bt.shape), " (", where(key_bias), ")");
    nodes_[static_cast<size_t>(out.node)].inputs.push_back(key_bias);
    return out;
}

Value Graph::attention_relative(Value q, Value k_all, Value v_all, Value rel, Value sink, const AttentionAttrs& attrs) {
    XS_CHECK(attrs.rel_extent > 0 && attrs.causal && attrs.softcap == 0.0f && attrs.block == 0 && !attrs.grouped,
             "attention with a relative bias is causal, without a softcap, block or groups, and has an extent");
    AttentionAttrs plain = attrs;
    plain.rel_extent = 0;
    const Value out = attention(q, k_all, v_all, plain);
    const Dims& qs = type(q).shape;
    XS_CHECK(type(rel).dtype == DType::F32 && type(rel).shape == (Dims{kT, qs[1], attrs.rel_extent}),
             "attention rel must be f32 [T, ", qs[1], ", ", attrs.rel_extent, "], got ",
             shape_to_string(type(rel).shape), " (", where(rel), ")");
    XS_CHECK(type(sink).dtype == DType::F32 && type(sink).shape == (Dims{kT, qs[1]}), "attention sink must be f32 [T, ",
             qs[1], "], got ", shape_to_string(type(sink).shape), " (", where(sink), ")");
    Node& n = nodes_[static_cast<size_t>(out.node)];
    n.attrs = attrs;
    n.inputs.push_back(rel);
    n.inputs.push_back(sink);
    return out;
}

Value Graph::attention_reaching(Value q, Value k_all, Value v_all, Value reach, const AttentionAttrs& attrs) {
    XS_CHECK(attrs.reaching && attrs.causal && attrs.block == 0 && !attrs.grouped && attrs.rel_extent == 0 &&
                 !attrs.anchored,
             "attention reaching ahead is causal, without a block, groups, a relative bias or an anchored window");
    AttentionAttrs plain = attrs;
    plain.reaching = false;
    const Value out = attention(q, k_all, v_all, plain);
    const TensorType& rt = type(reach);
    XS_CHECK(type(q).shape.size() == 3 && rt.dtype == DType::I32 && rt.shape == (Dims{kT, 2}),
             "attention reach must be i32 [T, 2] beside q [T, heads, head_dim], got ", dtype_name(rt.dtype),
             shape_to_string(rt.shape), " (", where(reach), ")");
    Node& n = nodes_[static_cast<size_t>(out.node)];
    n.attrs = attrs;
    n.inputs.push_back(reach);
    return out;
}

Value Graph::attention_after_cache(Value q, Value k, Value v, Value k_step, Value v_step, Value cache_bias,
                                   const AttentionAttrs& attrs) {
    XS_CHECK(attrs.after_cache && attrs.sliding_window == 0 && attrs.block == 0 && !attrs.grouped && !attrs.reaching &&
                 attrs.rel_extent == 0 && !attrs.anchored && attrs.softcap == 0.0f,
             "attention after a cache has no window, block, groups, reach, relative bias or softcap");
    XS_CHECK(!attrs.anchor_only || (attrs.after_cache && type(k).shape[0] == kL),
             "attention anchor_only requires after_cache over a kL cache");
    AttentionAttrs plain = attrs;
    plain.after_cache = false;
    plain.anchor_only = false;
    plain.causal = false;  // checked as the cache's keys alone; with `causal` the step's own are causal
    const Value out = attention(q, k, v, plain);
    const Dims& qs = type(q).shape;
    const Dims& ks = type(k).shape;
    const Dims own{qs[0], ks[1], ks[2]};
    XS_CHECK(type(k_step).shape == own && type(v_step).shape == own, "attention after a cache takes the step's k "
             "and v as ", shape_to_string(own), ", got ", shape_to_string(type(k_step).shape), " and ",
             shape_to_string(type(v_step).shape), " (", where(k_step), ")");
    Node& n = nodes_[static_cast<size_t>(out.node)];
    n.attrs = attrs;
    n.inputs.push_back(k_step);
    n.inputs.push_back(v_step);
    if (cache_bias.valid()) {
        const TensorType& bt = type(cache_bias);
        XS_CHECK(bt.dtype == DType::F32 && bt.shape == Dims{ks[0]}, "attention after a cache: cache_bias must be f32 [",
                 dim_to_string(ks[0]), "], got ", shape_to_string(bt.shape), " (", where(cache_bias), ")");
        nodes_[static_cast<size_t>(out.node)].inputs.push_back(cache_bias);
    }
    return out;
}

Value Graph::attention_in_groups(Value q, Value k, Value v, Value groups, const AttentionAttrs& attrs) {
    XS_CHECK(attrs.grouped && !attrs.causal && attrs.sliding_window == 0 && attrs.block == 0,
             "attention in groups is not causal and has no window or block");
    AttentionAttrs plain = attrs;
    plain.grouped = false;
    const Value out = attention(q, k, v, plain);
    XS_CHECK(type(q).shape[0] == kT && type(k).shape[0] == kT, "attention in groups takes q, k and v of the step's "
             "own tokens, got q ", shape_to_string(type(q).shape), " and k ", shape_to_string(type(k).shape));
    const TensorType& gt = type(groups);
    XS_CHECK(gt.dtype == DType::I32 && gt.shape == (Dims{kT}), "attention groups must be i32 [T], got ",
             dtype_name(gt.dtype), shape_to_string(gt.shape), " (", where(groups), ")");
    Node& n = nodes_[static_cast<size_t>(out.node)];
    n.attrs = attrs;
    n.inputs.push_back(groups);
    return out;
}

int Graph::add_conv_slot(int64_t channels, int64_t kernel, std::string label) {
    XS_CHECK(channels > 0 && kernel > 1, "invalid conv slot ", label);
    conv_slots_.push_back(ConvSlot{channels, kernel, std::move(label)});
    return static_cast<int>(conv_slots_.size() - 1);
}

Value Graph::causal_conv(int slot, Value x, Value w) {
    XS_CHECK(slot >= 0 && static_cast<size_t>(slot) < conv_slots_.size(), "unknown conv slot ", slot);
    const ConvSlot& s = conv_slots_[static_cast<size_t>(slot)];
    const Dims& xs = type(x).shape;
    XS_CHECK(xs.size() == 2 && (xs[0] == kT || xs[0] > 0) && xs[1] == s.channels, "causal_conv slot ", slot, " (",
             s.label, ") expects x [T, ", s.channels, "], got ", shape_to_string(xs));
    XS_CHECK(type(w).shape == (Dims{s.channels, s.kernel}), "causal_conv slot ", slot, " expects w [", s.channels, ", ",
             s.kernel, "], got ", shape_to_string(type(w).shape));
    return add_node(OpKind::CausalConv, {x, w}, StateAttrs{slot, 0.0f}, {TensorType{DType::F32, {xs[0], s.channels}}},
                    "causal_conv");
}

Value Graph::dynamic_conv(int slot, Value x, Value w, Value taps) {
    XS_CHECK(slot >= 0 && static_cast<size_t>(slot) < conv_slots_.size(), "unknown conv slot ", slot);
    const ConvSlot& s = conv_slots_[static_cast<size_t>(slot)];
    const Dims& ts = type(taps).shape;
    XS_CHECK(type(x).shape == (Dims{kT, s.channels}) && type(w).shape == (Dims{s.kernel, s.channels}),
             "dynamic_conv slot ", slot, " (", s.label, ") expects x [T, ", s.channels, "] and w [", s.kernel, ", ",
             s.channels, "], got ", shape_to_string(type(x).shape), " and ", shape_to_string(type(w).shape));
    XS_CHECK(ts.size() == 3 && ts[0] == kT && ts[1] > 0 && s.channels % ts[1] == 0 && ts[2] == s.kernel,
             "dynamic_conv slot ", slot, " expects taps [T, groups, ", s.kernel, "] with groups dividing ", s.channels,
             ", got ", shape_to_string(ts));
    return add_node(OpKind::DynamicConv, {x, w, taps}, StateAttrs{slot, 0.0f},
                    {TensorType{DType::F32, {kT, s.channels}}}, "dynamic_conv");
}

int Graph::add_recurrent_slot(int64_t heads, int64_t key_dim, int64_t value_dim, std::string label) {
    XS_CHECK(heads > 0 && key_dim > 0 && value_dim > 0, "invalid recurrent slot ", label);
    recurrent_slots_.push_back(RecurrentSlot{heads, key_dim, value_dim, std::move(label)});
    return static_cast<int>(recurrent_slots_.size() - 1);
}

Value Graph::gated_delta(int slot, Value q, Value k, Value v, Value g, Value beta, float qk_l2norm_eps) {
    XS_CHECK(slot >= 0 && static_cast<size_t>(slot) < recurrent_slots_.size(), "unknown recurrent slot ", slot);
    const RecurrentSlot& s = recurrent_slots_[static_cast<size_t>(slot)];
    const Dims& qs = type(q).shape;
    XS_CHECK(qs.size() == 3 && qs[0] == kT && qs[2] == s.key_dim && type(k).shape == qs, "gated_delta slot ", slot, " (",
             s.label, ") expects q, k [T, Hk, ", s.key_dim, "], got ", shape_to_string(qs), " and ",
             shape_to_string(type(k).shape));
    XS_CHECK(type(v).shape == (Dims{kT, s.heads, s.value_dim}), "gated_delta expects v [T, ", s.heads, ", ",
             s.value_dim, "], got ", shape_to_string(type(v).shape));
    XS_CHECK(type(g).shape == (Dims{kT, s.heads}) && type(beta).shape == (Dims{kT, s.heads}),
             "gated_delta expects g and beta [T, ", s.heads, "]");
    XS_CHECK(s.heads % qs[1] == 0, "gated_delta: ", s.heads, " value heads are not a multiple of ", qs[1], " key heads");
    XS_CHECK(qk_l2norm_eps >= 0.0f, "gated_delta: negative l2norm epsilon");
    return add_node(OpKind::GatedDelta, {q, k, v, g, beta}, StateAttrs{slot, qk_l2norm_eps},
                    {TensorType{DType::F32, type(v).shape}}, "gated_delta");
}

void Graph::output(const std::string& name, Value v) {
    (void)type(v);
    for (const auto& o : outputs_) XS_CHECK(o.name != name, "duplicate graph output '", name, "'");
    outputs_.push_back(GraphOutput{name, v});
}

std::vector<Value> Graph::inputs() const {
    std::vector<Value> out;
    for (size_t i = 0; i < nodes_.size(); ++i) {
        if (nodes_[i].kind == OpKind::Input) out.push_back(Value{static_cast<int32_t>(i), 0});
    }
    return out;
}

void Graph::validate() const {
    XS_CHECK(!outputs_.empty(), "graph has no outputs");
    std::vector<int> appended(kv_slots_.size(), 0);
    std::vector<int> convs(conv_slots_.size(), 0);
    std::vector<int> recurrents(recurrent_slots_.size(), 0);
    for (const Node& n : nodes_) {
        if (n.kind == OpKind::KvCache || n.kind == OpKind::KvRead) {
            ++appended[static_cast<size_t>(std::get<KvCacheAttrs>(n.attrs).slot)];
        }
        if (n.kind == OpKind::CausalConv || n.kind == OpKind::DynamicConv) {
            ++convs[static_cast<size_t>(std::get<StateAttrs>(n.attrs).slot)];
        }
        if (n.kind == OpKind::GatedDelta) ++recurrents[static_cast<size_t>(std::get<StateAttrs>(n.attrs).slot)];
    }
    // A label's shape, axis and kind (slice-addressed Write/Read vs row-indexed Scatter/Gather).
    std::map<std::string, std::pair<const BufferAttrs*, bool>> buffers;
    for (const Node& n : nodes_) {
        const bool slice = n.kind == OpKind::BufferWrite || n.kind == OpKind::BufferRead;
        const bool row = n.kind == OpKind::BufferScatter || n.kind == OpKind::BufferGather;
        if (!slice && !row) continue;
        const auto& b = std::get<BufferAttrs>(n.attrs);
        const auto [it, fresh] = buffers.emplace(b.label, std::pair{&b, row});
        XS_CHECK(fresh || (it->second.first->shape == b.shape && it->second.first->axis == b.axis &&
                           it->second.second == row),
                 "buffer '", b.label, "' is ", shape_to_string(it->second.first->shape), " along axis ",
                 it->second.first->axis, it->second.second ? " (row-indexed)" : "", " and ", shape_to_string(b.shape),
                 " along axis ", b.axis, row ? " (row-indexed)" : "");
    }
    for (size_t s = 0; s < appended.size(); ++s) {
        XS_CHECK(appended[s] == 1, "kv slot ", s, " (", kv_slots_[s].label, ") is used ", appended[s],
                 " times; expected exactly once per graph");
    }
    for (size_t s = 0; s < convs.size(); ++s) {
        XS_CHECK(convs[s] == 1, "conv slot ", s, " (", conv_slots_[s].label, ") is used ", convs[s], " times");
    }
    for (size_t s = 0; s < recurrents.size(); ++s) {
        XS_CHECK(recurrents[s] == 1, "recurrent slot ", s, " (", recurrent_slots_[s].label, ") is used ", recurrents[s],
                 " times");
    }
    if (segmented_) validate_segments();
}

void Graph::validate_segments() const {
    const auto has_tokens = [](const Dims& d) { return std::find(d.begin(), d.end(), kT) != d.end(); };
    const auto rows_first = [](const Dims& d) {  // the token axis first and nowhere else
        return !d.empty() && d[0] == kT && std::find(d.begin() + 1, d.end(), kT) == d.end();
    };
    const auto refuse = [&](size_t i, const auto&... why) {
        fail(where(Value{static_cast<int32_t>(i), 0}), ": a graph that allows segments ", why...);
    };
    std::vector<char> cache(nodes_.size(), 0);  // KvCache outputs: attention's keys and values only
    // Where an op reads a cache: Attention's k and v, SparseAttention's k and v, the indexer's keys and the rows'
    // positions.
    const auto reads_cache_at = [](OpKind kind, size_t k) {
        return (kind == OpKind::Attention && k > 0) ||
               (kind == OpKind::SparseAttention && (k == 1 || k == 2 || k == 4 || k == 5 || k == 8));
    };
    for (size_t i = 0; i < nodes_.size(); ++i) {
        const Node& n = nodes_[i];
        cache[i] = n.kind == OpKind::KvCache;
        const auto in = [&](size_t k) -> const Dims& { return type(n.inputs[k]).shape; };
        for (const TensorType& t : n.outputs) {
            if (has_tokens(t.shape) && !rows_first(t.shape)) {
                refuse(i, "keeps the token axis first, not in ", shape_to_string(t.shape));
            }
        }
        if (n.kind == OpKind::Input && !rows_first(n.outputs[0].shape)) {
            refuse(i, "takes inputs of a row a token, not ", shape_to_string(n.outputs[0].shape));
        }
        for (size_t k = 0; k < n.inputs.size(); ++k) {
            if (cache[static_cast<size_t>(n.inputs[k].node)] && !reads_cache_at(n.kind, k)) {
                refuse(i, "reads a KV cache only through attention");
            }
        }
        const auto axis = [&]() { return n.kind == OpKind::Slice ? std::get<SliceAttrs>(n.attrs).axis
                                                                 : std::get<AxisAttrs>(n.attrs).axis; };
        switch (n.kind) {
            case OpKind::BufferWrite:
            case OpKind::BufferRead:
                refuse(i, "keeps no buffer: a buffer is the session's, not a sequence's");
                break;
            case OpKind::BufferScatter:
                if (!rows_first(in(0)) || !rows_first(in(1))) {
                    refuse(i, "scatters only one row per token (kT)");
                }
                break;
            case OpKind::BufferGather:
                if (!rows_first(in(0))) refuse(i, "gathers only one row per token (kT)");
                break;
            case OpKind::PrevRow:
            case OpKind::KvRead:
            case OpKind::BiLstm:
            case OpKind::GroupNorm:
                refuse(i, "has no ", op_name(n.kind), ": it reads across the step's rows");
                break;
            case OpKind::Slice:
            case OpKind::ReduceSum:
                if (axis() == 0 && has_tokens(in(0))) refuse(i, "does not ", op_name(n.kind), " along the token axis");
                break;
            case OpKind::RmsNorm: {
                const int a = std::get<NormAttrs>(n.attrs).axis;
                if ((a >= 0 ? in(0)[static_cast<size_t>(a)] : in(0).back()) == kT) {
                    refuse(i, "does not reduce over the token axis");
                }
                break;
            }
            case OpKind::Softmax:
            case OpKind::TopK:
            case OpKind::Sample:
            case OpKind::Candidates:
            case OpKind::LayerNorm:
            case OpKind::L2Clip:
            case OpKind::MhcRoute:
                if (in(0).back() == kT) refuse(i, "does not reduce over the token axis");
                break;
            case OpKind::Gather:
                if (has_tokens(in(0))) refuse(i, "gathers from no table of the step's rows");
                break;
            case OpKind::Conv2d:
                if (has_tokens(in(0))) refuse(i, "has no Conv2d over the step's rows");
                break;
            case OpKind::Attention: {
                const auto& a = std::get<AttentionAttrs>(n.attrs);
                if (!a.causal || a.grouped || a.block != 0 || in(0).size() != 3 ||
                    !cache[static_cast<size_t>(n.inputs[1].node)] || !cache[static_cast<size_t>(n.inputs[2].node)]) {
                    refuse(i, "attends only causally over a KV cache it appends to");
                }
                break;
            }
            case OpKind::SparseAttention:
                for (const size_t k : {1, 2, 4, 5, 8}) {
                    if (k < n.inputs.size() && !cache[static_cast<size_t>(n.inputs[k].node)]) {
                        refuse(i, "attends sparsely only over KV caches it appends to");
                    }
                }
                break;
            default:
                break;
        }
    }
    for (const GraphOutput& o : outputs_) {
        XS_CHECK(rows_first(type(o.value).shape), "output '", o.name, "' ", shape_to_string(type(o.value).shape),
                 ": a graph that allows segments gives outputs of a row a token");
    }
}

namespace {

// The attributes of a node as text, and a checksum of a constant's bytes, so two dumps are equal only when the
// graphs compute the same thing.
std::string attrs_to_string(const Attrs& a) {
    std::ostringstream os;
    os.precision(9);
    std::visit(
        [&](const auto& v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, ConstantAttrs>) {
                uint64_t h = 1469598103934665603ull;
                const auto* p = static_cast<const unsigned char*>(v.value.raw());
                for (size_t i = 0; i < v.value.nbytes(); ++i) h = (h ^ p[i]) * 1099511628211ull;
                os << "fnv=" << std::hex << h;
            } else if constexpr (std::is_same_v<T, ScaleAttrs>) {
                os << "factor=" << v.factor;
            } else if constexpr (std::is_same_v<T, SoftcapAttrs>) {
                os << "cap=" << v.cap;
            } else if constexpr (std::is_same_v<T, ClampAttrs>) {
                os << "lo=" << v.lo << " hi=" << v.hi;
            } else if constexpr (std::is_same_v<T, GatedStreamAttrs>) {
                os << "scale=" << v.scale << " gain=" << v.gain;
            } else if constexpr (std::is_same_v<T, SparseAttentionAttrs>) {
                os << "scale=" << v.scale << " budget=" << v.budget << " group=" << v.group << " eps=" << v.eps
                   << " rotary_dim=" << v.rotary_dim;
            } else if constexpr (std::is_same_v<T, BufferAttrs>) {
                os << "label=" << v.label << " shape=" << shape_to_string(v.shape) << " axis=" << v.axis;
                if (v.rows > 0) os << " rows=" << v.rows;
            } else if constexpr (std::is_same_v<T, NormAttrs>) {
                os << "eps=" << v.eps;
                if (v.axis >= 0) os << " axis=" << v.axis;
            } else if constexpr (std::is_same_v<T, ReshapeAttrs>) {
                os << "shape=" << shape_to_string(v.shape);
            } else if constexpr (std::is_same_v<T, SliceAttrs>) {
                os << "axis=" << v.axis << " begin=" << v.begin << " end=" << dim_to_string(v.end == kSliceEnd ? -3 : v.end);
            } else if constexpr (std::is_same_v<T, TransposeAttrs>) {
                os << "perm=";
                for (const int p : v.perm) os << p << ',';
            } else if constexpr (std::is_same_v<T, KvCacheAttrs>) {
                os << "slot=" << v.slot;
            } else if constexpr (std::is_same_v<T, RopeAttrs>) {
                os << "rotary_dim=" << v.rotary_dim << (v.interleaved ? " interleaved" : "");
            } else if constexpr (std::is_same_v<T, StateAttrs>) {
                os << "slot=" << v.slot << " l2norm_eps=" << v.qk_l2norm_eps;
            } else if constexpr (std::is_same_v<T, TopKAttrs>) {
                os << "k=" << v.k;
            } else if constexpr (std::is_same_v<T, AxisAttrs>) {
                os << "axis=" << v.axis;
            } else if constexpr (std::is_same_v<T, MhcRouteAttrs>) {
                os << "streams=" << v.streams << " iterations=" << v.iterations;
            } else if constexpr (std::is_same_v<T, Conv2dAttrs>) {
                os << "stride=" << v.stride_h << "," << v.stride_w << " pad=" << v.pad_top << "," << v.pad_bottom << ","
                   << v.pad_left << "," << v.pad_right << " dilation=" << v.dilation_h << "," << v.dilation_w
                   << " groups=" << v.groups;
                if (v.upsample > 1) os << " upsample=" << v.upsample;
            } else if constexpr (std::is_same_v<T, AttentionAttrs>) {
                os << "scale=" << v.scale << " window=" << v.sliding_window << " softcap=" << v.softcap
                   << " causal=" << v.causal;
                if (v.rel_extent > 0) os << " rel_extent=" << v.rel_extent;
                if (v.anchored) os << " anchored";
                if (v.after_cache) os << " after_cache";
                if (v.anchor_only) os << " anchor_only";
            } else if constexpr (std::is_same_v<T, L2ClipAttrs>) {
                os << "threshold=" << v.threshold << " eps=" << v.eps;
            }
        },
        a);
    return os.str();
}

}  // namespace

std::string Graph::dump() const {
    std::ostringstream os;
    for (size_t i = 0; i < nodes_.size(); ++i) {
        const Node& n = nodes_[i];
        os << '%' << i << " = " << op_name(n.kind) << '(';
        for (size_t j = 0; j < n.inputs.size(); ++j) {
            os << (j ? ", " : "") << '%' << n.inputs[j].node;
            if (n.inputs[j].index) os << ':' << n.inputs[j].index;
        }
        os << ')';
        if (const std::string a = attrs_to_string(n.attrs); !a.empty()) os << " {" << a << '}';
        os << " ->";
        for (const auto& t : n.outputs) os << ' ' << dtype_name(t.dtype) << shape_to_string(t.shape);
        if (!n.label.empty()) os << "  # " << n.label;
        os << '\n';
    }
    for (const auto& o : outputs_) os << "output " << o.name << " = %" << o.value.node << '\n';
    for (const auto& s : kv_slots_)
        os << "kv_slot " << s.label << " heads=" << s.num_kv_heads << " dim=" << s.head_dim << " window=" << s.sliding_window << '\n';
    for (const auto& s : conv_slots_) os << "conv_slot " << s.label << " channels=" << s.channels << " kernel=" << s.kernel << '\n';
    for (const auto& s : recurrent_slots_)
        os << "recurrent_slot " << s.label << " heads=" << s.heads << " dims=" << s.key_dim << 'x' << s.value_dim << '\n';
    return os.str();
}

}  // namespace xs::graph
