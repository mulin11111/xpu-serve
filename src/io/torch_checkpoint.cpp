#include "io/torch_checkpoint.h"

#include <cstring>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "util/error.h"

namespace xs {

namespace {

// ---- The zip archive: stored entries only, zip64 sizes and offsets read.

struct Bytes {
    const uint8_t* p = nullptr;
    size_t n = 0;
};

uint64_t le(const uint8_t* p, int bytes) {
    uint64_t v = 0;
    for (int i = bytes - 1; i >= 0; --i)
        v = (v << 8) | p[i];
    return v;
}

std::unordered_map<std::string, Bytes> zip_entries(const uint8_t* data, size_t size, const std::string& where) {
    XS_CHECK(size >= 22, where, ": not a zip archive (torch.save's format)");
    // The end of central directory record, before a comment of at most 65535 bytes.
    size_t eocd = std::string::npos;
    for (size_t back = 22; back <= std::min<size_t>(size, 22 + 65535); ++back) {
        if (le(data + size - back, 4) == 0x06054b50) {
            eocd = size - back;
            break;
        }
    }
    XS_CHECK(eocd != std::string::npos, where, ": not a zip archive (no end of central directory)");
    uint64_t entries = le(data + eocd + 10, 2);
    uint64_t cd_offset = le(data + eocd + 16, 4);
    if (entries == 0xffff || cd_offset == 0xffffffff) {  // zip64
        XS_CHECK(eocd >= 20 && le(data + eocd - 20, 4) == 0x07064b50, where, ": a zip64 archive without its locator");
        const uint64_t rec = le(data + eocd - 20 + 8, 8);
        XS_CHECK(rec + 56 <= size && le(data + rec, 4) == 0x06064b50, where, ": a broken zip64 record");
        entries = le(data + rec + 32, 8);
        cd_offset = le(data + rec + 48, 8);
    }
    std::unordered_map<std::string, Bytes> out;
    uint64_t at = cd_offset;
    for (uint64_t e = 0; e < entries; ++e) {
        XS_CHECK(at + 46 <= size && le(data + at, 4) == 0x02014b50, where, ": a broken central directory");
        const uint64_t method = le(data + at + 10, 2);
        uint64_t csize = le(data + at + 20, 4), usize = le(data + at + 24, 4), local = le(data + at + 42, 4);
        const uint64_t name_len = le(data + at + 28, 2), extra_len = le(data + at + 30, 2);
        const uint64_t comment_len = le(data + at + 32, 2);
        XS_CHECK(at + 46 + name_len + extra_len <= size, where, ": a broken central directory entry");
        std::string name(reinterpret_cast<const char*>(data + at + 46), name_len);
        // zip64 extended information: 8-byte values for the fields that hold 0xffffffff, in this order.
        const uint8_t* x = data + at + 46 + name_len;
        for (uint64_t i = 0; i + 4 <= extra_len;) {
            const uint64_t id = le(x + i, 2), len = le(x + i + 2, 2);
            if (id == 0x0001) {
                const uint8_t* v = x + i + 4;
                if (usize == 0xffffffff) usize = le(v, 8), v += 8;
                if (csize == 0xffffffff) csize = le(v, 8), v += 8;
                if (local == 0xffffffff) local = le(v, 8);
            }
            i += 4 + len;
        }
        XS_CHECK(method == 0 && csize == usize, where, ": ", name, " is compressed (method ", method,
                 "); torch.save stores entries uncompressed");
        XS_CHECK(local + 30 <= size && le(data + local, 4) == 0x04034b50, where, ": a broken local header of ", name);
        const uint64_t begin = local + 30 + le(data + local + 26, 2) + le(data + local + 28, 2);
        XS_CHECK(begin + usize <= size, where, ": ", name, " runs past the end of the file");
        out[name] = Bytes{data + begin, usize};
        at += 46 + name_len + extra_len + comment_len;
    }
    return out;
}

// ---- The pickle machine.

struct Obj;
using P = std::shared_ptr<Obj>;

struct Obj {
    enum class Kind { None, Bool, Int, Float, Str, Tuple, List, Dict, Global, Storage, Tensor, Mark };
    Kind kind = Kind::None;
    int64_t i = 0;
    double f = 0;
    std::string s;                      // Str; Global: "module.name"; Storage: its key
    std::vector<P> items;               // Tuple, List
    std::vector<std::pair<P, P>> dict;  // Dict, in insertion order
    DType dtype = DType::F32;           // Storage
    TensorView tensor;                  // Tensor
};

P make(Obj::Kind k) {
    auto o = std::make_shared<Obj>();
    o->kind = k;
    return o;
}

DType storage_dtype(const std::string& type, const std::string& where) {
    static const std::pair<const char*, DType> table[] = {
        {"torch.FloatStorage", DType::F32}, {"torch.HalfStorage", DType::F16}, {"torch.BFloat16Storage", DType::BF16},
        {"torch.LongStorage", DType::I64},  {"torch.IntStorage", DType::I32},  {"torch.CharStorage", DType::I8},
        {"torch.ByteStorage", DType::U8},   {"torch.BoolStorage", DType::Bool}};
    for (const auto& [name, dt] : table) {
        if (type == name) return dt;
    }
    fail(where, ": a storage of type ", type, " is not supported");
}

class Unpickler {
public:
    Unpickler(Bytes pkl, const std::unordered_map<std::string, Bytes>& entries, std::string prefix, std::string where)
        : p_(pkl.p), end_(pkl.p + pkl.n), entries_(entries), prefix_(std::move(prefix)), where_(std::move(where)) {}

    P run() {
        while (true) {
            XS_CHECK(p_ < end_, where_, ": data.pkl ends before STOP");
            const uint8_t op = *p_++;
            switch (op) {
                case 0x80:
                    take(1);
                    break;  // PROTO
                case 0x95:
                    take(8);
                    break;  // FRAME
                case '.':
                    return pop();  // STOP
                case '(':
                    push(make(Obj::Kind::Mark));
                    break;
                case 'N':
                    push(make(Obj::Kind::None));
                    break;
                case 0x88:
                    push(boolean(true));
                    break;
                case 0x89:
                    push(boolean(false));
                    break;
                case 'K':
                    push(integer(static_cast<int64_t>(le(take(1), 1))));
                    break;
                case 'M':
                    push(integer(static_cast<int64_t>(le(take(2), 2))));
                    break;
                case 'J':
                    push(integer(static_cast<int32_t>(le(take(4), 4))));
                    break;
                case 0x8a: {  // LONG1
                    const auto n = static_cast<int>(le(take(1), 1));
                    XS_CHECK(n <= 8, where_, ": an integer of ", n, " bytes");
                    const uint8_t* b = take(static_cast<size_t>(n));
                    uint64_t v = n > 0 ? le(b, n) : 0;
                    if (n > 0 && n < 8 && (b[n - 1] & 0x80)) v |= ~uint64_t{0} << (8 * n);  // sign
                    push(integer(static_cast<int64_t>(v)));
                    break;
                }
                case 'G': {  // BINFLOAT, big-endian
                    const uint8_t* b = take(8);
                    uint64_t bits = 0;
                    for (int k = 0; k < 8; ++k)
                        bits = (bits << 8) | b[k];
                    P o = make(Obj::Kind::Float);
                    std::memcpy(&o->f, &bits, 8);
                    push(o);
                    break;
                }
                case 'X':
                    push(str(le(take(4), 4)));
                    break;  // BINUNICODE
                case 0x8c:
                    push(str(le(take(1), 1)));
                    break;  // SHORT_BINUNICODE
                case ')':
                    push(make(Obj::Kind::Tuple));
                    break;  // EMPTY_TUPLE
                case ']':
                    push(make(Obj::Kind::List));
                    break;
                case '}':
                    push(make(Obj::Kind::Dict));
                    break;
                case 't':
                    push(tuple(pop_mark()));
                    break;
                case 0x85:
                    push(tuple(pop_n(1)));
                    break;
                case 0x86:
                    push(tuple(pop_n(2)));
                    break;
                case 0x87:
                    push(tuple(pop_n(3)));
                    break;
                case 'q':
                    memo_[le(take(1), 1)] = top();
                    break;  // BINPUT
                case 'r':
                    memo_[le(take(4), 4)] = top();
                    break;  // LONG_BINPUT
                case 0x94:
                    memo_[memo_.size()] = top();
                    break;  // MEMOIZE
                case 'h':
                    push(get(le(take(1), 1)));
                    break;  // BINGET
                case 'j':
                    push(get(le(take(4), 4)));
                    break;   // LONG_BINGET
                case 'c': {  // GLOBAL module\nname\n
                    const std::string module = line(), name = line();
                    push(global(module + "." + name));
                    break;
                }
                case 0x93: {  // STACK_GLOBAL
                    const P name = pop(), module = pop();
                    push(global(module->s + "." + name->s));
                    break;
                }
                case 'Q':
                    push(persistent(pop()));
                    break;   // BINPERSID
                case 'R': {  // REDUCE
                    const P args = pop(), fn = pop();
                    push(reduce(fn, args));
                    break;
                }
                case 'b': {  // BUILD: a dict's attributes (OrderedDict._metadata) and a tensor's hooks are not read
                    pop();
                    const Obj::Kind k = top()->kind;
                    XS_CHECK(k == Obj::Kind::Dict || k == Obj::Kind::Tensor, where_, ": BUILD of a ", kind_name(k));
                    break;
                }
                case 's': {  // SETITEM
                    const P v = pop(), k = pop();
                    dict_of(top())->dict.emplace_back(k, v);
                    break;
                }
                case 'u': {  // SETITEMS
                    std::vector<P> kv = pop_mark();
                    XS_CHECK(kv.size() % 2 == 0, where_, ": SETITEMS of an odd count");
                    P d = dict_of(top());
                    for (size_t k = 0; k < kv.size(); k += 2)
                        d->dict.emplace_back(kv[k], kv[k + 1]);
                    break;
                }
                case 'a': {  // APPEND
                    const P v = pop();
                    list_of(top())->items.push_back(v);
                    break;
                }
                case 'e': {  // APPENDS
                    std::vector<P> v = pop_mark();
                    P l = list_of(top());
                    l->items.insert(l->items.end(), v.begin(), v.end());
                    break;
                }
                default:
                    fail(where_, ": pickle opcode 0x", hex(op), " is not supported (a state dict of tensors is)");
            }
        }
    }

private:
    static const char* kind_name(Obj::Kind k) {
        static const char* names[] = {"None", "bool", "int",    "float",   "str",    "tuple",
                                      "list", "dict", "global", "storage", "tensor", "mark"};
        return names[static_cast<int>(k)];
    }
    static std::string hex(uint8_t v) {
        const char* d = "0123456789abcdef";
        return {d[v >> 4], d[v & 15]};
    }
    const uint8_t* take(size_t n) {
        XS_CHECK(static_cast<size_t>(end_ - p_) >= n, where_, ": data.pkl is truncated");
        const uint8_t* b = p_;
        p_ += n;
        return b;
    }
    std::string line() {
        const uint8_t* b = p_;
        while (p_ < end_ && *p_ != '\n')
            ++p_;
        XS_CHECK(p_ < end_, where_, ": data.pkl is truncated");
        std::string s(reinterpret_cast<const char*>(b), static_cast<size_t>(p_ - b));
        ++p_;
        return s;
    }
    void push(P o) { stack_.push_back(std::move(o)); }
    P pop() {
        XS_CHECK(!stack_.empty(), where_, ": the pickle's stack is empty");
        P o = std::move(stack_.back());
        stack_.pop_back();
        return o;
    }
    const P& top() const {
        XS_CHECK(!stack_.empty(), where_, ": the pickle's stack is empty");
        return stack_.back();
    }
    std::vector<P> pop_n(size_t n) {
        XS_CHECK(stack_.size() >= n, where_, ": the pickle's stack is too short");
        std::vector<P> v(stack_.end() - static_cast<std::ptrdiff_t>(n), stack_.end());
        stack_.resize(stack_.size() - n);
        return v;
    }
    std::vector<P> pop_mark() {
        size_t m = stack_.size();
        while (m > 0 && stack_[m - 1]->kind != Obj::Kind::Mark)
            --m;
        XS_CHECK(m > 0, where_, ": no MARK on the pickle's stack");
        std::vector<P> v(stack_.begin() + static_cast<std::ptrdiff_t>(m), stack_.end());
        stack_.resize(m - 1);
        return v;
    }
    P get(uint64_t k) const {
        const auto it = memo_.find(k);
        XS_CHECK(it != memo_.end(), where_, ": memo ", k, " is not set");
        return it->second;
    }
    P dict_of(const P& o) const {
        XS_CHECK(o->kind == Obj::Kind::Dict, where_, ": SETITEM on a ", kind_name(o->kind));
        return o;
    }
    P list_of(const P& o) const {
        XS_CHECK(o->kind == Obj::Kind::List, where_, ": APPEND on a ", kind_name(o->kind));
        return o;
    }
    static P boolean(bool b) {
        P o = make(Obj::Kind::Bool);
        o->i = b ? 1 : 0;
        return o;
    }
    static P integer(int64_t v) {
        P o = make(Obj::Kind::Int);
        o->i = v;
        return o;
    }
    P str(uint64_t n) {
        P o = make(Obj::Kind::Str);
        o->s.assign(reinterpret_cast<const char*>(take(n)), n);
        return o;
    }
    static P tuple(std::vector<P> items) {
        P o = make(Obj::Kind::Tuple);
        o->items = std::move(items);
        return o;
    }
    static P global(std::string name) {
        P o = make(Obj::Kind::Global);
        o->s = std::move(name);
        return o;
    }
    // ('storage', storage type, key, location, numel): the values of data/<key>.
    P persistent(const P& pid) {
        XS_CHECK(pid->kind == Obj::Kind::Tuple && pid->items.size() == 5 && pid->items[0]->s == "storage" &&
                     pid->items[1]->kind == Obj::Kind::Global && pid->items[2]->kind == Obj::Kind::Str,
                 where_, ": a persistent id that is not a storage");
        P o = make(Obj::Kind::Storage);
        o->dtype = storage_dtype(pid->items[1]->s, where_);
        o->s = pid->items[2]->s;
        o->i = pid->items[4]->i;
        return o;
    }
    std::vector<int64_t> ints(const P& t) const {
        XS_CHECK(t->kind == Obj::Kind::Tuple, where_, ": a size or stride that is not a tuple");
        std::vector<int64_t> v;
        for (const P& x : t->items) {
            XS_CHECK(x->kind == Obj::Kind::Int, where_, ": a size or stride that is not an int");
            v.push_back(x->i);
        }
        return v;
    }
    P reduce(const P& fn, const P& args) {
        XS_CHECK(fn->kind == Obj::Kind::Global && args->kind == Obj::Kind::Tuple, where_, ": REDUCE of a ",
                 kind_name(fn->kind));
        const std::vector<P>& a = args->items;
        if (fn->s == "collections.OrderedDict") {
            XS_CHECK(a.empty(), where_, ": an OrderedDict built from arguments");
            return make(Obj::Kind::Dict);
        }
        if (fn->s == "torch._utils._rebuild_parameter") {
            XS_CHECK(!a.empty() && a[0]->kind == Obj::Kind::Tensor, where_, ": a parameter without its tensor");
            return a[0];
        }
        if (fn->s == "torch._utils._rebuild_tensor_v2") {
            XS_CHECK(a.size() >= 4 && a[0]->kind == Obj::Kind::Storage && a[1]->kind == Obj::Kind::Int, where_,
                     ": _rebuild_tensor_v2 with unexpected arguments");
            return tensor(*a[0], a[1]->i, ints(a[2]), ints(a[3]));
        }
        fail(where_, ": the checkpoint pickles ", fn->s, "; only a state dict of tensors is read");
    }
    P tensor(const Obj& storage, int64_t offset, const std::vector<int64_t>& size, const std::vector<int64_t>& stride) {
        XS_CHECK(size.size() == stride.size(), where_, ": a tensor's size and stride differ in rank");
        int64_t expect = 1, numel = 1;
        for (size_t d = size.size(); d-- > 0;) {
            XS_CHECK(size[d] == 1 || stride[d] == expect, where_, ": a tensor that is not contiguous (size ",
                     dims_to_string(Dims(size.begin(), size.end())), ")");
            expect *= size[d];
            numel *= size[d];
        }
        const auto it = entries_.find(prefix_ + "data/" + storage.s);
        XS_CHECK(it != entries_.end(), where_, ": no data/", storage.s, " in the archive");
        const size_t elem = dtype_size(storage.dtype);
        XS_CHECK(it->second.n >= static_cast<size_t>(storage.i) * elem && offset >= 0 && offset + numel <= storage.i,
                 where_, ": a tensor past the end of storage ", storage.s);
        P o = make(Obj::Kind::Tensor);
        o->tensor.dtype = storage.dtype;
        o->tensor.shape = Dims(size.begin(), size.end());
        o->tensor.data = it->second.p + static_cast<size_t>(offset) * elem;
        return o;
    }

    const uint8_t* p_;
    const uint8_t* end_;
    const std::unordered_map<std::string, Bytes>& entries_;
    std::string prefix_;
    std::string where_;
    std::vector<P> stack_;
    std::unordered_map<uint64_t, P> memo_;
};

}  // namespace

TorchCheckpoint::TorchCheckpoint(const std::filesystem::path& path, const std::string& key) : file_(path) {
    const std::string where = path.string();
    const auto* data = reinterpret_cast<const uint8_t*>(file_.data());
    const std::unordered_map<std::string, Bytes> entries = zip_entries(data, file_.size(), where);
    std::string pkl;
    for (const auto& [name, bytes] : entries) {
        const bool is_pkl = name == "data.pkl" || (name.size() > 9 && name.ends_with("/data.pkl"));
        if (!is_pkl) continue;
        XS_CHECK(pkl.empty(), where, ": two data.pkl entries");
        pkl = name;
    }
    XS_CHECK(!pkl.empty(), where, ": no data.pkl (not a checkpoint torch.save wrote)");
    const std::string prefix = pkl.substr(0, pkl.size() - 8);
    if (const auto it = entries.find(prefix + "byteorder"); it != entries.end()) {
        XS_CHECK(std::string(reinterpret_cast<const char*>(it->second.p), it->second.n) == "little", where,
                 ": a big-endian checkpoint");
    }
    P root = Unpickler(entries.at(pkl), entries, prefix, where).run();
    if (root->kind == Obj::Kind::Tensor) {
        XS_CHECK(key.empty(), where, ": key '", key, "' requested from a single-tensor checkpoint");
        tensors_[""] = root->tensor;
        return;
    }
    XS_CHECK(root->kind == Obj::Kind::Dict, where, ": the pickled object is not a dict or tensor");
    if (!key.empty()) {
        for (const auto& [k, v] : root->dict) {
            if (k->kind == Obj::Kind::Str && k->s == key && v->kind == Obj::Kind::Dict) root = v;
        }
    }
    for (const auto& [k, v] : root->dict) {
        XS_CHECK(k->kind == Obj::Kind::Str, where, ": a state dict key that is not a string");
        if (v->kind == Obj::Kind::Tensor) {
            tensors_[k->s] = v->tensor;
        } else if (v->kind == Obj::Kind::Dict) {
            for (const auto& [sk, sv] : v->dict) {
                XS_CHECK(sk->kind == Obj::Kind::Str, where, ": a nested state dict key under '", k->s,
                         "' that is not a string");
                XS_CHECK(sv->kind == Obj::Kind::Tensor, where, ": '", k->s, ".", sk->s, "' is not a tensor");
                tensors_[k->s + "." + sk->s] = sv->tensor;
            }
        } else {
            fail(where, ": '", k->s, "' is not a tensor or state dict");
        }
    }
}

}  // namespace xs
