#include "io/gguf.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>

#include "util/error.h"

namespace xs::gguf {
namespace {

constexpr std::array<char, 4> kMagic = {'G', 'G', 'U', 'F'};
constexpr uint32_t kMaxDims = 4;  // ggml's GGML_MAX_DIMS
constexpr int kMaxNesting = 8;    // arrays of arrays of ...
constexpr int64_t kMaxParts = 99999;  // a part's name numbers it in five digits

// `-00002-of-00003.gguf`: the end of a part's name.
std::string part_suffix(int no, int count) {
    char s[32];
    std::snprintf(s, sizeof s, "-%05d-of-%05d.gguf", no, count);
    return s;
}

// Bytes of one value of a fixed-size type; 0 for strings and arrays.
size_t fixed_size(ValueType t) {
    switch (t) {
        case ValueType::U8:
        case ValueType::I8:
        case ValueType::Bool:
            return 1;
        case ValueType::U16:
        case ValueType::I16:
            return 2;
        case ValueType::U32:
        case ValueType::I32:
        case ValueType::F32:
            return 4;
        case ValueType::U64:
        case ValueType::I64:
        case ValueType::F64:
            return 8;
        case ValueType::String:
        case ValueType::Array:
            return 0;
    }
    return 0;
}

bool is_integer(ValueType t) {
    switch (t) {
        case ValueType::U8:
        case ValueType::I8:
        case ValueType::U16:
        case ValueType::I16:
        case ValueType::U32:
        case ValueType::I32:
        case ValueType::U64:
        case ValueType::I64:
            return true;
        default:
            return false;
    }
}

template <typename T>
T load(const std::byte* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));  // little-endian, like every host this builds for
    return v;
}

// An integer of type `t` at `p`; nullopt for a u64 beyond the int64 range.
std::optional<int64_t> load_int(ValueType t, const std::byte* p) {
    switch (t) {
        case ValueType::U8:
            return load<uint8_t>(p);
        case ValueType::I8:
            return load<int8_t>(p);
        case ValueType::U16:
            return load<uint16_t>(p);
        case ValueType::I16:
            return load<int16_t>(p);
        case ValueType::U32:
            return load<uint32_t>(p);
        case ValueType::I32:
            return load<int32_t>(p);
        case ValueType::I64:
            return load<int64_t>(p);
        case ValueType::U64: {
            const auto v = load<uint64_t>(p);
            if (v > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return std::nullopt;
            return static_cast<int64_t>(v);
        }
        default:
            return std::nullopt;
    }
}

// Bounds-checked reading of the header: every read names what it reads, and a file too short for it is refused as
// truncated.
class Cursor {
public:
    Cursor(const std::byte* begin, size_t size, const std::filesystem::path& path)
        : begin_(begin), size_(size), path_(path) {}

    size_t pos() const { return pos_; }
    const std::byte* here() const { return begin_ + pos_; }
    size_t left() const { return size_ - pos_; }

    void need(uint64_t n, std::string_view what) const {
        if (n > left()) {
            fail("GGUF '", path_.string(), "' is truncated: ", what, " at byte ", pos_, " needs ", n,
                 " bytes, the file has ", left(), " left");
        }
    }
    void skip(uint64_t n, std::string_view what) {
        need(n, what);
        pos_ += static_cast<size_t>(n);
    }
    template <typename T>
    T read(std::string_view what) {
        need(sizeof(T), what);
        const T v = load<T>(here());
        pos_ += sizeof(T);
        return v;
    }
    // `count` entries of at least `smallest` bytes each must fit in what is left.
    void need_entries(uint64_t count, size_t smallest, std::string_view what) const {
        if (count > left() / smallest) {
            fail("GGUF '", path_.string(), "' is truncated: ", what, " at byte ", pos_, " declares ", count,
                 " entries, more than the ", left(), " bytes left can hold");
        }
    }
    std::string_view string(std::string_view what) {
        const auto n = read<uint64_t>(what);
        need(n, what);
        const std::string_view s(reinterpret_cast<const char*>(here()), static_cast<size_t>(n));
        pos_ += static_cast<size_t>(n);
        return s;
    }
    const std::filesystem::path& path() const { return path_; }

private:
    const std::byte* begin_;
    size_t size_;
    size_t pos_ = 0;
    const std::filesystem::path& path_;
};

ValueType read_type(Cursor& c, std::string_view key) {
    const auto t = c.read<uint32_t>("a value type");
    if (t > static_cast<uint32_t>(ValueType::F64)) {
        fail("GGUF '", c.path().string(), "': metadata '", key, "' has unknown value type ", t);
    }
    return static_cast<ValueType>(t);
}

struct Parsed {
    ValueType type;
    ValueType element = ValueType::U8;
    uint64_t count = 0;
    const std::byte* data = nullptr;
    size_t bytes = 0;
};

// The value of `type` at the cursor, which moves past it. An array's elements are all walked, so that whatever
// accessor reads them later stays inside the file.
Parsed parse_value(Cursor& c, ValueType type, std::string_view key, int depth) {
    Parsed p{type};
    const std::string what = str_cat("the value of '", key, "'");
    if (const size_t size = fixed_size(type)) {
        p.data = c.here();
        p.bytes = size;
        c.skip(size, what);
        return p;
    }
    if (type == ValueType::String) {
        const std::string_view s = c.string(what);
        p.data = reinterpret_cast<const std::byte*>(s.data());
        p.bytes = s.size();
        return p;
    }
    if (depth >= kMaxNesting) fail("GGUF '", c.path().string(), "': metadata '", key, "' nests arrays too deeply");
    p.element = read_type(c, key);
    p.count = c.read<uint64_t>(what);
    p.data = c.here();
    const size_t start = c.pos();
    if (const size_t size = fixed_size(p.element)) {
        c.need_entries(p.count, size, what);
        c.skip(p.count * size, what);
    } else {
        // A string is at least its 8-byte length, an array its type and count.
        c.need_entries(p.count, p.element == ValueType::String ? 8 : 12, what);
        for (uint64_t i = 0; i < p.count; ++i) {
            if (p.element == ValueType::String) {
                c.string(what);
            } else {
                parse_value(c, ValueType::Array, key, depth + 1);
            }
        }
    }
    p.bytes = c.pos() - start;
    return p;
}

// What the engine holds a tensor of a ggml type as: F32, F16, BF16, or a block format kept byte for byte.
struct Storage {
    DType dtype;
    BlockFormat block = BlockFormat::Q4_0;
};
std::optional<Storage> storage_of(uint32_t type) {
    switch (type) {
        case 0:
            return Storage{DType::F32};
        case 1:
            return Storage{DType::F16};
        case 30:
            return Storage{DType::BF16};
        default:
            break;
    }
    if (const auto block = block_format_from_name(ggml_type_name(type))) return Storage{DType::Block, *block};
    return std::nullopt;
}

std::string supported_types() {
    std::string list = "F32, F16, BF16";
    for (int i = 0; i < kGgufBlockFormats; ++i)
        list += str_cat(", ", block_format_name(static_cast<BlockFormat>(i)));
    return list;
}

}  // namespace

std::string_view value_type_name(ValueType t) {
    switch (t) {
        case ValueType::U8:
            return "u8";
        case ValueType::I8:
            return "i8";
        case ValueType::U16:
            return "u16";
        case ValueType::I16:
            return "i16";
        case ValueType::U32:
            return "u32";
        case ValueType::I32:
            return "i32";
        case ValueType::F32:
            return "f32";
        case ValueType::Bool:
            return "bool";
        case ValueType::String:
            return "string";
        case ValueType::Array:
            return "array";
        case ValueType::U64:
            return "u64";
        case ValueType::I64:
            return "i64";
        case ValueType::F64:
            return "f64";
    }
    return "?";
}

std::string ggml_type_name(uint32_t type) {
    // ggml.h's enum ggml_type; the codes it no longer reads keep their names, so a refusal can say what a file holds.
    static constexpr std::array<const char*, 44> kNames = {
        "F32",        "F16",        "Q4_0",       "Q4_1",  "Q4_2",     "Q4_3",     "Q5_0",     "Q5_1",    "Q8_0",
        "Q8_1",       "Q2_K",       "Q3_K",       "Q4_K",  "Q5_K",     "Q6_K",     "Q8_K",     "IQ2_XXS", "IQ2_XS",
        "IQ3_XXS",    "IQ1_S",      "IQ4_NL",     "IQ3_S", "IQ2_S",    "IQ4_XS",   "I8",       "I16",     "I32",
        "I64",        "F64",        "IQ1_M",      "BF16",  "Q4_0_4_4", "Q4_0_4_8", "Q4_0_8_8", "TQ1_0",   "TQ2_0",
        "IQ4_NL_4_4", "IQ4_NL_4_8", "IQ4_NL_8_8", "MXFP4", "NVFP4",    "Q1_0",     "Q2_0",     "F8_E4M3",
    };
    if (type < kNames.size()) return kNames[type];
    return str_cat("type ", type);
}

void Value::wrong_type(std::string_view wanted) const {
    std::string got(value_type_name(type_));
    if (type_ == ValueType::Array) got = str_cat("array of ", value_type_name(element_type_));
    fail("GGUF metadata '", key_, "' is ", got, ", not ", wanted);
}

void Value::need_array() const {
    if (type_ != ValueType::Array) wrong_type("an array");
}

int64_t Value::as_int() const {
    if (!is_integer(type_)) wrong_type("an integer");
    const auto v = load_int(type_, data_);
    if (!v) fail("GGUF metadata '", key_, "' is ", load<uint64_t>(data_), ", beyond the int64 range");
    return *v;
}

double Value::as_float() const {
    if (type_ == ValueType::F32) return load<float>(data_);
    if (type_ == ValueType::F64) return load<double>(data_);
    wrong_type("a float");
}

bool Value::as_bool() const {
    if (type_ != ValueType::Bool) wrong_type("a bool");
    return load<uint8_t>(data_) != 0;
}

std::string_view Value::as_string() const {
    if (type_ != ValueType::String) wrong_type("a string");
    return {reinterpret_cast<const char*>(data_), bytes_};
}

ValueType Value::element_type() const {
    need_array();
    return element_type_;
}

uint64_t Value::size() const {
    need_array();
    return count_;
}

std::vector<std::string_view> Value::strings() const {
    need_array();
    if (element_type_ != ValueType::String) wrong_type("an array of strings");
    std::vector<std::string_view> out;
    out.reserve(static_cast<size_t>(count_));
    const std::byte* p = data_;
    for (uint64_t i = 0; i < count_; ++i) {
        const auto n = static_cast<size_t>(load<uint64_t>(p));
        out.emplace_back(reinterpret_cast<const char*>(p + 8), n);
        p += 8 + n;
    }
    return out;
}

std::vector<int64_t> Value::ints() const {
    need_array();
    if (!is_integer(element_type_)) wrong_type("an array of integers");
    const size_t size = fixed_size(element_type_);
    std::vector<int64_t> out;
    out.reserve(static_cast<size_t>(count_));
    for (uint64_t i = 0; i < count_; ++i) {
        const auto v = load_int(element_type_, data_ + i * size);
        if (!v) fail("GGUF metadata '", key_, "' element ", i, " is beyond the int64 range");
        out.push_back(*v);
    }
    return out;
}

std::vector<double> Value::floats() const {
    need_array();
    if (element_type_ != ValueType::F32 && element_type_ != ValueType::F64) wrong_type("an array of floats");
    std::vector<double> out;
    out.reserve(static_cast<size_t>(count_));
    for (uint64_t i = 0; i < count_; ++i) {
        out.push_back(element_type_ == ValueType::F32 ? load<float>(data_ + i * 4) : load<double>(data_ + i * 8));
    }
    return out;
}

std::vector<bool> Value::bools() const {
    need_array();
    if (element_type_ != ValueType::Bool) wrong_type("an array of bools");
    std::vector<bool> out;
    out.reserve(static_cast<size_t>(count_));
    for (uint64_t i = 0; i < count_; ++i)
        out.push_back(load<uint8_t>(data_ + i) != 0);
    return out;
}

bool Value::same_as(const Value& other) const {
    if (type_ != other.type_ || bytes_ != other.bytes_) return false;
    if (type_ == ValueType::Array && (element_type_ != other.element_type_ || count_ != other.count_)) return false;
    return bytes_ == 0 || std::memcmp(data_, other.data_, bytes_) == 0;
}

std::vector<Value> Value::elements() const {
    need_array();
    std::vector<Value> out;
    out.reserve(static_cast<size_t>(count_));
    const std::filesystem::path none;
    Cursor c(data_, bytes_, none);  // parse_value walked these bytes already: they are in the file
    for (uint64_t i = 0; i < count_; ++i) {
        const Parsed p = parse_value(c, element_type_, key_, 1);
        out.push_back(Value(key_, p.type, p.element, p.count, p.data, p.bytes));
    }
    return out;
}

int64_t TensorInfo::numel() const {
    int64_t n = 1;
    for (const int64_t d : dims)
        n *= d;
    return n;
}

Dims TensorInfo::shape() const {
    return Dims(dims.rbegin(), dims.rend());
}

TensorView TensorInfo::view(Dims shape) const {
    XS_CHECK(xs::numel(shape) == numel() && (dtype != DType::Block || shape.back() == cols()), "GGUF tensor '", name,
             "' ", dims_to_string(this->shape()), " cannot be viewed as ", dims_to_string(shape));
    TensorView v;
    v.dtype = dtype;
    v.shape = std::move(shape);
    v.data = data;
    v.block = block;
    return v;
}

File::File(const std::filesystem::path& path) {
    maps_.emplace_back(path);
    std::vector<TensorInfo> tensors;
    parts_.push_back(read_part(maps_.front(), 0, values_, tensors));
    for (size_t i = 0; i < values_.size(); ++i)
        value_index_.emplace(values_[i].key(), i);
    if (const Value* count = find("split.count"); count != nullptr && count->as_int() > 1) {
        read_other_parts(count->as_int(), tensors);
    }
    tensors_ = std::move(tensors);
    for (size_t i = 0; i < tensors_.size(); ++i) {
        const TensorInfo& t = tensors_[i];
        const auto [it, fresh] = tensor_index_.emplace(t.name, i);
        if (fresh) continue;
        const int first = tensors_[it->second].part;
        if (first == t.part) fail("GGUF '", parts_[t.part].path.string(), "': tensor '", t.name, "' appears twice");
        fail("GGUF '", path.string(), "': tensor '", t.name, "' is in part ", first + 1, " and in part ", t.part + 1,
             ": the parts disagree");
    }
}

void File::read_other_parts(int64_t count, std::vector<TensorInfo>& tensors) {
    const std::string where = str_cat("GGUF '", path().string(), "'");
    const auto split_int = [&](const std::vector<Value>& values, std::string_view key, std::string_view part) {
        for (const Value& v : values) {
            if (v.key() == key) return v.as_int();
        }
        fail(part, " is one of a model's ", count, " parts (split.count) but has no ", key);
    };
    if (count > kMaxParts) fail(where, ": split.count ", count, " is more parts than a part's name can number");
    const std::optional<SplitName> name = split_name(path());
    if (const int64_t no = split_int(values_, "split.no", where); no != 0) {
        fail(where, " is part ", no + 1, " of a model split into ", count, " files: give its first part",
             name ? str_cat(", ", split_path(name->prefix, 1, static_cast<int>(count)).filename().string()) : "");
    }
    const int64_t total = split_int(values_, "split.tensors.count", where);
    if (!name || name->no != 1 || name->count != count) {
        fail(where, " is the first of ", count, " parts (split.count), but is not named <name>",
             part_suffix(1, static_cast<int>(count)), ": the other parts are found by that name");
    }
    maps_.reserve(static_cast<size_t>(count));
    for (int k = 1; k < count; ++k) {
        const std::filesystem::path p = split_path(name->prefix, k + 1, static_cast<int>(count));
        if (!std::filesystem::exists(p)) {
            fail(where, " is part 1 of ", count, ": part ", k + 1, ", ", p.string(), ", is missing");
        }
        maps_.emplace_back(p);
        std::vector<Value> values;
        parts_.push_back(read_part(maps_.back(), k, values, tensors));
        const std::string part = str_cat("GGUF '", p.string(), "'");
        if (const int64_t no = split_int(values, "split.no", part); no != k) {
            fail(part, " says it is part ", no + 1, " (split.no), not part ", k + 1, ": the parts disagree");
        }
        split_int(values, "split.count", part);
        split_int(values, "split.tensors.count", part);
        // A part's own: its number and the alignment of its tensors. Every other value is the first part's.
        for (const Value& v : values) {
            if (v.key() == "split.no" || v.key() == "general.alignment") continue;
            const Value* first = find(v.key());
            if (first == nullptr || !first->same_as(v)) {
                const char* how = first == nullptr ? "is not in part 1" : "differs from part 1's";
                fail(part, ": metadata '", v.key(), "' ", how, ": the parts disagree");
            }
        }
    }
    if (static_cast<int64_t>(tensors.size()) != total) {
        fail(where, ": the ", count, " parts hold ", tensors.size(), " tensors, split.tensors.count says ", total,
             ": the parts disagree");
    }
}

File::Part File::read_part(const MappedFile& map, int part, std::vector<Value>& values,
                           std::vector<TensorInfo>& tensors) {
    const std::string where = str_cat("GGUF '", map.path().string(), "'");
    Part info;
    info.path = map.path();
    info.size = map.size();
    Cursor c(map.data(), map.size(), map.path());
    if (map.size() < kMagic.size() || std::memcmp(map.data(), kMagic.data(), kMagic.size()) != 0) {
        fail(map.path().string(), " is not a GGUF file (its first bytes are not 'GGUF')");
    }
    c.skip(kMagic.size(), "the magic");
    info.version = c.read<uint32_t>("the version");
    if (info.version != 2 && info.version != 3) {
        if ((info.version & 0xFFFF) == 0) fail(where, " is big-endian; only little-endian GGUF files are read");
        fail(where, " is GGUF version ", info.version, "; versions 2 and 3 are read");
    }
    const auto n_tensors = c.read<uint64_t>("the tensor count");
    const auto n_values = c.read<uint64_t>("the metadata count");

    // A key, its type and value take at least 13 bytes; a tensor's name, dimensions, type and offset 32.
    c.need_entries(n_values, 13, "the metadata");
    std::map<std::string_view, size_t, std::less<>> keys;
    for (uint64_t i = 0; i < n_values; ++i) {
        const std::string_view key = c.string("a metadata key");
        const ValueType type = read_type(c, key);
        const Parsed p = parse_value(c, type, key, 0);
        if (!keys.emplace(key, i).second) fail(where, ": metadata '", key, "' appears twice");
        const Value v(key, p.type, p.element, p.count, p.data, p.bytes);
        if (key == "general.alignment") {
            if (v.type() != ValueType::U32) v.wrong_type("a u32");
            info.alignment = static_cast<uint32_t>(v.as_int());
            if (info.alignment == 0 || (info.alignment & (info.alignment - 1)) != 0) {
                fail(where, ": general.alignment ", info.alignment, " is not a power of two");
            }
        }
        values.push_back(v);
    }

    c.need_entries(n_tensors, 32, "the tensor table");
    const size_t first = tensors.size();
    tensors.reserve(first + static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo t;
        t.part = part;
        t.name = std::string(c.string("a tensor name"));
        const auto n_dims = c.read<uint32_t>("a tensor's dimension count");
        if (n_dims == 0 || n_dims > kMaxDims) {
            fail(where, ": tensor '", t.name, "' has ", n_dims, " dimensions (1 to ", kMaxDims, " are read)");
        }
        int64_t numel = 1;
        for (uint32_t d = 0; d < n_dims; ++d) {
            const auto n = c.read<uint64_t>("a tensor dimension");
            if (n == 0 || n > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
                static_cast<int64_t>(n) > std::numeric_limits<int64_t>::max() / numel) {
                fail(where, ": tensor '", t.name, "' has dimension ", n, ", which this reader refuses");
            }
            t.dims.push_back(static_cast<int64_t>(n));
            numel *= static_cast<int64_t>(n);
        }
        t.ggml_type = c.read<uint32_t>("a tensor type");
        t.offset = c.read<uint64_t>("a tensor offset");
        const auto storage = storage_of(t.ggml_type);
        if (!storage) {
            fail(where, ": tensor '", t.name, "' has type ", ggml_type_name(t.ggml_type),
                 ", which xpu-serve does not read (it reads ", supported_types(), ")");
        }
        t.dtype = storage->dtype;
        t.block = storage->block;
        if (t.dtype == DType::Block) {
            const BlockLayout l = block_layout(t.block);
            if (t.cols() % l.weights != 0) {
                fail(where, ": tensor '", t.name, "' (", t.type_name(), ") has rows of ", t.cols(),
                     " columns, not a whole number of blocks of ", l.weights);
            }
            t.nbytes = block_storage_bytes(t.block, numel);
        } else {
            if (static_cast<uint64_t>(numel) > map.size()) {
                fail(where, " is truncated: tensor '", t.name, "' holds ", numel, " values, more than the file's ",
                     map.size(), " bytes");
            }
            t.nbytes = storage_bytes(t.dtype, numel);
        }
        tensors.push_back(std::move(t));
    }

    const uint64_t a = info.alignment;
    info.data_offset = (static_cast<uint64_t>(c.pos()) + a - 1) / a * a;
    const uint64_t data_size = map.size() > info.data_offset ? map.size() - info.data_offset : 0;
    for (size_t i = first; i < tensors.size(); ++i) {
        TensorInfo& t = tensors[i];
        if (t.offset % a != 0) {
            fail(where, ": tensor '", t.name, "' starts at offset ", t.offset, ", not a multiple of the alignment ", a);
        }
        if (t.offset > data_size || t.nbytes > data_size - t.offset) {
            fail(where, " is truncated: tensor '", t.name, "' needs bytes ", info.data_offset + t.offset, " to ",
                 info.data_offset + t.offset + t.nbytes, ", the file has ", map.size());
        }
        t.data = map.data() + info.data_offset + t.offset;
    }
    return info;
}

const Value* File::find(std::string_view key) const {
    const auto it = value_index_.find(key);
    return it == value_index_.end() ? nullptr : &values_[it->second];
}

const Value& File::get(std::string_view key) const {
    const Value* v = find(key);
    if (v == nullptr) fail("GGUF '", path().string(), "' has no metadata '", key, "'");
    return *v;
}

const TensorInfo* File::find_tensor(std::string_view name) const {
    const auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

bool has_gguf_magic(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::array<char, 4> head{};
    return in.read(head.data(), head.size()) && head == kMagic;
}

std::optional<SplitName> split_name(const std::filesystem::path& path) {
    const std::string s = path.string();
    constexpr size_t kSuffix = 20;  // "-00002-of-00003.gguf"
    if (s.size() <= kSuffix) return std::nullopt;
    const std::string_view end = std::string_view(s).substr(s.size() - kSuffix);
    const auto digits = [&](size_t at) {
        int n = 0;
        for (size_t i = at; i < at + 5; ++i) {
            if (end[i] < '0' || end[i] > '9') return -1;
            n = n * 10 + (end[i] - '0');
        }
        return n;
    };
    const int no = digits(1), count = digits(10);
    if (end[0] != '-' || end.substr(6, 4) != "-of-" || no < 1 || count < no) return std::nullopt;
    if (end.substr(15) != ".gguf") return std::nullopt;
    return SplitName{s.substr(0, s.size() - kSuffix), no, count};
}

std::filesystem::path split_path(const std::string& prefix, int no, int count) {
    return prefix + part_suffix(no, count);
}

std::string model_name(const std::filesystem::path& path) {
    if (const std::optional<SplitName> part = split_name(path)) {
        return std::filesystem::path(part->prefix).filename().string();
    }
    return path.stem().string();
}

}  // namespace xs::gguf
