#include "hub/select.h"

#include <algorithm>
#include <cctype>
#include <set>

#include "io/gguf.h"
#include "util/error.h"
#include "util/log.h"

namespace xs::hub {

namespace {

std::string upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::toupper(c); });
    return s;
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

std::string basename(const std::string& path) {
    const size_t slash = path.rfind('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

std::string extension(const std::string& path) {
    const std::string base = basename(path);
    const size_t dot = base.rfind('.');
    return dot == std::string::npos ? std::string() : lower(base.substr(dot));
}

std::string top_folder(const std::string& path) {
    const size_t slash = path.find('/');
    return slash == std::string::npos ? std::string() : path.substr(0, slash);
}

std::string folder_of(const std::string& path) {
    const size_t slash = path.rfind('/');
    return slash == std::string::npos ? std::string() : path.substr(0, slash);
}

// A GGUF file's name without its extension and without a split part's "-00001-of-00003".
std::string gguf_stem(const std::string& path, bool* split) {
    *split = gguf::split_name(path).has_value();
    return gguf::model_name(path);
}

// Whether a GGUF file's name ends in the quantization tag `quant` (case aside): "...-Q4_K_M", "....Q4_K_M".
bool has_quant(const std::string& stem, const std::string& quant) {
    const std::string s = upper(stem), q = upper(quant);
    if (s == q) return true;
    if (s.size() <= q.size() || s.compare(s.size() - q.size(), q.size(), q) != 0) return false;
    const char before = s[s.size() - q.size() - 1];
    return before == '-' || before == '.' || before == '_';
}

const std::set<std::string> kOtherWeights = {".bin", ".pt", ".pth", ".ckpt", ".pkl", ".h5", ".msgpack", ".ot",
                                             ".onnx", ".onnx_data", ".tflite", ".mlmodel", ".gguf", ".npz", ".pb"};
const std::set<std::string> kMedia = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp", ".mp4",
                                      ".mov", ".mp3", ".wav", ".pdf"};
const std::set<std::string> kSkippedFolders = {"onnx", "openvino", "coreml", "original", "assets", "images",
                                               "media", "figures", ".eval_results", "eval", "evals", "metrics",
                                               "magic_prompt_lora"};

struct Candidate {
    std::string path, stem;
    bool split = false;
    // Which model it is (its folder and stem): the parts of a split model are one.
    std::string model() const { return folder_of(path) + "/" + stem; }
};

// The length of the prefix that marks a GGUF repository's drafter files (llama.cpp's draft models: `mtp-*.gguf`, and
// `dspark-*.gguf` for a DSpark drafter); 0 for any other file. `base`: a file's name in lower case.
size_t drafter_prefix(std::string_view base) {
    for (const std::string_view prefix : {"mtp-", "dspark-"}) {
        if (base.substr(0, prefix.size()) == prefix) return prefix.size();
    }
    return 0;
}

std::string list_of(const std::vector<Candidate>& cs) {
    std::string s;
    for (const Candidate& c : cs)
        s += (s.empty() ? "" : ", ") + basename(c.path);
    return s;
}

// How many models `cs` are files of.
size_t models(const std::vector<Candidate>& cs) {
    std::set<std::string> m;
    for (const Candidate& c : cs)
        m.insert(c.model());
    return m.size();
}

// The files of one model (candidates of one folder and stem): the file, or every part of a split one in order, part 1
// first. A part missing from the listing, or parts that number the model differently, are refused by name.
std::vector<std::string> model_files(const RepoListing& l, const std::string& quant, const std::vector<Candidate>& cs) {
    const std::string what = quant.empty() ? std::string("default") : quant;
    if (cs.size() == 1 && !cs.front().split) return {cs.front().path};
    const auto first = gguf::split_name(cs.front().path);
    const int count = first ? first->count : 0;
    std::vector<std::string> parts(static_cast<size_t>(count));
    for (const Candidate& c : cs) {
        const auto n = gguf::split_name(c.path);
        if (!n || n->count != count || !parts[static_cast<size_t>(n->no - 1)].empty()) {
            fail(l.repo, ": the ", what, " file is not one file or the parts of one: ", list_of(cs));
        }
        parts[static_cast<size_t>(n->no - 1)] = c.path;
    }
    for (int no = 1; no <= count; ++no) {
        if (parts[static_cast<size_t>(no - 1)].empty()) {
            fail(l.repo, ": the ", what, " file is split into ", count, " parts and the repository lacks part ", no,
                 " (it has ", list_of(cs), ")");
        }
    }
    return parts;
}

Selection select_gguf(const RepoListing& l, const HubSpec& spec, FileRole role) {
    std::vector<Candidate> cs;
    for (const RepoFile& f : l.files) {
        if (extension(f.path) != ".gguf") continue;
        const std::string base = lower(basename(f.path));
        const bool drafter = drafter_prefix(base) > 0;
        if (base.rfind("mmproj", 0) == 0 || base.rfind("imatrix", 0) == 0) continue;
        if (drafter != (role == FileRole::Drafter)) continue;
        Candidate c;
        c.path = f.path;
        c.stem = gguf_stem(f.path, &c.split);
        cs.push_back(std::move(c));
    }
    const char* what = role == FileRole::Drafter ? "drafter (mtp-*.gguf, dspark-*.gguf) " : "";
    if (cs.empty()) fail(l.repo, " has no ", what, "GGUF file");
    std::string quant = spec.quant;
    std::vector<Candidate> match;
    const auto pick = [&](const std::string& q) {
        match.clear();
        for (const Candidate& c : cs) {
            if (has_quant(c.stem, q)) match.push_back(c);
        }
    };
    if (quant.empty()) {
        pick(role == FileRole::Drafter ? "Q8_0" : "Q4_K_M");
        if (match.empty() && role == FileRole::Model) pick("Q8_0");  // a repository without Q4_K_M: its Q8_0
        if (match.empty() && models(cs) == 1) match = cs;
        if (match.empty()) {
            fail(l.repo, " has several ", what, "GGUF files; name one by its quantization (", spec.repo,
                 ":<QUANT>): ", list_of(cs));
        }
    } else {
        pick(quant);
        if (match.empty()) fail(l.repo, " has no ", what, "GGUF file of quantization ", quant, "; it has ", list_of(cs));
    }
    // "Q4_K_M" names "<model>-Q4_K_M" before an Unsloth dynamic "<model>-UD-Q4_K_M".
    if (match.size() > 1 && upper(quant).rfind("UD-", 0) != 0) {
        std::vector<Candidate> plain;
        for (const Candidate& c : match) {
            if (upper(c.stem).find("UD-") == std::string::npos) plain.push_back(c);
        }
        if (!plain.empty()) match = plain;
    }
    if (models(match) > 1) fail(l.repo, ": quantization ", quant, " names several files: ", list_of(match));
    const std::vector<std::string> files = model_files(l, quant, match);
    return {files, files.front()};
}

}  // namespace

std::string HubSpec::name() const { return quant.empty() ? repo : repo + ":" + quant; }

HubSpec parse_hub_spec(std::string_view text) {
    HubSpec s;
    std::string rest(text);
    for (const std::string_view prefix : {"https://huggingface.co/", "http://huggingface.co/", "huggingface.co/"}) {
        if (rest.rfind(prefix, 0) == 0) {
            rest.erase(0, prefix.size());
            break;
        }
    }
    while (!rest.empty() && rest.back() == '/') rest.pop_back();
    if (const size_t colon = rest.find(':'); colon != std::string::npos) {
        s.quant = rest.substr(colon + 1);
        rest.resize(colon);
        if (s.quant.empty()) fail("'", text, "': a quantization after ':' is empty");
    }
    if (const size_t at = rest.find('@'); at != std::string::npos) {
        s.revision = rest.substr(at + 1);
        rest.resize(at);
        if (s.revision.empty()) fail("'", text, "': a revision after '@' is empty");
    }
    s.repo = rest;
    const size_t slash = s.repo.find('/');
    if (slash == std::string::npos || slash == 0 || slash + 1 == s.repo.size() ||
        s.repo.find('/', slash + 1) != std::string::npos) {
        fail("'", text, "' is not a Hugging Face repository: org/name, or org/name:QUANT for a GGUF file of it");
    }
    // For Ideogram 4.6 dev, only the compact NF4 release is supported (redirect BF16 ref and FP8 aliases).
    const std::string repo_lo = lower(s.repo);
    if (repo_lo == "ideogram-ai/ideogram-4.6-dev" || repo_lo == "ideogram-ai/ideogram-4.6-dev-fp8") {
        log::warn("Ideogram 4.6: only the NF4 checkpoint (ideogram-ai/Ideogram-4.6-dev-nf4) is supported; "
                  "redirecting '",
                  s.repo, "' -> 'ideogram-ai/Ideogram-4.6-dev-nf4'");
        s.repo = "ideogram-ai/Ideogram-4.6-dev-nf4";
    }
    return s;
}

Selection select_files(const RepoListing& l, const HubSpec& spec, FileRole role) {
    const bool has_safetensors = std::any_of(l.files.begin(), l.files.end(), [](const RepoFile& f) {
        return extension(f.path) == ".safetensors";
    });
    const bool has_gguf = std::any_of(l.files.begin(), l.files.end(), [](const RepoFile& f) {
        return extension(f.path) == ".gguf";
    });
    const bool has_kokoro = std::any_of(l.files.begin(), l.files.end(), [](const RepoFile& f) {
        return f.path == "kokoro-v1_0.pth" || f.path == "kokoro-v1_1-zh.pth";
    });
    if (!spec.quant.empty() || (!has_safetensors && !has_kokoro && has_gguf)) return select_gguf(l, spec, role);
    if (!has_safetensors && !has_kokoro) {
        fail(l.repo, " has no safetensors weights and no GGUF file (xpu-serve reads either)");
    }
    // Subfolders with weights of their own when the top has weights: other variants of the model.
    const bool top_weights = std::any_of(l.files.begin(), l.files.end(), [](const RepoFile& f) {
        return extension(f.path) == ".safetensors" && f.path.find('/') == std::string::npos;
    });
    std::set<std::string> variants;
    for (const RepoFile& f : l.files) {
        if (top_weights && extension(f.path) == ".safetensors" && !top_folder(f.path).empty()) {
            variants.insert(top_folder(f.path));
        }
    }
    Selection s;
    for (const RepoFile& f : l.files) {
        const std::string base = basename(f.path);
        const std::string top = top_folder(f.path);
        if (base == ".gitattributes" || base == ".gitignore" || base == "fp8_scales.safetensors") continue;
        // Native PyTorch files read directly: Fish Audio's codec.pth, Kokoro's checkpoint and voices/*.pt.
        const bool read_natively =
            f.path == "codec.pth" ||
            (has_kokoro && (f.path == "kokoro-v1_0.pth" || f.path == "kokoro-v1_1-zh.pth" ||
                            (top == "voices" && extension(f.path) == ".pt")));
        if (!read_natively && (kOtherWeights.count(extension(f.path)) != 0 || kMedia.count(extension(f.path)) != 0)) {
            continue;
        }
        if (kSkippedFolders.count(top) != 0 || variants.count(top) != 0) continue;
        s.paths.push_back(f.path);
    }
    return s;
}

std::string select_mtp_head(const RepoListing& l, const std::string& model_file) {
    bool split = false;
    const std::string model_stem = upper(gguf_stem(model_file, &split));
    std::vector<Candidate> heads;
    for (const RepoFile& f : l.files) {
        if (extension(f.path) != ".gguf" || drafter_prefix(lower(basename(f.path))) == 0) continue;
        Candidate c;
        c.path = f.path;
        c.stem = gguf_stem(f.path, &c.split);
        if (!c.split) heads.push_back(std::move(c));
    }
    for (const Candidate& h : heads) {  // "mtp-<the model file's name>"
        if (upper(h.stem.substr(drafter_prefix(lower(h.stem)))) == model_stem) return h.path;
    }
    if (heads.size() == 1) return heads.front().path;
    for (const Candidate& h : heads) {
        if (has_quant(h.stem, "Q8_0")) return h.path;
    }
    return {};
}

std::string quant_tag(const std::string& gguf_file) {
    bool split = false;
    const std::string stem = upper(gguf_stem(gguf_file, &split));
    const size_t dash = stem.find_last_of("-.");
    const std::string tag = dash == std::string::npos ? stem : stem.substr(dash + 1);
    bool quant = false;
    for (const char* lead : {"Q", "IQ", "TQ", "F16", "F32", "BF16", "MXFP"}) {
        quant = quant || tag.rfind(lead, 0) == 0;
    }
    if (!quant || tag.size() < 2 || (tag[0] == 'Q' && !std::isdigit(static_cast<unsigned char>(tag[1])))) return {};
    const bool dynamic = dash != std::string::npos && dash >= 3 && stem.compare(dash - 3, 4, "-UD-") == 0;
    return dynamic ? "UD-" + tag : tag;
}

Selection select_by_quant(const RepoListing& l, const std::string& quant) {
    std::vector<Candidate> cs;
    for (const RepoFile& f : l.files) {
        const std::string base = lower(basename(f.path));
        if (extension(f.path) != ".gguf" || base.rfind("mmproj", 0) == 0 || base.rfind("imatrix", 0) == 0 ||
            drafter_prefix(base) > 0) {
            continue;
        }
        Candidate c;
        c.path = f.path;
        c.stem = gguf_stem(f.path, &c.split);
        cs.push_back(std::move(c));
    }
    std::vector<Candidate> match;
    for (const std::string& q : {quant, std::string("Q8_0")}) {
        if (q.empty()) continue;
        for (const Candidate& c : cs) {
            // "Q4_K_M" names "<model>-Q4_K_M", not an Unsloth dynamic "<model>-UD-Q4_K_M"
            if (has_quant(c.stem, q) && (upper(q).rfind("UD-", 0) == 0 || !has_quant(c.stem, "UD-" + q))) {
                match.push_back(c);
            }
        }
        if (!match.empty()) break;
    }
    if (match.empty() && models(cs) == 1) match = cs;
    if (match.empty() || models(match) > 1) return {};
    const std::vector<std::string> files = model_files(l, quant, match);
    return {files, files.front()};
}

std::string select_projector(const RepoListing& l) {
    std::vector<std::string> files;
    for (const RepoFile& f : l.files) {
        if (extension(f.path) == ".gguf" && lower(basename(f.path)).starts_with("mmproj")) files.push_back(f.path);
    }
    for (const char* tag : {"BF16", "F16", "F32"}) {
        for (const std::string& f : files) {
            bool split = false;
            if (has_quant(gguf_stem(f, &split), tag) && !split) return f;
        }
    }
    return files.empty() ? std::string() : files.front();
}

}  // namespace xs::hub
