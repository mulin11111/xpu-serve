#include "models/kokoro/kokoro_g2p.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include <stb_image.h>

#include "util/error.h"

namespace xs::kokoro {
namespace {

struct Lexicon {
    std::unordered_map<std::string, std::string> exact;
    std::unordered_map<std::string, std::string> lower;
};

void parse_tsv(const char* data, size_t len, Lexicon& lex) {
    size_t pos = 0;
    while (pos < len) {
        size_t eol = pos;
        while (eol < len && data[eol] != '\n') ++eol;
        size_t tab = pos;
        while (tab < eol && data[tab] != '\t') ++tab;
        if (tab < eol) {
            std::string word(data + pos, tab - pos);
            std::string ph(data + tab + 1, eol - (tab + 1));
            lex.exact[word] = ph;
            std::string low = word;
            for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (!lex.lower.contains(low)) lex.lower[low] = std::move(ph);
        }
        pos = eol + 1;
    }
}

void load_compressed(std::span<const uint8_t> zdata, Lexicon& lex) {
    int out_len = 0;
    char* raw = stbi_zlib_decode_malloc(reinterpret_cast<const char*>(zdata.data()), static_cast<int>(zdata.size()),
                                        &out_len);
    XS_CHECK(raw != nullptr && out_len > 0, "kokoro: failed to decompress embedded lexicon");
    parse_tsv(raw, static_cast<size_t>(out_len), lex);
    std::free(raw);
}

const Lexicon& get_lexicon(bool british) {
    static std::once_flag once;
    static Lexicon us, gb;
    std::call_once(once, [] {
        load_compressed(us_lexicon_zlib(), us);
        gb = us;
        load_compressed(gb_lexicon_diff_zlib(), gb);
    });
    return british ? gb : us;
}

std::string to_lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string number_to_words(int64_t n) {
    static const char* kOnes[] = {"zero",     "one",     "two",       "three",    "four",
                                  "five",     "six",     "seven",     "eight",    "nine",
                                  "ten",      "eleven",  "twelve",    "thirteen", "fourteen",
                                  "fifteen",  "sixteen", "seventeen", "eighteen", "nineteen"};
    static const char* kTens[] = {"",      "",      "twenty",  "thirty", "forty",
                                  "fifty", "sixty", "seventy", "eighty", "ninety"};
    if (n < 0) return "minus " + number_to_words(-n);
    if (n < 20) return kOnes[n];
    if (n < 100) {
        std::string r = kTens[n / 10];
        if (n % 10) r += " " + std::string(kOnes[n % 10]);
        return r;
    }
    if (n < 1000) {
        std::string r = std::string(kOnes[n / 100]) + " hundred";
        if (n % 100) r += " " + number_to_words(n % 100);
        return r;
    }
    if (n < 1000000) {
        std::string r = number_to_words(n / 1000) + " thousand";
        if (n % 1000) r += " " + number_to_words(n % 1000);
        return r;
    }
    if (n < 1000000000) {
        std::string r = number_to_words(n / 1000000) + " million";
        if (n % 1000000) r += " " + number_to_words(n % 1000000);
        return r;
    }
    std::string r = number_to_words(n / 1000000000) + " billion";
    if (n % 1000000000) r += " " + number_to_words(n % 1000000000);
    return r;
}

std::string digits_to_words(std::string_view digits) {
    static const char* kD[] = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"};
    std::string out;
    for (char c : digits) {
        if (c >= '0' && c <= '9') {
            if (!out.empty()) out += ' ';
            out += kD[c - '0'];
        }
    }
    return out;
}

std::string ordinal_to_words(int64_t n) {
    if (n <= 0) return number_to_words(n);
    std::string base = number_to_words(n);
    const auto ends_with = [&](std::string_view suf) {
        return base.size() >= suf.size() && base.compare(base.size() - suf.size(), suf.size(), suf) == 0;
    };
    const auto replace_end = [&](size_t drop, std::string_view add) {
        return base.substr(0, base.size() - drop) + std::string(add);
    };
    if (ends_with("one")) return replace_end(3, "first");
    if (ends_with("two")) return replace_end(3, "second");
    if (ends_with("three")) return replace_end(5, "third");
    if (ends_with("five")) return replace_end(4, "fifth");
    if (ends_with("eight")) return replace_end(5, "eighth");
    if (ends_with("nine")) return replace_end(4, "ninth");
    if (ends_with("twelve")) return replace_end(6, "twelfth");
    if (ends_with("y")) return replace_end(1, "ieth");
    return base + "th";
}

// Misaki suffix voicing rules for -s / -ed / -ing.
bool ends_sibilant(std::string_view p) {
    for (std::string_view s : {"s", "z", "ʃ", "ʒ", "ʧ", "ʤ"}) {
        if (p.size() >= s.size() && p.compare(p.size() - s.size(), s.size(), s) == 0) return true;
    }
    return false;
}

bool ends_voiceless(std::string_view p) {
    for (std::string_view s : {"p", "t", "k", "f", "θ"}) {
        if (p.size() >= s.size() && p.compare(p.size() - s.size(), s.size(), s) == 0) return true;
    }
    return false;
}

bool ends_alveolar_stop(std::string_view p) {
    for (std::string_view s : {"t", "d", "ɾ", "T"}) {
        if (p.size() >= s.size() && p.compare(p.size() - s.size(), s.size(), s) == 0) return true;
    }
    return false;
}

std::string add_s_suffix(const std::string& stem, bool british) {
    if (ends_sibilant(stem)) return stem + (british ? "ɪz" : "ᵻz");
    if (ends_voiceless(stem)) return stem + "s";
    return stem + "z";
}

std::string add_ed_suffix(const std::string& stem, bool british) {
    if (ends_alveolar_stop(stem)) return stem + (british ? "ɪd" : "ᵻd");
    if (ends_voiceless(stem) || ends_sibilant(stem)) return stem + "t";
    return stem + "d";
}

bool lookup_raw(const Lexicon& lex, const std::string& word, std::string& out) {
    if (const auto it = lex.exact.find(word); it != lex.exact.end()) {
        out = it->second;
        return true;
    }
    const std::string low = to_lower(word);
    if (const auto it = lex.lower.find(low); it != lex.lower.end()) {
        out = it->second;
        return true;
    }
    return false;
}

// Deterministic English letter-to-sound fallback for OOV words (proper nouns, technical identifiers).
std::string fallback_lts(const std::string& word, bool british) {
    // All-caps short acronym (2..5 letters, e.g. GPU, CPU, API, SYCL -> spell out if no vowels or <=3 letters)
    bool all_upper = word.size() >= 2 && word.size() <= 4;
    bool has_vowel = false;
    for (char c : word) {
        if (!std::isupper(static_cast<unsigned char>(c))) all_upper = false;
        char lc = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (lc == 'a' || lc == 'e' || lc == 'i' || lc == 'o' || lc == 'u' || lc == 'y') has_vowel = true;
    }
    if (all_upper && (!has_vowel || word.size() <= 3)) {
        static const std::unordered_map<char, const char*> kLetters = {
            {'a', "ˈA"},   {'b', "bˈi"}, {'c', "sˈi"},  {'d', "dˈi"},   {'e', "ˈi"},    {'f', "ˈɛf"},
            {'g', "ʤˈi"},  {'h', "ˈAʧ"}, {'i', "ˈI"},   {'j', "ʤˈA"},   {'k', "kˈA"},   {'l', "ˈɛl"},
            {'m', "ˈɛm"},  {'n', "ˈɛn"}, {'o', "ˈO"},   {'p', "pˈi"},   {'q', "kjˈu"},  {'r', "ˈɑɹ"},
            {'s', "ˈɛs"},  {'t', "tˈi"}, {'u', "jˈu"},  {'v', "vˈi"},   {'w', "dˈʌbəlju"}, {'x', "ˈɛks"},
            {'y', "wˈI"},  {'z', "zˈi"},
        };
        std::string out;
        for (char c : word) {
            char lc = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (auto it = kLetters.find(lc); it != kLetters.end()) out += it->second;
        }
        return out;
    }

    const std::string w = to_lower(word);
    std::string out;
    const size_t n = w.size();
    for (size_t i = 0; i < n;) {
        auto match = [&](std::string_view p) {
            return i + p.size() <= n && w.compare(i, p.size(), p) == 0;
        };
        if (match("tion")) { out += "ʃən"; i += 4; continue; }
        if (match("sion")) { out += "ʒən"; i += 4; continue; }
        if (match("igh"))  { out += "I";   i += 3; continue; }
        if (match("tch"))  { out += "ʧ";   i += 3; continue; }
        if (match("ch"))   { out += "ʧ";   i += 2; continue; }
        if (match("sh"))   { out += "ʃ";   i += 2; continue; }
        if (match("th"))   { out += "θ";   i += 2; continue; }
        if (match("ph"))   { out += "f";   i += 2; continue; }
        if (match("wh"))   { out += "w";   i += 2; continue; }
        if (match("ck"))   { out += "k";   i += 2; continue; }
        if (match("ng"))   { out += "ŋ";   i += 2; continue; }
        if (match("qu"))   { out += "kw";  i += 2; continue; }
        if (match("ee") || match("ea")) { out += "i"; i += 2; continue; }
        if (match("oo"))   { out += "u";   i += 2; continue; }
        if (match("ou") || match("ow")) { out += "W"; i += 2; continue; }
        if (match("ai") || match("ay")) { out += "A"; i += 2; continue; }
        if (match("oi") || match("oy")) { out += "Y"; i += 2; continue; }
        if (match("er") || match("ir") || match("ur")) { out += british ? "ɜː" : "ɜɹ"; i += 2; continue; }
        if (match("ar"))   { out += british ? "ɑː" : "ɑɹ"; i += 2; continue; }
        if (match("or"))   { out += british ? "ɔː" : "ɔɹ"; i += 2; continue; }
        const char c = w[i++];
        if (i < n && w[i] == c && std::isalpha(static_cast<unsigned char>(c)) && c != 'e' && c != 'o') ++i;
        switch (c) {
            case 'a': out += "æ"; break;
            case 'b': out += "b"; break;
            case 'c': out += (i < n && (w[i] == 'e' || w[i] == 'i' || w[i] == 'y')) ? "s" : "k"; break;
            case 'd': out += "d"; break;
            case 'e': if (i < n || out.empty()) out += "ɛ"; break;  // drop silent trailing e
            case 'f': out += "f"; break;
            case 'g': out += (i < n && (w[i] == 'e' || w[i] == 'i' || w[i] == 'y')) ? "ʤ" : "ɡ"; break;
            case 'h': out += "h"; break;
            case 'i': out += "ɪ"; break;
            case 'j': out += "ʤ"; break;
            case 'k': out += "k"; break;
            case 'l': out += "l"; break;
            case 'm': out += "m"; break;
            case 'n': out += "n"; break;
            case 'o': out += "ɑ"; break;
            case 'p': out += "p"; break;
            case 'q': out += "k"; break;
            case 'r': out += "ɹ"; break;
            case 's': out += "s"; break;
            case 't': out += "t"; break;
            case 'u': out += "ʌ"; break;
            case 'v': out += "v"; break;
            case 'w': out += "w"; break;
            case 'x': out += "ks"; break;
            case 'y': out += (i == 1) ? "j" : "i"; break;
            case 'z': out += "z"; break;
            default: break;
        }
    }
    return out;
}

std::string lookup_word(const Lexicon& lex, const std::string& word, bool british) {
    std::string out;
    if (lookup_raw(lex, word, out)) return out;
    const std::string low = to_lower(word);

    // Common possessives / contractions: word's
    if (low.size() > 2 && low.ends_with("'s")) {
        const std::string stem = word.substr(0, word.size() - 2);
        return add_s_suffix(lookup_word(lex, stem, british), british);
    }
    // Morphological stems (-s, -es, -ies, -ed, -ied, -ing, -ly)
    if (low.size() > 4 && low.ends_with("ies") && lookup_raw(lex, low.substr(0, low.size() - 3) + "y", out)) {
        return add_s_suffix(out, british);
    }
    if (low.size() > 3 && low.ends_with("es") && lookup_raw(lex, low.substr(0, low.size() - 2), out)) {
        return add_s_suffix(out, british);
    }
    if (low.size() > 2 && low.ends_with("s") && !low.ends_with("ss") &&
        lookup_raw(lex, low.substr(0, low.size() - 1), out)) {
        return add_s_suffix(out, british);
    }
    if (low.size() > 4 && low.ends_with("ied") && lookup_raw(lex, low.substr(0, low.size() - 3) + "y", out)) {
        return add_ed_suffix(out, british);
    }
    if (low.size() > 3 && low.ends_with("ed")) {
        if (lookup_raw(lex, low.substr(0, low.size() - 2), out)) return add_ed_suffix(out, british);
        if (lookup_raw(lex, low.substr(0, low.size() - 1), out)) return add_ed_suffix(out, british);
        if (low.size() > 4 && low[low.size() - 3] == low[low.size() - 4] &&
            lookup_raw(lex, low.substr(0, low.size() - 3), out)) {
            return add_ed_suffix(out, british);
        }
    }
    if (low.size() > 4 && low.ends_with("ing")) {
        const std::string ing = "ɪŋ";
        if (lookup_raw(lex, low.substr(0, low.size() - 3), out)) return out + ing;
        if (lookup_raw(lex, low.substr(0, low.size() - 3) + "e", out)) return out + ing;
        if (low.size() > 5 && low[low.size() - 4] == low[low.size() - 5] &&
            lookup_raw(lex, low.substr(0, low.size() - 4), out)) {
            return out + ing;
        }
    }
    if (low.size() > 4 && low.ends_with("ly") && lookup_raw(lex, low.substr(0, low.size() - 2), out)) {
        return out + "li";
    }
    return fallback_lts(word, british);
}

// Normalize numbers, decimals, currency, ordinals, and common punctuation before word-level G2P.
std::string normalize_text(std::string_view input) {
    std::string s;
    s.reserve(input.size() + 32);
    // Normalize smart quotes / dashes
    for (size_t i = 0; i < input.size();) {
        if (i + 3 <= input.size()) {
            const std::string_view tri = input.substr(i, 3);
            if (tri == "\xE2\x80\x99" || tri == "\xE2\x80\x98") { s += '\''; i += 3; continue; }
            if (tri == "\xE2\x80\x94" || tri == "\xE2\x80\x93") { s += " — "; i += 3; continue; }
            if (tri == "\xE2\x80\xA6") { s += "…"; i += 3; continue; }
        }
        s += input[i++];
    }

    // Expand numbers, decimals, ordinals, currency, percentages
    std::string out;
    out.reserve(s.size() * 2);
    const size_t n = s.size();
    for (size_t i = 0; i < n;) {
        // Preserve direct [word](/phonemes/) or /phonemes/ markup untouched
        if (s[i] == '[' && i + 4 < n) {
            const size_t close = s.find("](/", i + 1);
            if (close != std::string::npos) {
                const size_t end = s.find("/)", close + 3);
                if (end != std::string::npos) {
                    out.append(s, i, end + 2 - i);
                    i = end + 2;
                    continue;
                }
            }
        }
        // Currency: $12.50
        if (s[i] == '$' && i + 1 < n && std::isdigit(static_cast<unsigned char>(s[i + 1]))) {
            ++i;
            std::string whole, frac;
            while (i < n && (std::isdigit(static_cast<unsigned char>(s[i])) || s[i] == ',')) {
                if (s[i] != ',') whole += s[i];
                ++i;
            }
            if (i + 1 < n && s[i] == '.' && std::isdigit(static_cast<unsigned char>(s[i + 1]))) {
                ++i;
                while (i < n && std::isdigit(static_cast<unsigned char>(s[i]))) frac += s[i++];
            }
            const int64_t d = whole.empty() ? 0 : std::stoll(whole);
            out += number_to_words(d) + (d == 1 ? " dollar" : " dollars");
            if (!frac.empty()) {
                const int64_t c = std::stoll(frac);
                if (c > 0) out += " and " + number_to_words(c) + (c == 1 ? " cent" : " cents");
            }
            continue;
        }
        // Numbers: 123, 3.14, 1st, 2026, 50%
        if (std::isdigit(static_cast<unsigned char>(s[i]))) {
            const bool prev_alpha = !out.empty() && std::isalpha(static_cast<unsigned char>(out.back()));
            if (prev_alpha) out += ' ';
            std::string num;
            while (i < n && (std::isdigit(static_cast<unsigned char>(s[i])) ||
                             (s[i] == ',' && i + 1 < n && std::isdigit(static_cast<unsigned char>(s[i + 1]))))) {
                if (s[i] != ',') num += s[i];
                ++i;
            }
            if (i + 1 < n && s[i] == '.' && std::isdigit(static_cast<unsigned char>(s[i + 1]))) {
                ++i;
                std::string frac;
                while (i < n && std::isdigit(static_cast<unsigned char>(s[i]))) frac += s[i++];
                const int64_t wv = num.size() <= 12 ? std::stoll(num) : 0;
                out += (num.size() <= 12 ? number_to_words(wv) : digits_to_words(num)) + " point " +
                       digits_to_words(frac);
            } else if (i + 2 <= n &&
                       ((s[i] == 's' && s[i + 1] == 't') || (s[i] == 'n' && s[i + 1] == 'd') ||
                        (s[i] == 'r' && s[i + 1] == 'd') || (s[i] == 't' && s[i + 1] == 'h')) &&
                       (i + 2 == n || !std::isalpha(static_cast<unsigned char>(s[i + 2])))) {
                i += 2;
                const int64_t wv = num.size() <= 12 ? std::stoll(num) : 0;
                out += ordinal_to_words(wv);
            } else {
                const int64_t wv = num.size() <= 12 ? std::stoll(num) : 0;
                if (num.size() == 4 && wv >= 1900 && wv <= 2099 && (wv % 100) >= 10) {
                    out += number_to_words(wv / 100) + " " + number_to_words(wv % 100);
                } else {
                    out += num.size() <= 12 ? number_to_words(wv) : digits_to_words(num);
                }
            }
            if (i < n && s[i] == '%') {
                out += " percent";
                ++i;
            }
            if (i < n && std::isalpha(static_cast<unsigned char>(s[i]))) out += ' ';
            continue;
        }
        if (s[i] == '&') { out += " and "; ++i; continue; }
        if (s[i] == '%') { out += " percent "; ++i; continue; }
        out += s[i++];
    }
    return out;
}

size_t count_vocab_symbols(std::string_view ph, const std::map<std::string, int32_t>& vocab) {
    size_t count = 0;
    for (size_t i = 0; i < ph.size();) {
        unsigned char c = static_cast<unsigned char>(ph[i]);
        size_t len = (c < 0x80) ? 1 : (c < 0xE0) ? 2 : (c < 0xF0) ? 3 : 4;
        if (i + len > ph.size()) len = ph.size() - i;
        if (vocab.contains(std::string(ph.substr(i, len)))) ++count;
        i += len;
    }
    return count;
}

}  // namespace

std::vector<int32_t> phonemes_to_ids(std::string_view phonemes, const std::map<std::string, int32_t>& vocab) {
    std::vector<int32_t> ids;
    ids.reserve(phonemes.size() + 2);
    ids.push_back(0);
    for (size_t i = 0; i < phonemes.size();) {
        unsigned char c = static_cast<unsigned char>(phonemes[i]);
        size_t len = (c < 0x80) ? 1 : (c < 0xE0) ? 2 : (c < 0xF0) ? 3 : 4;
        if (i + len > phonemes.size()) len = phonemes.size() - i;
        if (const auto it = vocab.find(std::string(phonemes.substr(i, len))); it != vocab.end()) {
            ids.push_back(it->second);
        }
        i += len;
    }
    ids.push_back(0);
    return ids;
}

std::vector<std::string> text_to_phoneme_chunks(std::string_view text, bool british,
                                                const std::map<std::string, int32_t>& vocab, size_t max_phonemes) {
    // Direct raw IPA passthrough: "/həˈloʊ wˈɜɹld/"
    if (text.size() >= 2 && text.front() == '/' && text.back() == '/') {
        std::string raw(text.substr(1, text.size() - 2));
        if (!raw.empty()) return {std::move(raw)};
    }

    const Lexicon& lex = get_lexicon(british);
    const std::string norm = normalize_text(text);

    struct Piece {
        std::string ph;
        bool space_after = false;
        bool is_punct = false;
    };
    std::vector<Piece> pieces;

    const size_t n = norm.size();
    for (size_t i = 0; i < n;) {
        if (std::isspace(static_cast<unsigned char>(norm[i]))) {
            if (!pieces.empty()) pieces.back().space_after = true;
            while (i < n && std::isspace(static_cast<unsigned char>(norm[i]))) ++i;
            continue;
        }
        // Misaki inline override: [word](/phonemes/)
        if (norm[i] == '[') {
            const size_t close = norm.find("](/", i + 1);
            if (close != std::string::npos) {
                const size_t end = norm.find("/)", close + 3);
                if (end != std::string::npos) {
                    pieces.push_back({norm.substr(close + 3, end - (close + 3)), false, false});
                    i = end + 2;
                    continue;
                }
            }
        }
        // Word token (ASCII letters + internal apostrophe)
        if (std::isalpha(static_cast<unsigned char>(norm[i]))) {
            const size_t start = i;
            while (i < n && (std::isalpha(static_cast<unsigned char>(norm[i])) ||
                             (norm[i] == '\'' && i + 1 < n && std::isalpha(static_cast<unsigned char>(norm[i + 1]))))) {
                ++i;
            }
            const std::string word = norm.substr(start, i - start);
            const std::string ph = lookup_word(lex, word, british);
            if (!ph.empty()) pieces.push_back({ph, false, false});
            continue;
        }
        // Hyphen between words acts as a space
        if (norm[i] == '-') {
            if (!pieces.empty()) pieces.back().space_after = true;
            ++i;
            continue;
        }
        // Punctuation kept if in Kokoro's vocab (; : , . ! ? — … " ( ) “ ”)
        unsigned char c = static_cast<unsigned char>(norm[i]);
        size_t len = (c < 0x80) ? 1 : (c < 0xE0) ? 2 : (c < 0xF0) ? 3 : 4;
        if (i + len > n) len = n - i;
        std::string sym = norm.substr(i, len);
        if (vocab.contains(sym) && sym != " ") {
            pieces.push_back({std::move(sym), false, true});
        }
        i += len;
    }

    // Assemble chunks of <= max_phonemes symbols, splitting cleanly at sentence / clause boundaries.
    std::vector<std::string> chunks;
    std::string cur;
    size_t cur_syms = 0;
    size_t last_sent_pos = 0, last_clause_pos = 0;

    auto flush = [&](size_t split_at) {
        std::string part = cur.substr(0, split_at);
        while (!part.empty() && part.back() == ' ') part.pop_back();
        while (!part.empty() && part.front() == ' ') part.erase(0, 1);
        if (!part.empty()) chunks.push_back(std::move(part));
        cur = cur.substr(split_at);
        while (!cur.empty() && cur.front() == ' ') cur.erase(0, 1);
        cur_syms = count_vocab_symbols(cur, vocab);
        last_sent_pos = 0;
        last_clause_pos = 0;
    };

    for (size_t idx = 0; idx < pieces.size(); ++idx) {
        const Piece& p = pieces[idx];
        std::string add = p.ph;
        const bool need_space = p.space_after && idx + 1 < pieces.size() && !pieces[idx + 1].is_punct;
        if (need_space) add += ' ';
        const size_t add_syms = count_vocab_symbols(add, vocab);
        if (cur_syms > 0 && cur_syms + add_syms > max_phonemes) {
            if (last_sent_pos > 0) {
                flush(last_sent_pos);
            } else if (last_clause_pos > 0) {
                flush(last_clause_pos);
            } else {
                flush(cur.size());
            }
        }
        cur += add;
        cur_syms += add_syms;
        if (p.is_punct) {
            if (p.ph == "." || p.ph == "!" || p.ph == "?" || p.ph == "…") {
                last_sent_pos = cur.size();
            } else if (p.ph == "," || p.ph == ";" || p.ph == ":" || p.ph == "—") {
                last_clause_pos = cur.size();
            }
        }
    }
    if (!cur.empty()) flush(cur.size());
    return chunks;
}

}  // namespace xs::kokoro
