#pragma once

// Native Misaki-compatible English G2P for Kokoro-82M:
//   - Embedded Apache-2.0 US/GB gold lexicons (~90k US words + GB overrides, zlib-compressed via stb_image)
//   - Text normalization (numbers, decimals, currency, ordinals, years, contractions, abbreviations)
//   - Morphological inflection rules (-s, -es, -ed, -ing, -'s, -ly) and English letter-to-sound OOV fallback
//   - Direct IPA passthrough (/phonemes/ or [word](/phonemes/)) and <=510-phoneme waterfall chunking.

#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xs::kokoro {

std::span<const uint8_t> us_lexicon_zlib();
std::span<const uint8_t> gb_lexicon_diff_zlib();

// Converts input text (or direct /phoneme/ markup) to Kokoro IPA phoneme chunks, each <= max_phonemes symbols long
// (Kokoro's PL-BERT limit is 510 phonemes + 2 boundary zeros = 512 tokens).
// `british`: true for British English voices (bf_*, bm_*), false for American English (af_*, am_*).
std::vector<std::string> text_to_phoneme_chunks(std::string_view text, bool british,
                                                const std::map<std::string, int32_t>& vocab,
                                                size_t max_phonemes = 510);

// Maps a Kokoro IPA phoneme string to token IDs [0, *ids, 0], skipping characters not in vocab.
std::vector<int32_t> phonemes_to_ids(std::string_view phonemes, const std::map<std::string, int32_t>& vocab);

}  // namespace xs::kokoro
