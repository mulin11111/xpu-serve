#pragma once

// POST /v1/audio/transcriptions for a speech recognition model: OpenAI's transcription API.
//   multipart/form-data: file (WAV, MP3, FLAC), model?, language? (ISO 639-1 or a name), prompt?,
//   transcript_mode? ("verbatim" | "clean"), temperature? (0 to 1),
//   response_format? ("json" | "text" | "verbose_json" | "srt" | "vtt"),
//   timestamp_granularities[]? ("word" | "segment"), stream? ("true" | "false")
//   -> json: {"text", "usage": {"type": "tokens", "input_tokens", "output_tokens", "total_tokens"}};
//      verbose_json: {"task", "language", "duration", "text", "words"?, "segments"?, "usage"};
//      text: transcript as text/plain; srt: SubRip subtitles; vtt: WebVTT subtitles;
//      stream: server-sent events {"type": "transcript.text.delta", "delta"} ..., then {"type":
//      "transcript.text.done", "text", "usage"}.
// Models without a forced aligner (supports_timestamps() == false) refuse verbose_json, srt, vtt and
// timestamp_granularities[] by name. POST /v1/audio/translations is refused: the model transcribes only.

#include <httplib/httplib.h>
#include <nlohmann/json.hpp>

#include "engine/service.h"

namespace xs::server {

enum class TranscriptionFormat : uint8_t { Json, Text, VerboseJson, Srt, Vtt };

struct TranscriptionForm {
    TranscriptionRequest request;
    TranscriptionFormat format = TranscriptionFormat::Json;
    bool text = false;  // kept for callers/tests checking response_format == "text"
    bool stream = false;
};

// Throws InvalidRequest naming the field.
TranscriptionForm parse_transcription_form(const httplib::MultipartFormData& form, const SamplingParams& defaults,
                                           bool supports_timestamps = false);
// The "json" body; the done event carries the same fields.
nlohmann::ordered_json transcription_response(const TranscriptionResult& result);
// The "verbose_json" body (OpenAI / vLLM schema with word and/or segment timestamps).
nlohmann::ordered_json transcription_verbose_response(const TranscriptionResult& result, bool include_words,
                                                      bool include_segments);

class TranscriptionHandlers {
public:
    explicit TranscriptionHandlers(InferenceService& service) : service_(service) {}
    void transcribe(const httplib::Request& req, httplib::Response& res) const;
    void translate(const httplib::Request& req, httplib::Response& res) const;

private:
    InferenceService& service_;
};

}  // namespace xs::server
