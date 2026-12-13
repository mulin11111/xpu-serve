#include "server/speech_handlers.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <set>
#include <thread>

#include "audio/audio.h"
#include "audio/resample.h"
#include "audio/sndfile_encode.h"
#include "audio/speed.h"
#include "server/channel.h"
#include "server/openai_format.h"
#include "util/base64.h"
#include "util/log.h"

namespace xs::server {
namespace {

using Json = RequestJson;
using ordered_json = nlohmann::ordered_json;

constexpr int64_t kInt64Max = std::numeric_limits<int64_t>::max();
constexpr size_t kMaxVoiceBytes = 10 * 1024 * 1024;  // an uploaded voice's file (vLLM-Omni's limit)
constexpr std::chrono::milliseconds kAlivePollInterval{200};

[[noreturn]] void reject(const std::string& param, const std::string& message) {
    throw InvalidRequest(message, param);
}

const Json* find_field(const Json& object, const char* name) {
    const auto it = object.find(name);
    return it == object.end() || it->is_null() ? nullptr : &*it;
}

std::string string_field(const Json& body, const char* name) {
    const Json* v = find_field(body, name);
    if (v == nullptr) return {};
    if (!v->is_string()) reject(name, str_cat("'", name, "' must be a string"));
    return v->get<std::string>();
}

double number_field(const Json& body, const char* name, double lo, double hi, bool lo_open,
                    const char* where = nullptr) {
    const Json* v = find_field(body, name);
    const std::string param = where != nullptr ? str_cat(where, ".", name) : name;
    if (!v->is_number() || v->is_boolean()) reject(param, str_cat("'", param, "' must be a number"));
    const double x = v->get<double>();
    if (!std::isfinite(x) || x > hi || x < lo || (lo_open && x == lo)) {
        reject(param, str_cat("'", param, "' must be a finite number ", lo_open ? "> " : ">= ", lo,
                              hi < 1e300 ? str_cat(" and <= ", hi) : std::string(), ", got ", v->dump()));
    }
    return x;
}

int64_t int_field(const Json& v, const std::string& param, int64_t lo, int64_t hi) {
    if (!v.is_number_integer()) reject(param, str_cat("'", param, "' must be an integer"));
    if (v.is_number_unsigned() && v.get<uint64_t>() > static_cast<uint64_t>(kInt64Max)) {
        reject(param, str_cat("'", param, "' is out of range"));
    }
    const int64_t x = v.get<int64_t>();
    if (x < lo || x > hi) reject(param, str_cat("'", param, "' must be ", lo, " to ", hi, ", got ", x));
    return x;
}

const std::set<std::string>& known_fields() {
    static const std::set<std::string> fields{"input",
                                              "model",
                                              "voice",
                                              "speaker",
                                              "instructions",
                                              "response_format",
                                              "sample_rate",
                                              "speed",
                                              "stream_format",
                                              "stream",
                                              "task_type",
                                              "language",
                                              "ref_audio",
                                              "ref_text",
                                              "ref_audio_2",
                                              "ambient_sound",
                                              "duration_seconds",
                                              "token_count",
                                              "x_vector_only_mode",
                                              "cache_salt",
                                              "speaker_embedding",
                                              "ref_audio_codes",
                                              "max_new_tokens",
                                              "seed",
                                              "initial_codec_chunk_frames",
                                              "non_streaming_mode",
                                              "extra_params",
                                              "temperature",
                                              "repetition_penalty",
                                              "word_timestamps",
                                              "watermarking"};
    return fields;
}

// vLLM's temperature: finite in [0, 2], small positive values raised to 0.01; 0 picks the largest logit.
float temperature_of(double t) {
    return t > 0 && t < 0.01 ? 0.01f : static_cast<float>(t);
}

// A reference clip from ref_audio (or its entry `param`): a data: URL of a WAV, MP3 or FLAC file.
audio::Audio reference_clip(const std::string& text, const std::string& param) {
    if (text.rfind("http://", 0) == 0 || text.rfind("https://", 0) == 0) {
        reject(param,
               "'ref_audio' is a remote URL: this server does not fetch remote audio; send the clip as a "
               "data: URL (data:audio/wav;base64,...)");
    }
    if (text.rfind("file:", 0) == 0) {
        reject(param,
               "'ref_audio' is a file URI: this server reads no local files; send the clip as a data: "
               "URL (data:audio/wav;base64,...)");
    }
    const size_t comma = text.find(',');
    if (text.rfind("data:", 0) != 0 || comma == std::string::npos ||
        text.substr(0, comma).find(";base64") == std::string::npos) {
        reject(param,
               "'ref_audio' must be a base64 data: URL of a WAV, MP3 or FLAC clip "
               "(data:audio/wav;base64,...)");
    }
    const std::optional<std::vector<uint8_t>> bytes = base64_decode(std::string_view(text).substr(comma + 1));
    if (!bytes || bytes->empty()) reject(param, "'ref_audio' holds no valid base64 payload");
    try {
        return audio::decode(*bytes);
    } catch (const Error& e) {
        reject(param, str_cat("'ref_audio' cannot be read: ", e.what()));
    }
}

const char* content_type(const std::string& format) {
    if (format == "wav") return "audio/wav";
    if (format == "pcm") return "audio/pcm";
    if (format == "flac") return "audio/flac";
    if (format == "mp3") return "audio/mpeg";
    return "audio/ogg";
}

// vLLM-Omni's usage of a request: the text's tokens plus the reference's frames in, the frames made out.
ordered_json usage_json(const SpeechResult& r) {
    return {{"input_tokens", r.text_tokens + r.reference_frames},
            {"output_tokens", r.frames},
            {"total_tokens", r.text_tokens + r.reference_frames + r.frames},
            {"input_token_details", {{"text_tokens", r.text_tokens}, {"audio_tokens", r.reference_frames}}}};
}

std::string server_timing(const SpeechCall& call, double total_ms) {
    const SpeechTiming& t = call.result.timing;
    char text[256];
    std::snprintf(text, sizeof text,
                  "queue;dur=%.2f, reference;dur=%.2f, prefill;dur=%.2f, generate;dur=%.2f, codec;dur=%.2f, "
                  "first_audio;dur=%.2f, total;dur=%.2f",
                  call.queue_ms, t.reference_ms, t.prefill_ms, t.generate_ms, t.codec_ms, t.first_audio_ms, total_ms);
    return text;
}

// A call's request with its reference in place.
SpeechCall run(SpeechService& service, const SpeechApiRequest& r, const AudioSink& sink) {
    SpeechRequest q = r.speech;
    q.references = r.references;
    try {
        return service.generate(q, sink);
    } catch (const SpeechRefused& e) {
        throw InvalidRequest(e.what(), "input");
    }
}

// A per-speaker field: a string (speaker 0's), or an array of speaker i's entries at i (null or "" for none).
struct SpeakerField {
    std::string name;
    bool given = false;
    bool list = false;
    std::vector<std::string> entries;
    std::string at(size_t i) const { return i < entries.size() ? entries[i] : std::string(); }
    // What an error about speaker i's entry names: the field, or its entry ("voice[1]").
    std::string param(size_t i) const { return list ? str_cat(name, "[", i, "]") : name; }
};

SpeakerField speaker_field(const RequestJson& body, const char* name, bool voice) {
    SpeakerField f;
    f.name = name;
    const Json* v = find_field(body, name);
    if (v == nullptr || v->is_null()) return f;
    f.given = true;
    f.list = v->is_array();
    const auto entry = [&](const Json& e, size_t i) -> std::string {
        if (e.is_string()) return e.get<std::string>();
        if (voice && e.is_object() && e.contains("id") && e.at("id").is_string()) return e.at("id").get<std::string>();
        if (e.is_null() && f.list) return {};
        reject(f.param(i), voice ? str_cat("'", name, "' must be a voice's name or {\"id\": name}, or an array of ",
                                           "them (null for the model's own), one a speaker")
                                 : str_cat("'", name, "' must be a string, or an array of them (null for none), one ",
                                           "a speaker"));
    };
    if (f.list) {
        for (const Json& e : *v)
            f.entries.push_back(entry(e, f.entries.size()));
    } else {
        f.entries.push_back(entry(*v, 0));
    }
    return f;
}

bool blank(const std::string& s) {
    return s.find_first_not_of(" \t\r\n") == std::string::npos;
}

// The voice references of a request: speaker i's from voice[i] ("default", the model's own, an uploaded voice, or
// null or "" for the model's own), ref_audio[i] (a clip) and ref_text[i] (its transcript). Plain strings are speaker
// 0's, with vLLM-Omni's rule that ref_audio wins over voice; with an array a speaker taking both is refused. Entries
// that name nothing may run past the model's speakers (a client sends arrays up to the largest tag in its text).
std::vector<SpeechReference> speaker_references(const RequestJson& body, const SpeechModelSpec& spec,
                                                const VoiceStore& voices) {
    const size_t most = static_cast<size_t>(std::max(1, spec.max_speakers));
    SpeakerField voice = speaker_field(body, "voice", true);
    if (!voice.given) voice = speaker_field(body, "speaker", true);
    SpeakerField audio = speaker_field(body, "ref_audio", false);
    SpeakerField text = speaker_field(body, "ref_text", false);
    const bool lists = voice.list || audio.list || text.list;
    voice.list = audio.list = text.list = lists;  // errors then name an entry of each, given or not
    const size_t speakers = std::max({voice.entries.size(), audio.entries.size(), text.entries.size()});
    const auto who = [&](size_t i) { return lists ? str_cat(" (speaker ", i, ")") : std::string(); };

    std::vector<SpeechReference> refs;
    for (size_t i = 0; i < speakers; ++i) {
        const std::string name = voice.at(i);
        std::string lowered = name;
        std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        const bool own =
            name.empty() || std::find(spec.voices.begin(), spec.voices.end(), lowered) != spec.voices.end() ||
            (spec.non_autoregressive && lowered.find(',') != std::string::npos);
        const std::string clip = audio.at(i);
        const std::string transcript = text.at(i);
        if (clip.empty() && own) {
            if (!lists && text.given) {
                reject("ref_text",
                       "'ref_text' is the transcript of 'ref_audio' or of an uploaded voice; neither is "
                       "given");
            }
            if (!transcript.empty()) {
                reject(text.param(i), str_cat("'ref_text' entry ", i, " is the transcript of speaker ", i,
                                              "'s clip or uploaded voice; that speaker has neither"));
            }
            continue;
        }
        const SpeakerField& by = !clip.empty() ? audio : voice;
        if (i >= most) {
            reject(by.param(i), str_cat(spec.id, " takes a voice for ",
                                        most == 1 ? std::string("speaker 0 only") : str_cat("speakers 0 to ", most - 1),
                                        "; speaker ", i, " has one"));
        }
        if (spec.max_reference_seconds <= 0) reject(by.param(i), str_cat(spec.id, " has no voice cloning"));
        if (lists && !clip.empty() && !own) {
            reject(audio.param(i), str_cat("speaker ", i, " has both an uploaded voice ('", name, "') and a clip in ",
                                           "'ref_audio'; give one"));
        }
        SpeechReference& ref = refs.emplace_back();
        ref.speaker = static_cast<int>(i);
        if (!clip.empty()) {
            if (blank(transcript)) {
                reject(text.param(i),
                       str_cat("Voice cloning requires 'ref_text' (transcript of the reference audio)", who(i)));
            }
            audio::Audio a = reference_clip(clip, audio.param(i));
            const double seconds = static_cast<double>(a.samples.size()) / a.sample_rate;
            if (seconds > spec.max_reference_seconds) {
                reject(audio.param(i), str_cat("'ref_audio'", lists ? str_cat(" entry ", i) : std::string(), " is ",
                                               seconds, " s long; at most ", spec.max_reference_seconds, " s is read"));
            }
            ref.text = transcript;
            ref.samples = std::move(a.samples);
            ref.sample_rate = a.sample_rate;
            continue;
        }
        std::optional<Voice> v = voices.get(name);
        if (!v) {
            reject(voice.param(i), str_cat("Unknown voice '", name, "'", who(i), ". ", spec.id, " has no built-in ",
                                           "speakers but '", spec.voices.front(), "'. Upload a voice first via POST ",
                                           "/v1/audio/voices, or use ref_audio + ref_text."));
        }
        ref.text = !transcript.empty() ? transcript : v->ref_text;
        if (ref.text.empty()) {
            reject(text.param(i), str_cat("Voice cloning requires 'ref_text' (transcript of the reference audio): ",
                                          "the voice '", name, "' was uploaded without one", who(i)));
        }
        ref.samples = std::move(v->clip.samples);
        ref.sample_rate = v->clip.sample_rate;
        ref.cache_key = str_cat("voice:", v->name, "@", v->created_at);
    }
    return refs;
}

}  // namespace

SpeechApiRequest parse_speech_request(const RequestJson& body, const SpeechModelSpec& spec, const VoiceStore& voices) {
    if (!body.is_object()) reject("", "the body must be a JSON object");
    for (const auto& [key, value] : body.items()) {
        if (known_fields().count(key) == 0) reject(key, str_cat("'", key, "' is not a field of the speech API"));
    }
    SpeechApiRequest r;
    SpeechRequest& s = r.speech;
    const Json* input = find_field(body, "input");
    if (input == nullptr) reject("input", "'input' is required");
    if (!input->is_string()) reject("input", "'input' must be a string");
    s.text = input->get<std::string>();
    if (s.text.find_first_not_of(" \t\r\n") == std::string::npos) reject("input", "Input text cannot be empty");
    string_field(body, "model");

    r.references = speaker_references(body, spec, voices);
    {
        SpeakerField vf = speaker_field(body, "voice", true);
        if (!vf.given) vf = speaker_field(body, "speaker", true);
        if (!vf.entries.empty()) s.voice = vf.at(0);
    }

    // What the model does not read.
    if (!string_field(body, "instructions").empty()) {
        reject("instructions",
               "'instructions' is not supported by this model: put delivery instructions in the text "
               "itself, e.g. \"[whisper] ...\" or \"[laughing]\"");
    }
    if (const Json* v = find_field(body, "task_type"))
        reject("task_type", str_cat("'task_type' ", v->dump(), " is Qwen3-TTS's; this model has none"));
    const std::string language = string_field(body, "language");
    if (!language.empty() && language != "Auto" && language != "auto") {
        reject("language", "'language' is Qwen3-TTS's: this model speaks the language of the text");
    }
    for (const char* name :
         {"ref_audio_2", "ambient_sound", "duration_seconds", "token_count", "x_vector_only_mode", "speaker_embedding",
          "ref_audio_codes", "initial_codec_chunk_frames", "non_streaming_mode"}) {
        if (find_field(body, name) != nullptr) reject(name, str_cat("'", name, "' is not supported by this model"));
    }
    if (const Json* v = find_field(body, "word_timestamps")) {
        if (!v->is_boolean()) reject("word_timestamps", "'word_timestamps' must be a boolean");
        if (v->get<bool>()) {
            reject("word_timestamps", "'word_timestamps' needs a forced aligner, which this server does not have");
        }
    }
    if (const Json* v = find_field(body, "watermarking"); v != nullptr && !v->is_boolean()) {
        reject("watermarking", "'watermarking' must be a boolean");
    }
    string_field(body, "cache_salt");

    // Format, speed, rate and streaming.
    if (const Json* f = find_field(body, "response_format")) {
        if (!f->is_string()) reject("response_format", "'response_format' must be a string");
        r.format = f->get<std::string>();
        if (r.format != "wav" && r.format != "pcm" && r.format != "flac" && r.format != "mp3" && r.format != "opus") {
            reject("response_format",
                   str_cat("'response_format' '", r.format, "' is not supported (wav, pcm, flac, mp3 and opus are)"));
        }
    }
    if (find_field(body, "speed") != nullptr) {
        r.speed = number_field(body, "speed", 0.25, 4.0, false);
        s.speed = r.speed;
    }
    if (const Json* v = find_field(body, "sample_rate")) {
        r.sample_rate = static_cast<int>(int_field(*v, "sample_rate", 1, audio::kMaxSampleRate));
    }
    bool stream = false;
    if (const Json* v = find_field(body, "stream")) {
        if (!v->is_boolean()) reject("stream", "'stream' must be a boolean");
        stream = v->get<bool>();
    }
    const std::string stream_format = string_field(body, "stream_format");
    if (!stream_format.empty() && stream_format != "sse" && stream_format != "audio") {
        reject("stream_format", str_cat("'stream_format' '", stream_format, "' is not supported (sse and audio are)"));
    }
    r.stream = stream_format == "audio"           ? SpeechApiRequest::Stream::Audio
               : stream_format == "sse" || stream ? SpeechApiRequest::Stream::Sse
                                                  : SpeechApiRequest::Stream::None;
    if (r.stream != SpeechApiRequest::Stream::None) {
        if (r.format != "pcm" && r.format != "wav") {
            reject("response_format", "streaming needs 'response_format' pcm or wav");
        }
        if (r.speed != 1.0 && !spec.native_speed) {
            reject("speed", "streaming needs 'speed' 1.0: a speed change runs on the whole audio");
        }
        if (r.sample_rate != 0 && r.sample_rate != spec.sample_rate) {
            reject("sample_rate", str_cat("streaming sends the model's ", spec.sample_rate, " Hz audio: 'sample_rate' ",
                                          r.sample_rate, " needs a request that is not streamed"));
        }
    }

    // Sampling: the model's defaults, extra_params, then the top-level fields.
    s.sampling = spec.sampling;
    if (const Json* extra = find_field(body, "extra_params")) {
        if (!extra->is_object()) reject("extra_params", "extra_params must be a JSON object/dict.");
        for (const auto& [key, value] : extra->items()) {
            if (value.is_null()) continue;
            if (key == "temperature") {
                s.sampling.temperature =
                    temperature_of(number_field(*extra, "temperature", 0, 2, false, "extra_params"));
            } else if (key == "top_p") {
                s.sampling.top_p = static_cast<float>(number_field(*extra, "top_p", 0, 1, true, "extra_params"));
            } else if (key == "top_k") {
                const int64_t k = int_field(value, "extra_params.top_k", -1, std::numeric_limits<int32_t>::max());
                s.sampling.top_k = k <= 0 ? 0 : static_cast<int>(k);
            } else if (key == "repetition_penalty") {
                s.sampling.repetition_penalty =
                    static_cast<float>(number_field(*extra, "repetition_penalty", 0, 1e308, true, "extra_params"));
            } else {
                reject(str_cat("extra_params.", key),
                       str_cat("'extra_params.", key, "' is not read by this model ",
                               "(temperature, top_p, top_k and repetition_penalty are)"));
            }
        }
    }
    if (find_field(body, "temperature") != nullptr) {
        s.sampling.temperature = temperature_of(number_field(body, "temperature", 0, 2, false));
    }
    if (find_field(body, "repetition_penalty") != nullptr) {
        s.sampling.repetition_penalty = static_cast<float>(number_field(body, "repetition_penalty", 0, 1e308, true));
    }
    if (const Json* v = find_field(body, "seed")) {
        s.sampling.seed = static_cast<uint64_t>(int_field(*v, "seed", std::numeric_limits<int64_t>::min(), kInt64Max));
    }
    if (const Json* v = find_field(body, "max_new_tokens")) {
        s.max_frames = int_field(*v, "max_new_tokens", 1, spec.max_context);
    }
    return r;
}

EncodedSpeech encode_speech(std::span<const float> samples, int model_rate, const SpeechApiRequest& r) {
    std::vector<float> audio(samples.begin(), samples.end());
    if (r.speed != 1.0 && !audio.empty()) {
        try {
            audio = audio::change_speed(audio, r.speed);
        } catch (const std::exception& e) {
            reject("speed", str_cat("the speed change failed: ", e.what()));
        }
    }
    int out_rate = r.sample_rate != 0 ? r.sample_rate : model_rate;
    if (r.format == "opus" && r.sample_rate == 0) out_rate = 48000;  // Opus takes no 44.1 kHz audio
    if (out_rate != model_rate) audio = audio::resample(audio, model_rate, out_rate);
    EncodedSpeech out;
    out.sample_rate = out_rate;
    out.samples = static_cast<int64_t>(audio.size());
    if (r.format == "wav" || r.format == "pcm") {
        if (r.format == "wav") out.bytes = audio::pcm16_wav_header(out_rate, static_cast<uint32_t>(audio.size() * 2));
        audio::append_pcm16(audio, out.bytes);
        return out;
    }
    const audio::Encoding e = r.format == "flac"  ? audio::Encoding::Flac
                              : r.format == "mp3" ? audio::Encoding::Mp3
                                                  : audio::Encoding::Opus;
    if (const std::optional<std::string> why = audio::encoder_unavailable(e)) {
        reject("response_format", str_cat("'response_format' ", r.format, " is not available on this server: ", *why));
    }
    try {
        out.bytes = audio::encode(audio, out_rate, e);
        return out;
    } catch (const std::exception& err) {
        reject(r.sample_rate != 0 ? "sample_rate" : "response_format", err.what());
    }
}

void SpeechHandlers::speech(const httplib::Request& req, httplib::Response& res) const {
    const auto start = std::chrono::steady_clock::now();
    const SpeechModelSpec& spec = service_.spec();
    const SpeechApiRequest request = parse_speech_request(parse_json_body(req.body), spec, service_.voices());
    const auto elapsed = [&] {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };
    const auto summary = [&](const SpeechCall& call, const char* how) {
        const SpeechResult& r = call.result;
        log::info(req.method, " ", req.path, ": ", how, " ", r.frames, " frames (",
                  static_cast<double>(r.audio.size()) / spec.sample_rate, " s)", r.truncated ? ", truncated" : "",
                  " in ", static_cast<int64_t>(r.timing.total_ms), " ms (prefill ",
                  static_cast<int64_t>(r.timing.prefill_ms), ", frames ", static_cast<int64_t>(r.timing.generate_ms),
                  ", codec ", static_cast<int64_t>(r.timing.codec_ms), ", first audio ",
                  static_cast<int64_t>(r.timing.first_audio_ms), ")");
    };

    if (request.stream == SpeechApiRequest::Stream::None) {
        const SpeechCall call = run(service_, request, {});
        SpeechApiRequest enc_req = request;
        if (spec.native_speed) enc_req.speed = 1.0;  // already applied natively during synthesis
        const EncodedSpeech out = encode_speech(call.result.audio, spec.sample_rate, enc_req);
        const SpeechResult& r = call.result;
        char duration[32];
        std::snprintf(duration, sizeof duration, "%.3f", static_cast<double>(out.samples) / out.sample_rate);
        res.set_header("x-audio-sample-rate", std::to_string(out.sample_rate));
        res.set_header("x-audio-channels", "1");
        res.set_header("x-audio-duration-seconds", duration);
        res.set_header("x-audio-truncated", r.truncated ? "true" : "false");
        const ordered_json usage = usage_json(r);
        res.set_header("x-vllm-omni-input-tokens", usage["input_tokens"].dump());
        res.set_header("x-vllm-omni-output-tokens", usage["output_tokens"].dump());
        res.set_header("x-vllm-omni-total-tokens", usage["total_tokens"].dump());
        res.set_header("x-vllm-omni-input-text-tokens", std::to_string(r.text_tokens));
        res.set_header("x-vllm-omni-input-audio-tokens", std::to_string(r.reference_frames));
        res.set_header("Server-Timing", server_timing(call, elapsed()));
        summary(call, "made");
        res.set_content(std::string(out.bytes.begin(), out.bytes.end()), content_type(request.format));
        return;
    }

    // Streamed: the generation runs on the service's thread, its pieces cross over to this one through a channel.
    const bool sse = request.stream == SpeechApiRequest::Stream::Sse;
    const bool wav = request.format == "wav";
    res.set_header("Cache-Control", "no-cache");
    if (!sse) {
        res.set_header("x-audio-sample-rate", std::to_string(spec.sample_rate));
        res.set_header("x-audio-channels", "1");
    }
    res.set_chunked_content_provider(
        sse ? "text/event-stream" : content_type(request.format),
        [this, request, sse, wav, &req, summary, spec](size_t, httplib::DataSink& out) {
            std::atomic<bool> client_gone = false;
            Channel<std::vector<uint8_t>> channel;
            std::optional<SpeechCall> call;
            std::string error;
            std::jthread worker([&] {
                bool header = wav;
                try {
                    call = run(service_, request, [&](std::span<const float> samples) {
                        if (client_gone.load()) return false;
                        std::vector<uint8_t> bytes;
                        if (header) bytes = audio::pcm16_wav_header(spec.sample_rate, std::nullopt);
                        header = false;
                        audio::append_pcm16(samples, bytes);
                        channel.push(std::move(bytes));
                        return true;
                    });
                } catch (const std::exception& e) {
                    error = e.what();
                }
                channel.close();
            });
            bool sent = false;
            const auto write = [&](const std::string& text) { return out.write(text.data(), text.size()); };
            std::deque<std::vector<uint8_t>> batch;
            while (channel.wait_take(batch, kAlivePollInterval)) {
                for (const std::vector<uint8_t>& bytes : batch) {
                    if (client_gone) break;
                    sent = true;
                    bool ok = false;
                    if (sse) {
                        ordered_json delta{{"type", "speech.audio.delta"},
                                           {"audio", base64_encode(bytes)},
                                           {"response_format", request.format},
                                           {"sample_rate", spec.sample_rate},
                                           {"channels", 1}};
                        ok = write("event: speech.audio.delta\ndata: " + delta.dump() + "\n\n");
                    } else {
                        ok = out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
                    }
                    if (!ok) client_gone = true;
                }
                if (!client_gone && req.is_connection_closed()) client_gone = true;
            }
            worker.join();
            if (call) summary(*call, client_gone ? "streamed (client gone)" : "streamed");
            if (client_gone) return false;
            if (sse) {
                if (!error.empty()) {
                    ordered_json e{
                        {"type", "speech.audio.error"},
                        {"error", {{"message", error}, {"type", "server_error"}, {"param", nullptr}, {"code", 500}}}};
                    if (sent) {
                        e["error"]["partial_audio"] = true;
                        e["error"]["action"] = "discard";
                    }
                    if (!write("event: speech.audio.error\ndata: " + e.dump() + "\n\n")) return false;
                } else {
                    char duration[32];
                    std::snprintf(duration, sizeof duration, "%.3f",
                                  static_cast<double>(call->result.audio.size()) / spec.sample_rate);
                    ordered_json done{{"type", "speech.audio.done"},
                                      {"duration", std::stod(duration)},
                                      {"usage", usage_json(call->result)},
                                      {"truncated", call->result.truncated}};
                    if (!write("event: speech.audio.done\ndata: " + done.dump() + "\n\n")) return false;
                }
            } else if (!error.empty()) {
                log::error(req.method, " ", req.path, ": a raw audio stream failed after its headers: ", error);
                return false;
            }
            out.done();
            return true;
        });
}

void SpeechHandlers::voices(const httplib::Request&, httplib::Response& res) const {
    ordered_json names = ordered_json::array(), uploaded = ordered_json::array();
    for (const std::string& v : service_.spec().voices)
        names.push_back(v);
    for (const Voice& v : service_.voices().list()) {
        names.push_back(v.name);
        uploaded.push_back(VoiceStore::entry(v));
    }
    res.set_content(ordered_json{{"voices", names}, {"uploaded_voices", uploaded}}.dump(), "application/json");
}

void SpeechHandlers::upload_voice(const httplib::Request& req, httplib::Response& res) const {
    if (!req.is_multipart_form_data()) {
        reject("audio_sample",
               "a voice is uploaded as multipart/form-data: audio_sample, consent, name, ref_text?, "
               "speaker_description?");
    }
    const httplib::MultipartFormData& form = req.form;
    for (const auto& [name, field] : form.fields) {
        if (name != "consent" && name != "name" && name != "ref_text" && name != "speaker_description") {
            reject(name, str_cat("'", name, "' is not a field of a voice upload"));
        }
    }
    for (const auto& [name, file] : form.files) {
        if (name != "audio_sample") reject(name, str_cat("'", name, "' is not a field of a voice upload"));
    }
    if (service_.spec().max_reference_seconds <= 0)
        reject("audio_sample", service_.spec().id + " has no voice cloning");
    if (!form.has_file("audio_sample")) reject("audio_sample", "'audio_sample' (the voice's audio file) is required");
    for (const char* f : {"consent", "name"}) {
        if (!form.has_field(f) || form.get_field(f).empty()) reject(f, str_cat("'", f, "' is required"));
    }
    const httplib::FormData& file = form.get_file("audio_sample");
    if (file.content.size() > kMaxVoiceBytes) {
        reject("audio_sample", str_cat("'audio_sample' is ", file.content.size(), " bytes; at most ", kMaxVoiceBytes));
    }
    Voice v;
    v.name = form.get_field("name");
    v.consent = form.get_field("consent");
    v.ref_text = form.has_field("ref_text") ? form.get_field("ref_text") : "";
    v.speaker_description = form.has_field("speaker_description") ? form.get_field("speaker_description") : "";
    v.mime_type = file.content_type.empty() ? "application/octet-stream" : file.content_type;
    v.file_size = static_cast<int64_t>(file.content.size());
    v.created_at =
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    try {
        v.clip = audio::decode(std::span(reinterpret_cast<const uint8_t*>(file.content.data()), file.content.size()));
    } catch (const Error& e) {
        reject("audio_sample", str_cat("'audio_sample' cannot be read: ", e.what()));
    }
    const double seconds = static_cast<double>(v.clip.samples.size()) / std::max(1, v.clip.sample_rate);
    if (seconds > service_.spec().max_reference_seconds) {
        reject("audio_sample", str_cat("'audio_sample' is ", seconds, " s long; at most ",
                                       service_.spec().max_reference_seconds, " s is read"));
    }
    try {
        v = service_.voices().add(std::move(v));
    } catch (const Error& e) {
        reject("name", e.what());
    }
    log::info(req.method, " ", req.path, ": voice '", v.name, "' uploaded (", seconds, " s)");
    res.set_content(ordered_json{{"success", true}, {"voice", VoiceStore::entry(v)}}.dump(), "application/json");
}

void SpeechHandlers::delete_voice(const httplib::Request& req, httplib::Response& res) const {
    const std::string name = req.path_params.count("name") != 0 ? req.path_params.at("name") : std::string();
    if (!service_.voices().remove(name)) {
        res.status = 404;
        res.set_content(ordered_json{{"success", false}, {"error", str_cat("Voice '", name, "' not found")}}.dump(),
                        "application/json");
        return;
    }
    res.set_content(
        ordered_json{{"success", true}, {"message", str_cat("Voice '", name, "' deleted successfully")}}.dump(),
        "application/json");
}

void SpeechHandlers::models(const httplib::Request&, httplib::Response& res, int64_t created) const {
    const SpeechModelSpec& spec = service_.spec();
    res.set_content(model_list_json(spec.id, spec.max_context, created).dump(), "application/json");
}

}  // namespace xs::server
