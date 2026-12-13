#include "speech/runner.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "audio/resample.h"
#include "engine/sampler.h"
#include "tokenizer/tokenizer.h"
#include "util/error.h"
#include "util/log.h"
#include "util/timer.h"

namespace xs {

namespace {

// Program indices within the runner's sessions.
constexpr size_t kLmBackbone = 0, kLmFirst = 1, kLmNext = 2;  // the backbone and predictor session (steps on the host)
constexpr size_t kLmFrame = 1;                                // ... (the predictor's steps in one program)
constexpr size_t kCodecLatent = 0, kCodecAudio = 1;           // the codec's
constexpr int64_t kPrefillChunk = 2048;                       // backbone rows a prefill step
constexpr int64_t kLatentChunk = 256;                         // frames a codec latent step

SamplingParams params(const SpeechSampling& s, bool penalty, uint64_t seed) {
    SamplingParams p;
    p.temperature = s.temperature;
    p.top_k = s.top_k;
    p.top_p = s.top_p;
    p.repetition_penalty = penalty ? s.repetition_penalty : 1.0f;
    p.seed = seed;
    return p;
}

const float* row(const TensorMap& out, const char* name, int64_t expect) {
    const HostTensor& t = out.at(name);
    XS_CHECK(t.dtype() == DType::F32 && t.numel() == expect, "speech: output ", name, " is ", dims_to_string(t.shape()),
             ", expected ", expect, " values");
    return t.data<float>();
}

}  // namespace

// The codec over one utterance's frames as they come: latent rows through its first program (KV slots), audio through
// its second over windows of `rows` that reach back `halo` rows. Whole and streamed replies use the same windows, so
// their samples are the same.
struct SpeechRunner::Codec {
    SpeechRunner& r;
    const SpeechModelSpec& s;
    const int64_t rows;         // of a window
    std::vector<float> latent;  // [rows, latent_width], one a frame so far
    int64_t latent_rows = 0;
    int64_t emitted = 0;  // frames whose samples went out
    double ms = 0;

    explicit Codec(SpeechRunner& runner) : r(runner), s(runner.spec_), rows(runner.codec_window_) { r.codec_->reset(); }
    int64_t piece() const { return rows - s.codec_halo; }  // the frames one window gives past the halo

    // The samples of frames [emitted, end) for the frames `codes` holds ([frames, codebooks]), at most what one window
    // gives; appends them to `out`. Returns the frames emitted.
    int64_t step(std::span<const int32_t> codes, int64_t end, std::vector<float>& out) {
        Timer t;
        const int64_t frames = static_cast<int64_t>(codes.size()) / s.codebooks;
        XS_CHECK(end <= frames && end > emitted, "speech: codec frames ", emitted, "..", end, " of ", frames);
        while (latent_rows < end) {
            const int64_t to = std::min(frames, latent_rows + kLatentChunk);
            TensorMap in, o;
            r.model_->codec_latent_inputs(codes, latent_rows, to, in);
            r.codec_->run(kCodecLatent, in, o, std::vector<std::string>{"latent"});
            const HostTensor& l = o.at("latent");
            XS_CHECK(l.numel() == (to - latent_rows) * s.latent_width, "speech: codec latent of ",
                     dims_to_string(l.shape()));
            latent.insert(latent.end(), l.data<float>(), l.data<float>() + l.numel());
            latent_rows = to;
        }
        const int64_t start = std::max<int64_t>(0, emitted - s.codec_halo);
        const int64_t stop = std::min(end, start + rows);
        HostTensor window(DType::F32, {rows, s.latent_width});
        const int64_t have = std::min(latent_rows, start + rows) - start;
        std::copy_n(latent.data() + start * s.latent_width, have * s.latent_width, window.data<float>());
        TensorMap in, o;
        r.model_->codec_audio_inputs(window, in);
        r.codec_->run(kCodecAudio, in, o, std::vector<std::string>{"audio"});
        const float* audio = row(o, "audio", rows * s.samples_per_frame);
        out.insert(out.end(), audio + (emitted - start) * s.samples_per_frame,
                   audio + (stop - start) * s.samples_per_frame);
        const int64_t n = stop - emitted;
        emitted = stop;
        ms += t.elapsed_ms();
        return n;
    }
};

std::unique_ptr<SpeechRunner> SpeechRunner::create(const std::filesystem::path& dir, const SpeechRunnerOptions& o) {
    std::unique_ptr<SpeechRunner> r(new SpeechRunner());
    r->options_ = o;
    r->model_ = load_speech_model(dir);
    r->spec_ = r->model_->spec();
    if (!o.model_id.empty()) r->spec_.id = o.model_id;
    if (o.max_context > 0) r->spec_.max_context = std::min(r->spec_.max_context, o.max_context);
    r->backend_ = make_backend(o.backend);
    const std::vector<graph::Graph> programs = r->model_->programs();
    if (r->spec_.non_autoregressive) {
        Timer t;
        SessionOptions so = o.session;
        so.max_context = r->spec_.max_context;
        std::vector<const graph::Graph*> ptrs;
        ptrs.reserve(programs.size());
        for (const graph::Graph& g : programs) ptrs.push_back(&g);
        r->lm_ = r->backend_->compile(ptrs, r->model_->weights(), so);
        log::info("speech model ", r->spec_.id, ": compiled ", programs.size(), " programs in ",
                  static_cast<int64_t>(t.elapsed_ms()), " ms");
        return r;
    }
    r->tokenizer_ = tok::Tokenizer::load(dir / r->spec_.tokenizer_dir);
    XS_CHECK(programs.size() == 5, "speech: a model of ", programs.size(), " programs");
    Timer t;
    SessionOptions lm = o.session;
    lm.max_context = r->spec_.max_context;
    if (o.predictor_on_device) {
        lm.max_step_tokens = {kPrefillChunk, 0};
        const graph::Graph* lm_programs[] = {&programs[SpeechModel::kBackbone],
                                             &programs[SpeechModel::kPredictorFrame]};
        r->lm_ = r->backend_->compile(lm_programs, r->model_->weights(), lm);
    } else {
        lm.max_step_tokens = {kPrefillChunk, 2, 1};
        const graph::Graph* lm_programs[] = {&programs[SpeechModel::kBackbone], &programs[SpeechModel::kPredictorFirst],
                                             &programs[SpeechModel::kPredictorNext]};
        r->lm_ = r->backend_->compile(lm_programs, r->model_->weights(), lm);
    }
    SessionOptions codec = o.session;
    codec.precision = o.codec_precision;
    codec.max_context = r->spec_.max_context;
    codec.max_step_tokens = {kLatentChunk, 0};
    XS_CHECK(o.chunk_frames > 0, "speech: pieces of ", o.chunk_frames, " frames");
    r->codec_window_ = r->spec_.codec_halo + o.chunk_frames;
    const graph::Graph audio = r->model_->codec_audio(r->codec_window_);
    const graph::Graph* codec_programs[] = {&programs[SpeechModel::kCodecLatent], &audio};
    r->codec_ = r->backend_->compile(codec_programs, r->model_->weights(), codec);
    log::info("speech model ", r->spec_.id, ": compiled in ", static_cast<int64_t>(t.elapsed_ms()), " ms");
    return r;
}

SpeechRunner::~SpeechRunner() = default;

Session& SpeechRunner::reference_session() {
    if (!reference_) {
        XS_CHECK(spec_.max_reference_seconds > 0, "speech: ", spec_.id, " has no voice cloning");
        Timer t;
        const std::vector<graph::Graph> stages = model_->reference_encoder();
        std::vector<const graph::Graph*> programs;
        for (const graph::Graph& g : stages)
            programs.push_back(&g);
        SessionOptions o = options_.session;
        o.precision = options_.reference_precision;
        o.max_context = spec_.reference_context;
        reference_ = backend_->compile(programs, model_->weights(), o);
        reference_stages_ = stages.size();
        log::info("speech model ", spec_.id, ": reference encoder compiled in ", static_cast<int64_t>(t.elapsed_ms()),
                  " ms");
    }
    return *reference_;
}

std::vector<int32_t> SpeechRunner::encode_reference(std::span<const float> samples, int sample_rate, double* ms) {
    Timer t;
    XS_CHECK(spec_.max_reference_seconds > 0, "speech: ", spec_.id, " has no voice cloning");
    if (samples.empty()) throw SpeechRefused("the reference audio holds no samples");
    const std::vector<float> clip = audio::resample(samples, sample_rate, spec_.sample_rate);
    const int64_t frames = (static_cast<int64_t>(clip.size()) + spec_.samples_per_frame - 1) / spec_.samples_per_frame;
    if (frames > spec_.reference_frames) {
        throw SpeechRefused(str_cat("the reference audio is ", static_cast<double>(samples.size()) / sample_rate,
                                    " s long; at most ", spec_.max_reference_seconds, " s is read"));
    }
    Session& s = reference_session();
    s.reset();
    HostTensor previous;
    for (size_t i = 0; i < reference_stages_; ++i) {
        TensorMap in, out;
        model_->reference_inputs(i, clip, i == 0 ? nullptr : &previous, frames, in);
        const bool last = i + 1 == reference_stages_;
        s.run(i, in, out, std::vector<std::string>{last ? "codes" : "out"});
        previous = out.at(last ? "codes" : "out");
    }
    XS_CHECK(previous.dtype() == DType::I32 && previous.numel() == frames * spec_.codebooks,
             "speech: reference codes of ", dims_to_string(previous.shape()));
    if (ms != nullptr) *ms = t.elapsed_ms();
    return {previous.data<int32_t>(), previous.data<int32_t>() + previous.numel()};
}

std::vector<float> SpeechRunner::decode(std::span<const int32_t> codes) {
    Codec codec(*this);
    std::vector<float> audio;
    const int64_t frames = static_cast<int64_t>(codes.size()) / spec_.codebooks;
    while (codec.emitted < frames)
        codec.step(codes, frames, audio);
    return audio;
}

SpeechResult SpeechRunner::generate(const SpeechRequest& req, const AudioSink& sink) {
    Timer total;
    SpeechResult res;
    if (spec_.non_autoregressive) {
        if (!req.references.empty()) {
            throw SpeechRefused(str_cat(spec_.id, " has no voice cloning; pick a built-in voice"));
        }
        SpeechModel::SynthesisResult sr =
            model_->synthesize(*lm_, req.text, req.voice, req.speed, req.sampling.seed, sink);
        res.audio = std::move(sr.audio);
        res.frames = sr.frames;
        res.text_tokens = sr.text_tokens;
        res.timing.prefill_ms = sr.text_ms;
        res.timing.generate_ms = sr.prosody_ms;
        res.timing.codec_ms = sr.decoder_ms;
        res.timing.first_audio_ms = sr.first_audio_ms;
        res.timing.total_ms = total.elapsed_ms();
        return res;
    }
    const int64_t n_cb = spec_.codebooks;
    const size_t most = static_cast<size_t>(std::max(1, spec_.max_speakers));
    if (req.references.size() > most) {
        throw SpeechRefused(str_cat(req.references.size(), " voice references; ", spec_.id, " takes at most ", most));
    }
    std::vector<std::vector<int32_t>> encoded(req.references.size());
    std::vector<SpeechVoice> voices;
    for (size_t i = 0; i < req.references.size(); ++i) {
        const SpeechReference& ref = req.references[i];
        if (ref.speaker < 0 || ref.speaker >= static_cast<int>(most) ||
            (i > 0 && ref.speaker <= req.references[i - 1].speaker)) {
            throw SpeechRefused(str_cat("voice references for speakers 0 to ", most - 1, ", each once, in order; got ",
                                        "speaker ", ref.speaker));
        }
        double ms = 0;
        if (ref.codes.empty()) encoded[i] = encode_reference(ref.samples, ref.sample_rate, &ms);
        res.timing.reference_ms += ms;
        voices.push_back({ref.speaker, ref.text, ref.codes.empty() ? encoded[i] : ref.codes});
    }
    SpeechRows rows = model_->prompt(*tokenizer_, req.text, voices);
    res.text_tokens = rows.text_tokens();
    res.reference_frames = rows.frames();
    const int64_t max_frames = req.max_frames > 0 ? req.max_frames : spec_.default_max_frames;
    if (rows.size() >= spec_.max_context) {
        throw SpeechRefused(
            str_cat("the prompt is ", rows.size(), " rows; the model's limit is ", spec_.max_context - 1));
    }

    // The prompt through the backbone.
    Timer t;
    lm_->reset();
    TensorMap out;
    for (int64_t b = 0; b < rows.size(); b += kPrefillChunk) {
        TensorMap in;
        model_->backbone_inputs(rows, b, std::min(rows.size(), b + kPrefillChunk), in);
        lm_->run(kLmBackbone, in, out);
    }
    res.timing.prefill_ms = t.elapsed_ms();

    // The frame loop. The backbone's sampler counts the prompt's frames and the generated ones for its repetition
    // penalty, as its candidates (codebook 0's codes).
    const uint64_t seed = req.sampling.seed;
    Sampler main(params(req.sampling, true, seed));
    Sampler codes(params(req.sampling, false, seed ^ 0x9e3779b97f4a7c15ull));
    std::vector<int32_t> prompt_history, history;
    for (int64_t r = 0; r < rows.size(); ++r) {
        if (rows.frame[static_cast<size_t>(r)] != 0)
            prompt_history.push_back(rows.codes[static_cast<size_t>(r * n_cb)]);
    }
    Codec codec(*this);
    std::vector<float> piece;
    bool stopped = false;
    const auto send = [&](bool final) {
        const int64_t target = codec.piece();
        while (!stopped && codec.emitted < res.frames && (final || res.frames - codec.emitted >= target)) {
            piece.clear();
            codec.step(res.codes, res.frames, piece);
            if (res.timing.first_audio_ms == 0) res.timing.first_audio_ms = total.elapsed_ms();
            res.audio.insert(res.audio.end(), piece.begin(), piece.end());
            if (!sink(piece)) stopped = true;
            if (!final) break;
        }
    };
    t.reset();
    double codec_in_loop = 0;
    std::vector<float> logits;
    std::vector<int32_t> frame(static_cast<size_t>(n_cb));
    bool ended = false;
    while (!stopped) {
        if (res.frames == max_frames || rows.size() >= spec_.max_context) break;
        const float* l = row(out, "logits", spec_.candidates);
        logits.assign(l, l + spec_.candidates);
        const int32_t c = main.sample(logits, prompt_history, history);
        if (c == spec_.candidates - 1) {
            ended = true;
            break;
        }
        history.push_back(c);
        frame[0] = c;
        Timer pt;
        TensorMap in, po;
        if (options_.predictor_on_device) {
            // The draws the host's steps would make, in order, from the same stream.
            HostTensor draws(DType::F32, {n_cb - 1, 4});
            for (int64_t j = 0; j < n_cb - 1; ++j) {
                float* d = draws.data<float>() + j * 4;
                d[0] = codes.greedy() ? 0.0f : static_cast<float>(codes.uniform());
                d[1] = req.sampling.temperature;
                d[2] = static_cast<float>(req.sampling.top_k);
                d[3] = req.sampling.top_p;
            }
            model_->predictor_frame_inputs(out.at("hidden"), c, std::move(draws), in);
            lm_->run(kLmFrame, in, po, std::vector<std::string>{"codes"});
            const HostTensor& got = po.at("codes");
            XS_CHECK(got.dtype() == DType::I32 && got.numel() == n_cb - 1, "speech: predictor codes of ",
                     dims_to_string(got.shape()));
            std::copy_n(got.data<int32_t>(), n_cb - 1, frame.begin() + 1);
        } else {
            lm_->truncate(kLmFirst, 0);
            model_->predictor_first_inputs(out.at("hidden"), c, in);
            lm_->run(kLmFirst, in, po, std::vector<std::string>{"logits"});
            for (int64_t j = 1; j < n_cb; ++j) {
                if (j > 1) {
                    in.clear();
                    model_->predictor_next_inputs(j, frame[static_cast<size_t>(j - 1)], in);
                    lm_->run(kLmNext, in, po, std::vector<std::string>{"logits"});
                }
                const int64_t size = spec_.codebook_sizes[static_cast<size_t>(j)];
                const float* pl = row(po, "logits", size);
                logits.assign(pl, pl + size);
                frame[static_cast<size_t>(j)] = codes.sample(logits, {}, {});
            }
        }
        res.timing.predictor_ms += pt.elapsed_ms();
        res.codes.insert(res.codes.end(), frame.begin(), frame.end());
        ++res.frames;
        model_->append_frame(rows, frame);
        if (sink) {
            Timer c2;
            send(false);
            codec_in_loop += c2.elapsed_ms();
        }
        if (res.frames == max_frames || rows.size() >= spec_.max_context) break;
        in.clear();
        Timer bt;
        model_->backbone_inputs(rows, rows.size() - 1, rows.size(), in);
        lm_->run(kLmBackbone, in, out);
        res.timing.backbone_ms += bt.elapsed_ms();
    }
    res.timing.generate_ms = t.elapsed_ms() - codec_in_loop;
    res.truncated = !ended && !stopped;
    if (sink) {
        send(true);
    } else {
        while (codec.emitted < res.frames)
            codec.step(res.codes, res.frames, res.audio);
    }
    res.timing.codec_ms = codec.ms;
    res.timing.total_ms = total.elapsed_ms();
    return res;
}

double SpeechRunner::warm_up() {
    Timer t;
    SpeechRequest r;
    r.text = "Hello.";
    r.sampling = spec_.sampling;
    r.max_frames = codec_window_;
    generate(r);
    if (spec_.max_reference_seconds > 0) {
        const std::vector<float> clip(static_cast<size_t>(spec_.sample_rate), 0.0f);
        encode_reference(clip, spec_.sample_rate);
    }
    return t.elapsed_ms();
}

}  // namespace xs
