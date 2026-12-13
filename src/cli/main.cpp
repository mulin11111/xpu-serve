// xpu-serve command line: serve | run | bench | convert | perplexity | info.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>
#include <vector>

#include "backend/backend.h"
#include "chat/chat_template.h"
#include "chat/output_parser.h"
#include "cli/args.h"
#include "convert/calibration_data.h"
#include "convert/convert.h"
#include "convert/gguf/gguf_import.h"
#include "decision/runner.h"
#include "decision/service.h"
#include "embedding/runner.h"
#include "embedding/service.h"
#include "eval/perplexity.h"
#include "audio/audio.h"
#include "image/encode.h"
#include "image/image.h"
#include "imagegen/runner.h"
#include "imagegen/service.h"
#include "hub/fit_devices.h"
#include "hub/model_source.h"
#include "models/cohere_asr/cohere_asr.h"
#include "models/letter_readout/letter_readout.h"
#include "models/policy.h"
#include "policy/runner.h"
#include "policy/service.h"
#include "server/decision_handlers.h"
#include "server/server.h"
#include "server/transcription_handlers.h"
#include "service/engine_service.h"
#include "service/transcriber_service.h"
#include "speech/runner.h"
#include "speech/service.h"
#include "util/timer.h"
#include "tokenizer/tokenizer.h"
#include "util/error.h"
#include "util/log.h"

#ifndef XS_VERSION
#define XS_VERSION "dev"
#endif

namespace xs::cli {
namespace {

const char* kUsage =
    "xpu-serve " XS_VERSION " - LLM serving on Intel GPUs\n"
    "\n"
    "usage:\n"
    "  xpu-serve serve <model> [options]       OpenAI-compatible server (a decision model: the System One API; an\n"
    "                                          embedding model: /v1/embeddings)\n"
    "  xpu-serve run   <model> [options]       chat in the terminal (--prompt for one shot; an embedding model: the\n"
    "                                          embedding of --prompt)\n"
    "  xpu-serve bench <model> [options]       prefill / decode speed, a decision model's latency, or an embedding\n"
    "                                          model's latency and throughput\n"
    "  xpu-serve convert <model-dir> --out <dir> [--quant q4|q8] [--method rtn|awq|gptq]   quantized pack\n"
    "  xpu-serve convert <file.gguf> <out-dir> [--mtp <mtp.gguf>] [--mmproj <mmproj.gguf>] [--ple <table.gguf>]\n"
    "                                          a GGUF file as a pack, its tensors as the file stores them, with the\n"
    "                                          companions <model> takes (--mtp: its MTP head, --mmproj: its vision\n"
    "                                          tower, --ple: its n-gram table, from files of their own)\n"
    "  xpu-serve perplexity <model> --text <file> [--save-base <file> | --kl-base <file>]\n"
    "                                          a language model's perplexity over a text, and how far its predictions\n"
    "                                          are from a base run's (KL divergence, same top token): a pack against\n"
    "                                          its checkpoint\n"
    "  xpu-serve info                          backends and devices\n"
    "\n"
    "<model> is a model directory: a Hugging Face checkpoint (config.json, *.safetensors, tokenizer.json) or a pack\n"
    "'xpu-serve convert' wrote; or a GGUF file (a split one by its first part, *-00001-of-0000N.gguf), imported once\n"
    "into a pack in xpu-serve's cache, again when it changes, with the MTP head and vision tower files beside it that\n"
    "its import reads (--mtp and --mmproj name others, --ple a table in place of its own); or -hf <org/name> (a\n"
    "Hugging Face repository, downloaded into the Hugging Face cache), or -hf <org/name:QUANT> (one GGUF file of it,\n"
    "imported likewise; an image pipeline's DiT with the pipeline its model card names and its text encoder's GGUF\n"
    "file, e.g. -hf unsloth/Qwen-Image-2.1-GGUF:Q8_0); convert takes -hf in place of <model-dir> or <file.gguf>.\n"
    "Run 'xpu-serve <command> --help' for the options of a command.\n";

std::string default_backend() {
    const auto all = available_backends();
    return all.empty() ? "cpu-ref" : all.front();
}

void add_engine_options(Args& a) {
    a.value(
         "backend",
         "backend: " +
             [] {
                 std::string s;
                 for (const auto& b : available_backends())
                     s += (s.empty() ? "" : " | ") + b;
                 return s;
             }(),
         default_backend())
        .value("device", "device, e.g. GPU, GPU.1, CPU (default: the backend's choice)")
        .value("devices",
               "a language model's layers split across these devices, e.g. GPU.0,GPU.1: each holds its layers' "
               "weights and KV cache, the hidden state handed on once a step, one device at work at a time (memory, "
               "not speed)")
        .value("split",
               "--devices: a share of the layers a device, e.g. 3,1 (default: the cuts that leave the most room on "
               "the device with the least)")
        .value("split-layers", "--devices: the first layer of each device after the first, e.g. 20 (or 16,32)")
        .value("precision", "compute precision: f16 | f32", "f16")
        .value("kv-dtype",
               "KV cache: auto (the precision's float) | i8 (int8, a scale per token and head) | turbo4 | turbo3 | "
               "turbo2 (TurboQuant: 4, 3 or 2 bits a value), or <keys>:<values>, e.g. i8:turbo4",
               "auto")
        .value("ctx", "context length in tokens (prompt + output)", "8192")
        .value("sliding-kv",
               "a model's sliding attention layers in the KV cache: window (their window alone: a longer context "
               "fits; a prompt's prefix is reused from the end of a chat's messages) | full (every key: any shared "
               "prefix is reused)",
               "window")
        .value("prefill-chunk", "tokens per prefill step", "1024")
        .value("sequences",
               "requests in flight at once, each its own cached prompt and its KV cache of --ctx tokens, their "
               "decode steps run as one (in turn with --spec; a long prefill gives way at the end of each chunk); "
               "bench --prompts: that many at a time",
               "1")
        .value("backend-opt", "backend options as key=value[,key=value]")
        .value("text-encoder-device",
               "image models: the device of the text encoder, e.g. GPU.1 (default: --device's)")
        .value("spec",
               "speculative decoding: off | mtp (the model's MTP head, or a Gemma 4 assistant with --drafter) | "
               "dflash | dspine (a block drafter checkpoint with --drafter) | dspark (Inkling 2's own drafter) | "
               "diffusion | single_forward (ZAYA's single-forward self-speculative diffusion) | "
               "ngram (prompt lookup: drafts copied from where the last tokens occurred before; any model)",
               "off")
        .value("spec-k",
               "speculative decoding: drafts per round (default: 3, 7 of a block drafter's block, 2 of DSpark's, 7 "
               "of prompt lookup)")
        .flag("spec-adaptive",
              "speculative decoding: each round's drafts chosen between 1 and --spec-k by the request's acceptance "
              "so far and what rounds of each count cost on the device")
        .value("ngram-min",
               "--spec ngram: the shortest suffix looked up, in tokens (default: --ngram-max, or 5 without either)")
        .value("ngram-max",
               "--spec ngram: the longest suffix looked up, in tokens (default: --ngram-min, or 5 without either)")
        .value("drafter",
               "speculative decoding: a drafter checkpoint (a Gemma 4 assistant, a DFlash or DSpine drafter), or a "
               "GGUF file of one (imported as <model> is)")
        .value("hf",
               "instead of <model>: a Hugging Face repository, downloaded into the Hugging Face cache (org/name), "
               "or one GGUF file of it, imported into a pack (org/name:QUANT, e.g. :Q4_K_M); @revision after the name "
               "picks a branch, tag or commit")
        .value("mtp",
               "a GGUF model: its MTP head or drafter from this file of its own (llama.cpp's draft model; default: "
               "the one beside the file, or its repository's, when the file has none)")
        .value("mmproj",
               "a GGUF model: its vision tower from this file of its own (llama.cpp's mmproj; default: the one beside "
               "the file, or its repository's, for a model whose import reads one)")
        .value("ple",
               "a GGUF model: its n-gram table from this file of its own, in place of the model's (llama.cpp's --ple: "
               "Qwen4's at another precision, e.g. unsloth's engram/*.gguf_file)")
        .value("base",
               "a GGUF file of an image pipeline's DiT: its pipeline (a directory, or org/name), whose configs, VAE, "
               "processor and scheduler it takes (default with -hf: the base_model its repository's model card names)")
        .value("text-encoder",
               "a GGUF file of an image pipeline's DiT: its text encoder from this GGUF file, or org/name[:QUANT] "
               "(default: a GGUF file of the release the pipeline's text encoder is, at the DiT file's quantization "
               "or else Q8_0, from its repository under the DiT repository's owner; else the pipeline's own)")
        .value("hf-drafter", "instead of --drafter: the drafter's Hugging Face repository (org/name, or org/name:QUANT)")
        .value("draft-shortlist",
               "speculative decoding: an MTP or block drafter picks among this many tokens, chosen by a one-bit "
               "sketch of the output layer and re-scored exactly (0: it reads the whole layer; default: 64 for MTP, "
               "256 for block drafters)",
               "")
        .value("candidates",
               "sampling: a row's largest logits the device hands the sampler in place of the row, beside the row's "
               "sums and a draw from all of it (0: every sampled row comes back whole)",
               "256")
        .value("lora",
               "a LoRA adapter in llama.cpp's GGUF form, added to the weights it changes as the programs read them "
               "(the weights stay as stored)")
        .value("lora-scale", "--lora: its changes times this (llama.cpp's scale: and alpha / rank)", "1")
        .value("readout",
               "serve a language model as a decision model, its answers read at the option letters: letters | "
               "openjev (OpenJev's published calibration)")
        .value("readout-temperature", "--readout: the letter scores are divided by it (default: the preset's)")
        .value("readout-noul-temperature",
               "--readout: the slope of a yes / no answer's calibration (default: the preset's)")
        .value("readout-noul-bias", "--readout: the bias of a yes / no answer's calibration (default: the preset's)")
        .value("set-size",
               "decision models that read questions packed after their state (d1): how many at most, 1 for each "
               "alone (default: the checkpoint's)")
        .value("log-level", "debug | info | warn | error", "info")
        .flag("no-vision", "do not load the model's vision encoder (text only)")
        .value("image-max-pixels", "resize images to at most this many pixels (Qwen3-VL's processor; default: the "
                                   "checkpoint's bound)")
        .flag("help", "show this help")
        .alias("-hf", "hf")
        .alias("-hfd", "hf-drafter");
}

hub::SourceOptions source_options() {
    hub::SourceOptions o = hub::SourceOptions::from_env();
    o.converter = std::string("xpu-serve ") + XS_VERSION;
    return o;
}

template <typename Map>
void parse_backend_opts(const Args& a, Map& extra) {
    const std::string& opts = a.get("backend-opt");
    for (size_t pos = 0; pos < opts.size();) {
        const size_t comma = std::min(opts.find(',', pos), opts.size());
        const std::string kv = opts.substr(pos, comma - pos);
        const size_t eq = kv.find('=');
        if (eq == std::string::npos || eq == 0) fail("--backend-opt expects key=value, got '", kv, "'");
        extra[kv.substr(0, eq)] = kv.substr(eq + 1);
        pos = comma + 1;
    }
}

ServiceOptions service_options(const Args& a) {
    ServiceOptions o;
    o.backend = a.get("backend");
    o.session.device = a.get("device");
    if (a.has("devices")) {
        if (a.has("device")) fail("give --device or --devices, not both");
        o.split = split::parse_request(a.get("devices"), a.get("split"), a.get("split-layers"));
    } else if (a.has("split") || a.has("split-layers")) {
        fail("--split and --split-layers divide the layers among --devices");
    }
    const std::string& p = a.get("precision");
    if (p == "f16") {
        o.session.precision = DType::F16;
    } else if (p == "f32") {
        o.session.precision = DType::F32;
    } else {
        fail("--precision must be f16 or f32, got '", p, "'");
    }
    o.session.kv = quant::parse_kv_formats(a.get("kv-dtype"));
    o.vision = !a.has("no-vision");
    const std::string& sliding = a.get("sliding-kv");
    if (sliding != "window" && sliding != "full") fail("--sliding-kv must be window or full, got '", sliding, "'");
    o.window_kv = sliding == "window";
    if (a.has("image-max-pixels")) o.image_max_pixels = a.get_int("image-max-pixels");
    o.vision_required = a.has("image-max-pixels");
    o.engine.max_context = a.get_int("ctx");
    o.engine.prefill_chunk = a.get_int("prefill-chunk");
    o.engine.sequences = a.get_int("sequences");
    if (o.engine.sequences < 1) fail("--sequences must be at least 1, got ", o.engine.sequences);
    const std::string& spec = a.get("spec");
    if (spec == "mtp" || spec == "dflash" || spec == "dspine" || spec == "dspark" || spec == "diffusion" ||
        spec == "single_forward" || spec == "ngram") {
        o.spec = spec;
        o.engine.spec_k = a.get("spec-k").empty() ? kDraftersCount : a.get_int("spec-k");
        if (o.engine.spec_k != kDraftersCount && o.engine.spec_k < 1) fail("--spec-k must be at least 1, got ", o.engine.spec_k);
    } else if (spec != "off") {
        fail("--spec must be off, mtp, dflash, dspine, dspark, diffusion, single_forward or ngram, got '", spec, "'");
    }
    o.engine.adaptive_k = a.has("spec-adaptive");
    if (o.engine.adaptive_k && spec == "off") fail("--spec-adaptive chooses the drafts of --spec rounds: give --spec");
    if (spec == "ngram") {
        // Either length alone sets both (vLLM's prompt_lookup_min and prompt_lookup_max).
        const bool has_min = a.has("ngram-min"), has_max = a.has("ngram-max");
        spec::NgramOptions n;
        if (has_min || has_max) {
            n.min = static_cast<int>(a.get_int(has_min ? "ngram-min" : "ngram-max"));
            n.max = static_cast<int>(a.get_int(has_max ? "ngram-max" : "ngram-min"));
        }
        if (n.min < 1 || n.max < n.min) fail("--ngram-min and --ngram-max: 1 <= min <= max, got ", n.min, " and ", n.max);
        o.engine.ngram = n;
    } else if (a.has("ngram-min") || a.has("ngram-max")) {
        fail("--ngram-min and --ngram-max are for --spec ngram");
    }
    if (a.has("drafter") && a.has("hf-drafter")) fail("give --drafter or --hf-drafter, not both");
    if (a.has("drafter") || a.has("hf-drafter")) {
        const hub::ModelSpec drafter{.path = a.get("drafter"), .hf = a.get("hf-drafter")};
        o.drafter = hub::resolve_model(drafter, hub::FileRole::Drafter, source_options()).dir;
    }
    if (!o.drafter.empty() && (spec == "off" || spec == "ngram")) fail("--drafter drafts for --spec mtp, dflash or dspine");
    if (o.drafter.empty() && (spec == "dflash" || spec == "dspine")) fail("--spec ", spec, " needs --drafter <its checkpoint>");
    o.draft_shortlist = a.get("draft-shortlist").empty()
                            ? ((spec == "dflash" || spec == "dspine") ? 256 : 64)
                            : a.get_int("draft-shortlist");
    if (o.draft_shortlist < 0) fail("--draft-shortlist must be 0 or more, got ", o.draft_shortlist);
    o.candidates = a.get_int("candidates");
    if (o.candidates < 0) fail("--candidates must be 0 or more, got ", o.candidates);
    o.lora = a.get("lora");
    o.lora_scale = static_cast<float>(a.get_double("lora-scale"));
    if (o.lora.empty() && a.get("lora-scale") != "1") fail("--lora-scale scales --lora <adapter.gguf>");
    parse_backend_opts(a, o.session.extra);
    return o;
}

// A model directory answers decisions: it holds a decision model, or --readout reads a language model as one.
bool decides(const Args& a, const std::string& dir) {
    return a.has("readout") || model_kind(dir) == ModelKind::Decision;
}

// The decision runtime for `dir`: its decision model, or with --readout its language model read at the option letters.
std::unique_ptr<DecisionRunner> decision_runner(const Args& a, const std::string& dir, const DecisionRunnerOptions& o) {
    if (!a.has("readout")) {
        DecisionRunnerOptions with = o;
        if (a.has("set-size")) with.load.set_size = a.get_int("set-size");
        return DecisionRunner::create(dir, with);
    }
    if (a.has("set-size")) fail("--set-size is for a decision model that packs questions (d1), not --readout");
    if (model_kind(dir) != ModelKind::Language) fail("--readout reads a language model; '", dir, "' is not one");
    std::optional<letter_readout::Settings> settings = letter_readout::preset(a.get("readout"));
    if (!settings) {
        std::string list;
        for (const auto& n : letter_readout::preset_names())
            list += (list.empty() ? "" : ", ") + n;
        fail("--readout must be one of ", list, "; got '", a.get("readout"), "'");
    }
    if (a.has("readout-temperature")) settings->temperature = a.get_double("readout-temperature");
    if (a.has("readout-noul-temperature")) settings->noul_temperature = a.get_double("readout-noul-temperature");
    if (a.has("readout-noul-bias")) settings->noul_bias = a.get_double("readout-noul-bias");
    return DecisionRunner::create(dir, o,
                                  letter_readout::make(load_model(dir, LoadOptions{.vision = false}), *settings));
}

// --devices splits a language model's layers; other kinds of model run on one device.
void refuse_split(const ServiceOptions& so, const char* kind) {
    if (!so.split.devices.empty()) {
        fail("--devices splits a language model's layers across devices; ", kind, " runs on one (--device)");
    }
}

DecisionRunnerOptions decision_options(const ServiceOptions& so) {
    refuse_split(so, "a decision model");
    DecisionRunnerOptions o;
    o.backend = so.backend;
    o.session = so.session;
    o.session.max_context = so.engine.max_context;
    o.chunk_tokens = so.engine.prefill_chunk;
    o.model_id = so.model_id;
    if (!so.spec.empty()) fail("--spec is for language models: a decision model generates no text");
    return o;
}

// The runtime of an embedding model; --ctx can lower its longest input.
EmbeddingRunnerOptions embedding_options(const Args& a, const ServiceOptions& so) {
    refuse_split(so, "an embedding model");
    if (!so.spec.empty()) fail("--spec is for language models: an embedding model generates no text");
    if (a.has("readout")) fail("--readout reads a language model as a decision model, not an embedding model");
    if (a.has("set-size")) fail("--set-size does not apply to an embedding model");
    EmbeddingRunnerOptions o;
    o.backend = so.backend;
    o.session = so.session;
    o.session.max_context = so.engine.max_context;
    o.model_id = so.model_id;
    return o;
}

// The runtime of a text-to-image model: its text encoder on --text-encoder-device when given (a second GPU, where the
// device holds the denoiser and the text encoder together only quantized).
ImageRunnerOptions image_options(const Args& a, const ServiceOptions& so) {
    refuse_split(so, "an image model (its text encoder takes --text-encoder-device)");
    if (!so.spec.empty()) fail("--spec is for language models: an image model generates no text");
    for (const char* flag : {"readout", "set-size", "drafter", "lora"}) {
        if (a.has(flag)) fail("--", flag, " does not apply to an image model");
    }
    ImageRunnerOptions o;
    o.backend = so.backend;
    o.session = so.session;
    o.text_encoder_device = a.get("text-encoder-device");
    o.model_id = so.model_id;
    return o;
}

SpeechRunnerOptions speech_options(const Args& a, const ServiceOptions& so) {
    refuse_split(so, "a speech model");
    if (!so.spec.empty()) fail("--spec is for language models: a speech model's frames are not drafted");
    for (const char* flag : {"readout", "set-size", "drafter", "lora"}) {
        if (a.has(flag)) fail("--", flag, " does not apply to a speech model");
    }
    SpeechRunnerOptions o;
    o.backend = so.backend;
    o.session = so.session;
    o.model_id = so.model_id;
    if (a.has("ctx")) o.max_context = a.get_int("ctx");
    return o;
}

// The request a run or a bench makes: --prompt, a voice reference (--voice-audio and --voice-text), the sampling.
SpeechRequest speech_request(const Args& a, const SpeechModelSpec& spec, SpeechReference& reference) {
    SpeechRequest r;
    r.text = a.get("prompt");
    r.sampling = spec.sampling;
    if (a.has("temperature")) r.sampling.temperature = static_cast<float>(a.get_double("temperature"));
    if (a.has("top-p")) r.sampling.top_p = static_cast<float>(a.get_double("top-p"));
    if (a.has("top-k")) r.sampling.top_k = a.get_int("top-k");
    if (a.has("seed")) r.sampling.seed = static_cast<uint64_t>(std::stoull(a.get("seed")));
    if (a.has("max-frames")) r.max_frames = a.get_int("max-frames");
    if (a.has("voice")) r.voice = a.get("voice");
    if (a.has("speed")) r.speed = a.get_double("speed");
    XS_CHECK(a.has("voice-audio") == a.has("voice-text"),
             "voice cloning takes both --voice-audio (a clip) and --voice-text (its transcript)");
    if (a.has("voice-audio")) {
        std::ifstream f(a.get("voice-audio"), std::ios::binary);
        XS_CHECK(f.good(), "cannot read ", a.get("voice-audio"));
        const std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
        audio::Audio clip = audio::decode(bytes);
        reference.samples = std::move(clip.samples);
        reference.sample_rate = clip.sample_rate;
        reference.text = a.get("voice-text");
        r.references = std::span<const SpeechReference>(&reference, 1);
    }
    return r;
}

// --size WIDTHxHEIGHT, or the model's default (0x0).
std::pair<int64_t, int64_t> image_size(const Args& a) {
    if (!a.has("size")) return {0, 0};
    long long w = 0, h = 0;
    char tail = 0;
    if (std::sscanf(a.get("size").c_str(), "%lldx%lld%c", &w, &h, &tail) != 2 || w <= 0 || h <= 0) {
        fail("--size must be WIDTHxHEIGHT, e.g. 1024x1024; got '", a.get("size"), "'");
    }
    return {w, h};
}

ImageRequest image_request(const Args& a) {
    ImageRequest r;
    r.prompt = a.get("prompt");
    std::tie(r.width, r.height) = image_size(a);
    r.steps = a.has("steps") ? a.get_int("steps") : 0;
    r.negative_prompt = a.get("negative-prompt");
    if (a.has("cfg-scale")) r.guidance = static_cast<float>(a.get_double("cfg-scale"));
    if (a.has("seed")) r.seed = static_cast<uint64_t>(a.get_int("seed"));
    if (a.has("image")) {
        const std::string list = a.get("image");
        for (size_t pos = 0; pos <= list.size();) {
            const size_t comma = std::min(list.find(',', pos), list.size());
            if (comma > pos) {
                const std::string path = list.substr(pos, comma - pos);
                std::ifstream f(path, std::ios::binary);
                XS_CHECK(f.good(), "cannot read ", path);
                const std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
                r.reference_images.push_back(image::decode(bytes));
            }
            pos = comma + 1;
        }
    }
    return r;
}

// Flags of other kinds of model, refused by name rather than ignored.
void refuse_flags(const Args& a, std::initializer_list<const char*> flags, const char* kind) {
    for (const char* flag : flags) {
        if (a.has(flag)) fail("--", flag, " does not apply to ", kind);
    }
}

// The model a command is given: its first positional (a model directory or a GGUF file) or --hf, with --mtp,
// --mmproj, --base and --text-encoder; `rest` gets the positionals after it.
hub::ModelSpec model_spec(const Args& a, std::vector<std::string>* rest) {
    hub::ModelSpec spec;
    std::vector<std::string> pos = a.positionals();
    if (a.has("hf")) {
        spec.hf = a.get("hf");
    } else if (!pos.empty()) {
        spec.path = pos.front();
        pos.erase(pos.begin());
    }
    spec.mtp = a.get("mtp");
    spec.mmproj = a.get("mmproj");
    spec.ple = a.get("ple");
    spec.base = a.get("base");
    spec.text_encoder = a.get("text-encoder");
    *rest = std::move(pos);
    return spec;
}

// The directory a command reads: <model>, or --hf, resolved (downloaded, imported) before anything loads.
hub::ModelSource model_arg(const Args& a, const char* command) {
    std::vector<std::string> rest;
    const hub::ModelSpec spec = model_spec(a, &rest);
    if (!rest.empty() || (spec.path.empty() && spec.hf.empty())) {
        fail("usage: xpu-serve ", command, " <model-dir | file.gguf> [options], or xpu-serve ", command,
             " --hf <org/name[:QUANT]> [options]");
    }
    const hub::ModelSource model = hub::resolve_model(spec, hub::FileRole::Model, source_options());
    // A language model's checkpoint from the Hub that does not fit the device(s): its q4 pack, converted once
    // (CLAUDE.md section 9).
    const ServiceOptions so = service_options(a);
    hub::FitOptions fit;
    fit.backend = so.backend;
    fit.devices = so.split.devices.empty() ? std::vector<std::string>{} : so.split.devices;
    if (fit.devices.empty() && !so.session.device.empty()) fit.devices = {so.session.device};
    fit.precision = so.session.precision;
    fit.vision = so.vision;
    fit.converter = std::string("xpu-serve ") + XS_VERSION;
    return hub::fit_devices(model, fit, source_options());
}

bool wants_help(const Args& a, const char* command, const char* summary) {
    if (!a.has("help")) return false;
    std::printf("usage: xpu-serve %s %s\n\noptions:\n%s", command, summary, a.usage().c_str());
    return true;
}

// `convert <file.gguf> <out-dir>` (or `--out <dir>`), or `convert --hf <org/name:QUANT> <out-dir>`: the file's tensors
// go into the pack as it stores them, so the quantization options have nothing to choose and are refused by name.
// `rest`: the positionals after the model.
// A DiT's GGUF file with the pipeline and text encoder found for it (hub/pipeline_source.h): the pipeline's pack
// (gguf_import::import_image_gguf).
int convert_image_gguf(const hub::SourceFiles& files, const std::string& out) {
    gguf_import::ImageImportOptions o;
    o.source = files.gguf;
    o.base = files.base;
    o.text_encoder = files.text_encoder;
    o.output = out;
    o.converter = std::string("xpu-serve ") + XS_VERSION;
    const gguf_import::ImportReport r = gguf_import::import_image_gguf(o);
    std::printf("imported %s%s into a %s pipeline, %lld tensors\n", o.source.filename().string().c_str(),
                o.text_encoder.empty() ? "" : (" and " + o.text_encoder.filename().string()).c_str(),
                r.architecture.c_str(), static_cast<long long>(r.tensors));
    for (const gguf_import::FormatShare& f : r.formats) {
        std::printf("  %-8s %5lld tensors  %5.1f %% of the weights  %7.3f GB\n", f.format.c_str(),
                    static_cast<long long>(f.tensors),
                    r.weights > 0 ? 100.0 * static_cast<double>(f.weights) / static_cast<double>(r.weights) : 0.0,
                    static_cast<double>(f.bytes) / 1e9);
    }
    std::printf("wrote %s: %.2f GB (the base's files linked where they could be)\n", o.output.string().c_str(),
                static_cast<double>(r.output_bytes) / 1e9);
    return 0;
}

int convert_gguf(const Args& a, const hub::SourceFiles& files, const std::vector<std::string>& rest) {
    for (const char* flag :
         {"target", "quant", "group", "q8", "table", "scope", "method", "calib", "calib-tokens", "calib-sample",
          "backend", "device"}) {
        if (a.has(flag)) {
            fail("convert: --", flag, " does not apply to a GGUF file: its tensors are kept as the file stores them");
        }
    }
    if (rest.size() > 1 || rest.empty() != a.has("out")) {
        fail("usage: xpu-serve convert <file.gguf> <out-dir> [--mtp <mtp.gguf>] [--mmproj <mmproj.gguf>] [--ple ",
             "<table.gguf>], or convert --hf <org/name:QUANT> <out-dir>");
    }
    if (!files.base.empty()) return convert_image_gguf(files, rest.empty() ? a.get("out") : rest[0]);
    gguf_import::ImportOptions o;
    o.source = files.gguf;
    o.output = rest.empty() ? a.get("out") : rest[0];
    o.mtp = files.mtp;
    o.mmproj = files.mmproj;
    o.ple = files.ple;
    o.converter = std::string("xpu-serve ") + XS_VERSION;
    const gguf_import::ImportReport r = gguf_import::import_gguf(o);
    const std::string named = r.model_name.empty() ? r.architecture : r.architecture + " (" + r.model_name + ")";
    const std::string with = (o.mtp.empty() ? "" : " with the MTP head of " + o.mtp.filename().string()) +
                             (o.mmproj.empty() ? "" : " with the vision tower of " + o.mmproj.filename().string()) +
                             (o.ple.empty() ? "" : " with the n-gram table of " + o.ple.filename().string());
    std::printf("imported %s%s: %s, %lld tensors\n", o.source.filename().string().c_str(), with.c_str(),
                named.c_str(), static_cast<long long>(r.tensors));
    for (const gguf_import::FormatShare& f : r.formats) {
        std::printf("  %-8s %5lld tensors  %5.1f %% of the weights  %7.3f GB\n", f.format.c_str(),
                    static_cast<long long>(f.tensors),
                    r.weights > 0 ? 100.0 * static_cast<double>(f.weights) / static_cast<double>(r.weights) : 0.0,
                    static_cast<double>(f.bytes) / 1e9);
    }
    std::printf("wrote %s: %.2f GB\n", o.output.string().c_str(), static_cast<double>(r.output_bytes) / 1e9);
    return 0;
}

int cmd_convert(const std::vector<std::string>& argv) {
    Args a;
    a.value("out", "output directory for the pack (must not exist or be empty)")
        .value("target", "<model-dir> is a drafter checkpoint (DFlash, DSpine, an assistant) of this model or pack")
        .value("quant", "format of the matmul weights: q4 | q8 (a token embedding table is always q8)", "q4")
        .value("table", "format of the tables the model reads on the host, Qwen4's n-gram table: q8 | q4 (half the "
               "size: 21.8 to about 11 GB for Qwen4-35B-A3B; rounded to nearest at --group's columns)", "q8")
        .value("group", "columns per scale: 32 | 64 | 128 (default: 32 for q4, 64 for q8)")
        .value("q8", "comma-separated parts of weight names to keep at q8 (e.g. linear_attn,down_proj)")
        .value("scope", "which matmul weights: bandwidth (those it makes faster: decode, a policy's action expert) | all",
               "bandwidth")
        .value("method",
               "q4 quantization: gptq (each column's rounding error spread over the columns after it, layer after "
               "layer, calibrated on a backend) | awq-gptq (AWQ's activation-aware column scales first, then gptq: "
               "the closest, its input scales cost decode speed) | awq (the scales, rounded to nearest) | rtn (round "
               "to nearest, no data; q8, policies, drafters and decision models always) (default: gptq for a "
               "language model's q4)")
        .value("calib", "awq, gptq: a text file to calibrate with, the model's special tokens written in it counting "
               "as those tokens (default: built-in conversations through the model's chat template, and prose)")
        .value("calib-tokens", "awq, gptq: calibration tokens, at most (default: 8192 for awq, 65536 with gptq)")
        .value("calib-sample", "awq, gptq: tokens a calibration sample (default: 512 for awq, 2048 with gptq)")
        .value("backend", "awq, gptq: calibration backend (default: the first of this build)")
        .value("device", "awq, gptq: calibration device")
        .value("mtp",
               "a GGUF file: the model's MTP head or drafter from this file of its own (llama.cpp's draft model of "
               "it; default: the one beside the file, or its repository's, when the file has none)")
        .value("mmproj",
               "a GGUF file: the model's vision tower from this file of its own (llama.cpp's mmproj; default: the one "
               "beside the file, or its repository's, for a model whose import reads one)")
        .value("ple",
               "a GGUF file: the model's n-gram table from this file of its own, in place of the file's (llama.cpp's "
               "--ple: Qwen4's at another precision, e.g. unsloth's engram/*.gguf_file)")
        .value("base",
               "a GGUF file of an image pipeline's DiT (Qwen-Image 2.1's): the pipeline (a directory, or org/name) "
               "whose configs, VAE, processor and scheduler the pack takes (default with -hf: the base_model its "
               "repository's model card names)")
        .value("text-encoder",
               "a GGUF file of an image pipeline's DiT: its text encoder from this GGUF file (Qwen3-VL's text "
               "decoder), or org/name[:QUANT] (default: as serve finds it; else the pipeline's own)")
        .value("hf",
               "instead of <model-dir>: a Hugging Face repository, downloaded into the Hugging Face cache (org/name), "
               "or one GGUF file of it (org/name:QUANT; its MTP head too, when the repository publishes it apart)")
        .value("log-level", "debug | info | warn | error", "info")
        .flag("help", "show this help")
        .alias("-hf", "hf");
    a.parse(argv);
    if (wants_help(
            a, "convert",
            "<model-dir> --out <dir> [options]\n"
            "       xpu-serve convert <file.gguf> <out-dir> [--mtp <mtp.gguf>] [--mmproj <mmproj.gguf>] [--ple "
            "<table.gguf>]   (a GGUF file, its tensors as the file stores them: of the options, only --out, --mtp, "
            "--mmproj, --ple and --log-level apply)\n"
            "       xpu-serve convert --hf <org/name> --out <dir> [options], or --hf <org/name:QUANT> <out-dir>\n"
            "       xpu-serve convert <dit.gguf> <out-dir> --base <pipeline> [--text-encoder <text.gguf>], or --hf "
            "<org/name:QUANT> <out-dir> of a DiT's file   (an image pipeline from GGUF files)")) {
        return 0;
    }
    log::set_level(log::parse_level(a.get("log-level")));
    std::vector<std::string> rest;
    const hub::ModelSpec spec = model_spec(a, &rest);
    if (spec.path.empty() && spec.hf.empty()) fail("usage: xpu-serve convert <model-dir> --out <dir> [options]");
    const hub::SourceFiles files = hub::source_files(spec, hub::FileRole::Model, source_options());
    if (!files.gguf.empty()) return convert_gguf(a, files, rest);
    if (!rest.empty()) fail("convert: the pack of a checkpoint goes to --out <dir>");
    ConvertOptions o;
    o.source = hub::model_dir(files, source_options()).dir;
    o.target = a.get("target");
    o.output = a.get("out");
    if (o.output.empty()) fail("usage: xpu-serve convert <model-dir> --out <dir> [options]");
    const std::string& quant = a.get("quant");
    if (quant != "q4" && quant != "q8") fail("--quant must be q4 or q8, got '", quant, "'");
    o.format = quant == "q4" ? DType::Q4 : DType::Q8;
    o.group = a.get("group").empty() ? (o.format == DType::Q4 ? 32 : 64) : a.get_int("group");
    const std::string& table = a.get("table");
    if (table != "q4" && table != "q8") fail("--table must be q4 or q8, got '", table, "'");
    o.table_format = table == "q4" ? DType::Q4 : DType::Q8;
    for (std::string list = a.get("q8"); !list.empty();) {
        const size_t comma = list.find(',');
        o.q8_names.push_back(list.substr(0, comma));
        list = comma == std::string::npos ? std::string() : list.substr(comma + 1);
    }
    const std::string& scope = a.get("scope");
    if (scope != "bandwidth" && scope != "all") fail("--scope must be bandwidth or all, got '", scope, "'");
    o.scope = scope == "all" ? QuantScope::All : QuantScope::Bandwidth;
    std::string method = a.get("method");
    if (method.empty()) {  // GPTQ where it applies (a language model's q4 weights), round to nearest elsewhere
        const bool language = o.target.empty() && model_kind(o.source) == ModelKind::Language;
        method = o.format == DType::Q4 && language ? "gptq" : "rtn";
    }
    if (method != "rtn" && method != "awq" && method != "gptq" && method != "awq-gptq") {
        fail("--method must be rtn, awq, gptq or awq-gptq, got '", method, "'");
    }
    o.method = method == "awq"        ? QuantMethod::Awq
               : method == "gptq"     ? QuantMethod::Gptq
               : method == "awq-gptq" ? QuantMethod::AwqGptq
                                      : QuantMethod::Rtn;
    if (o.method == QuantMethod::Rtn) {
        for (const char* flag : {"calib", "calib-tokens", "calib-sample"}) {
            if (a.has(flag)) fail("--", flag, " calibrates --method awq or gptq; rtn reads no data");
        }
    }
    if (a.has("calib-sample")) o.calibration_sample = a.get_int("calib-sample");
    if (!a.get("calib").empty()) {
        std::ifstream in(a.get("calib"));
        if (!in) fail("cannot read --calib file '", a.get("calib"), "'");
        o.calibration_text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    o.calibration_tokens = a.has("calib-tokens") ? a.get_int("calib-tokens")
                           : gptq_rounds(o.method)               ? 65536
                                                                 : 8192;
    o.backend = a.get("backend");
    o.device = a.get("device");
    o.converter = std::string("xpu-serve ") + XS_VERSION;
    const ConvertReport r = convert_model(o);
    std::printf("wrote %s: %lld tensors q4, %lld q8, %lld kept; %.2f GB -> %.2f GB in %d shard(s)\n",
                o.output.string().c_str(), static_cast<long long>(r.q4), static_cast<long long>(r.q8),
                static_cast<long long>(r.kept), static_cast<double>(r.source_bytes) / 1e9,
                static_cast<double>(r.output_bytes) / 1e9, r.shards);
    if (r.gptq > 0) {
        std::printf("gptq: %lld q4 tensors in %.0f s, their objective %.1f%% of round to nearest's on average\n",
                    static_cast<long long>(r.gptq), r.calibration_seconds, 100.0 * r.gptq_objective);
    }
    if (r.awq > 0) {
        std::printf("awq: %lld q4 tensors, weighted error %.1f%% below round to nearest on average\n",
                    static_cast<long long>(r.awq), 100.0 * r.awq_gain);
    }
    return 0;
}

int cmd_info() {
    std::printf("xpu-serve %s\n", XS_VERSION);
    for (const auto& name : available_backends()) {
        std::printf("backend %s\n", name.c_str());
        try {
            for (const auto& d : make_backend(name)->devices()) {
                std::printf("  %-8s %s%s", d.id.c_str(), d.name.c_str(), d.integrated ? " (integrated)" : "");
                if (d.memory_bytes) std::printf(", %.1f GiB", static_cast<double>(d.memory_bytes) / (1ull << 30));
                std::printf("\n");
            }
        } catch (const std::exception& e) {
            std::printf("  unavailable: %s\n", e.what());
        }
    }
    return 0;
}

int cmd_serve(const std::vector<std::string>& argv) {
    Args a;
    add_engine_options(a);
    a.value("host", "address to bind", "127.0.0.1")
        .value("port", "port", "8080")
        .value("api-key", "require 'Authorization: Bearer <key>'")
        .value("model-id",
               "model name reported by /v1/models (default: the directory's name, a GGUF file's, or --hf's org/name)")
        .value("http-threads", "HTTP worker threads", "8")
        .value("voices-dir", "speech models: where uploaded voices are kept (default: <xpu-serve's cache>/voices)")
        .value("cameras", "policies: warm up for the first N cameras (default: all; others compile on first use)", "0");
    a.parse(argv);
    if (wants_help(a, "serve", "<model-dir> | <file.gguf> | --hf <org/name[:QUANT]> [options]")) return 0;
    log::set_level(log::parse_level(a.get("log-level")));
    const hub::ModelSource model = model_arg(a, "serve");
    const std::string dir = model.dir.string();
    ServiceOptions so = service_options(a);
    so.model_id = a.has("model-id") ? a.get("model-id") : model.name;
    server::ServerOptions opts;
    opts.host = a.get("host");
    opts.port = a.get_int("port");
    opts.api_key = a.get("api-key");
    opts.http_threads = a.get_int("http-threads");
    if (model_kind(dir) == ModelKind::Policy) {  // the policy API; /ready once warmed up
        refuse_flags(a, {"set-size"}, "a robot policy");
        refuse_split(so, "a robot policy");
        PolicyRunnerOptions ro;
        ro.backend = so.backend;
        ro.session = so.session;
        auto policy = PolicyService::create(PolicyRunner::create(dir, ro), static_cast<int>(a.get_int("cameras")));
        server::Server srv(*policy, opts);
        log::info("serving policy ", policy->spec().id, " on http://", opts.host, ":", opts.port);
        srv.run();
        return 0;
    }
    if (model_kind(dir) == ModelKind::Image) {  // the images API; /ready once warmed up
        auto images = ImageService::create(ImageRunner::create(dir, image_options(a, so)));
        server::Server srv(*images, opts);
        log::info("serving image model ", images->spec().id, " on http://", opts.host, ":", opts.port);
        srv.run();
        return 0;
    }
    if (model_kind(dir) == ModelKind::Speech) {  // the speech API; /ready once warmed up
        const std::filesystem::path voices_dir = a.has("voices-dir")
                                                     ? std::filesystem::path(a.get("voices-dir"))
                                                     : hub::SourceOptions::from_env().cache / "voices";
        auto runner = SpeechRunner::create(dir, speech_options(a, so));
        auto voices = std::make_unique<VoiceStore>(voices_dir, runner->spec().voices);
        auto speech = SpeechService::create(std::move(runner), std::move(voices));
        server::Server srv(*speech, opts);
        log::info("serving speech model ", speech->spec().id, " on http://", opts.host, ":", opts.port, " (voices in ",
                  voices_dir.string(), ")");
        srv.run();
        return 0;
    }
    if (model_kind(dir) == ModelKind::Transcription) {  // OpenAI /v1/audio/transcriptions + /v1/realtime
        refuse_flags(a, {"set-size"}, "a transcription model");
        refuse_split(so, "a transcription model");
        auto service = TranscriberService::create(dir, so.backend, so.session, so.model_id);
        server::Server srv(*service, opts);
        log::info("serving transcription model ", service->model().id, " on http://", opts.host, ":", opts.port);
        srv.run();
        return 0;
    }
    if (model_kind(dir) == ModelKind::Embedding) {  // the embeddings API
        auto embeddings = EmbeddingService::create(tok::Tokenizer::load(dir),
                                                   EmbeddingRunner::create(dir, embedding_options(a, so)));
        server::Server srv(*embeddings, opts);
        log::info("serving embedding model ", embeddings->spec().id, " on http://", opts.host, ":", opts.port);
        srv.run();
        return 0;
    }
    if (decides(a, dir)) {  // the System One API
        auto decisions = DecisionService::create(decision_runner(a, dir, decision_options(so)));
        server::Server srv(*decisions, opts);
        log::info("serving decision model ", decisions->spec().id, " on http://", opts.host, ":", opts.port);
        srv.run();
        return 0;
    }
    refuse_flags(a, {"set-size"}, "a language model");
    auto service = EngineService::create(dir, so);
    server::Server srv(*service, opts);
    log::info("serving ", service->model().id, " on http://", opts.host, ":", opts.port);
    srv.run();
    return 0;
}

SamplingParams sampling_from(const Args& a, SamplingParams p) {
    if (a.has("temperature")) p.temperature = static_cast<float>(a.get_double("temperature"));
    if (a.has("top-k")) p.top_k = a.get_int("top-k");
    if (a.has("top-p")) p.top_p = static_cast<float>(a.get_double("top-p"));
    if (a.has("seed")) p.seed = static_cast<uint64_t>(a.get_int("seed"));
    return p;
}

// Streams one assistant turn to stdout and returns the raw generated text (for the conversation history). `media`
// holds every media item of the conversation so far, in order.
// prompt_tokens: prompt_text's ids (the chat template's tokens(), which need not be encode(prompt_text)).
std::string run_turn(EngineService& service, std::string_view prompt_text, std::vector<int32_t> prompt_tokens,
                     const std::vector<MediaInput>& media, const SamplingParams& sampling, int max_tokens) {
    const std::vector<int32_t> prompt = service.expand_media(std::move(prompt_tokens), media);
    GenerateRequest req;
    req.prompt = prompt;
    req.media = media;
    req.sampling = sampling;
    req.max_new_tokens = max_tokens;
    req.stop_token_ids = service.model().stop_token_ids;
    tok::StreamDecoder decoder(service.tokenizer(), false);
    auto parser = chat::make_output_parser(service.model().dialect, chat::prompt_tail(prompt_text), /*tools=*/false);
    std::string raw;
    bool in_reasoning = false;
    auto print = [&](const chat::ParsedDelta& d) {
        if (!d.reasoning.empty()) {
            if (!in_reasoning) std::fputs("\x1b[2m", stdout);
            in_reasoning = true;
            std::fputs(d.reasoning.c_str(), stdout);
        }
        if (!d.content.empty() || !d.tool_calls.empty()) {
            if (in_reasoning) std::fputs("\x1b[0m\n", stdout);
            in_reasoning = false;
            std::fputs(d.content.c_str(), stdout);
            for (const auto& c : d.tool_calls) std::printf("\n[tool call] %s(%s)\n", c.name.c_str(), c.arguments.c_str());
        }
        std::fflush(stdout);
    };
    const GenerateResult r = service.generate(req, [&](int32_t token, const TokenLogprobs*) {
        const std::string text = decoder.push(token);
        raw += text;
        print(parser->feed(text));
        return true;
    });
    const std::string tail = decoder.flush();
    raw += tail;
    print(parser->feed(tail));
    print(parser->finish());
    if (in_reasoning) std::fputs("\x1b[0m", stdout);
    std::fputs("\n", stdout);
    std::fflush(stdout);  // the stats line goes to stderr and must come after the reply
    if (r.finish == FinishReason::Error) fail("generation failed: ", r.error);
    const GenerateStats& s = r.stats;
    std::string images;
    if (s.media_encoded > 0) {
        images = str_cat(s.media_encoded, " media ", s.media_encoded == 1 ? "item" : "items", " encoded in ",
                         static_cast<int>(s.encode_ms), " ms | ");
    }
    char spec[48] = "";
    if (s.spec_rounds > 0) std::snprintf(spec, sizeof spec, " (%.2f per verify)", s.tokens_per_round());
    std::fprintf(stderr, "[%s%d prompt tokens (%d cached), prefill %.1f tok/s | %d tokens, decode %.1f tok/s%s | %s]\n",
                 images.c_str(), s.prompt_tokens, s.cached_tokens, s.prefill_tok_per_s(), s.generated_tokens,
                 s.decode_tok_per_s(), spec, finish_reason_name(r.finish));
    return raw;
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    XS_CHECK(in.good(), "cannot read '", path, "'");
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// A System One request body from a file ("model" may be left out here).
DecisionRequest read_decision_request(const std::string& path) {
    std::ifstream in(path);
    XS_CHECK(in.good(), "cannot read '", path, "'");
    nlohmann::ordered_json body = nlohmann::ordered_json::parse(in, nullptr, false);
    XS_CHECK(body.is_object(), "'", path, "' is not a JSON object");
    if (!body.contains("model")) body["model"] = "";
    try {
        return server::parse_systemone_request(body);
    } catch (const server::SystemOneInvalid& e) {
        std::string where;
        for (const std::string& part : e.loc())
            where += (where.empty() ? "" : ".") + part;
        fail("'", path, "': ", where, ": ", e.what());
    }
}

// One request through a decision model: the answers on stdout, tokens and timings on stderr.
int run_decision(const Args& a, const std::string& dir) {
    XS_CHECK(a.has("request"), "a decision model answers a request: --request <file with {\"state\", \"questions\"}>");
    const DecisionRequest request = read_decision_request(a.get("request"));
    auto runner = decision_runner(a, dir, decision_options(service_options(a)));
    const DecisionResult r = runner->decide(request);
    std::printf("%s\n", server::systemone_response(request, r, runner->spec().id).dump(2).c_str());
    std::fflush(stdout);
    std::fprintf(stderr, "[%lld tokens in %d sequence(s), %d steps: %.1f ms (prompt %.1f, device %.1f)]\n",
                 static_cast<long long>(r.input_tokens), static_cast<int>(r.sequences.size()), r.steps,
                 r.timing.total_ms, r.timing.prompt_ms, r.timing.device_ms);
    return 0;
}

// One text through an embedding model: the embedding on stdout as a JSON array; its size, norm, tokens and time on
// stderr.
int run_embedding(const Args& a, const std::string& dir) {
    refuse_flags(a, {"image", "audio", "request", "system", "raw", "think", "max-tokens", "temperature", "top-k",
                     "top-p", "seed"},
                 "an embedding model");
    XS_CHECK(a.has("prompt"), "an embedding model embeds a text: --prompt \"...\"");
    const auto tokenizer = tok::Tokenizer::load(dir);
    const std::vector<int32_t> ids = embedding_tokens(*tokenizer, a.get("prompt"));
    auto runner = EmbeddingRunner::create(dir, embedding_options(a, service_options(a)));
    if (const auto problem = sequence_problem(runner->spec(), ids)) fail("--prompt has ", *problem);
    const EmbeddingResult r = runner->embed({ids});
    const std::vector<float>& e = r.embeddings[0];
    std::printf("%s\n", nlohmann::json(e).dump().c_str());
    std::fflush(stdout);
    double norm = 0;
    for (const float v : e)
        norm += static_cast<double>(v) * v;
    std::fprintf(stderr, "[%zu values, norm %.4f, %lld tokens, %.1f ms (device %.1f)]\n", e.size(), std::sqrt(norm),
                 static_cast<long long>(r.tokens), r.timing.total_ms, r.timing.device_ms);
    return 0;
}

// One image from --prompt (and optional --image reference(s) for editing), written to --out (PNG or JPEG).
int run_image(const Args& a, const std::string& dir) {
    refuse_flags(a, {"audio", "request", "system", "raw", "think", "max-tokens", "temperature", "top-k", "top-p"},
                 "an image model");
    XS_CHECK(a.has("prompt"), "an image model draws a prompt: --prompt \"...\"");
    auto runner = ImageRunner::create(dir, image_options(a, service_options(a)));
    if (a.has("image") && !runner->spec().supports_editing) {
        fail("--image does not apply to this text-to-image model (no editing support)");
    }
    const ImageResult r = runner->generate(image_request(a));
    const std::string out = a.get("out");
    std::string ext = std::filesystem::path(out).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
    XS_CHECK(ext == ".png" || ext == ".jpg" || ext == ".jpeg", "--out must name a .png or .jpg file, got '", out, "'");
    std::vector<uint8_t> bytes;
    if (ext == ".png") {
        bytes = image::encode_png(r.pixels, r.width, r.height, static_cast<int>(r.channels));
    } else {
        bytes = image::encode_jpeg(r.pixels, r.width, r.height, static_cast<int>(r.channels), 95);
    }
    std::ofstream f(out, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    XS_CHECK(f.good(), "could not write ", out);
    const ImageTiming& t = r.timing;
    std::fprintf(stderr, "[%s: %lldx%lld, %d steps, %.0f ms: text %.0f, prefix %.0f, steps %.0f (%.0f a step), "
                 "decoder %.0f]\n",
                 out.c_str(), static_cast<long long>(r.width), static_cast<long long>(r.height), t.steps, t.total_ms,
                 t.encode_ms, t.prefix_ms, t.denoise_ms, t.denoise_ms / t.steps, t.decode_ms);
    return 0;
}

int run_speech(const Args& a, const std::string& dir) {
    refuse_flags(a, {"image", "audio", "request", "system", "raw", "think", "max-tokens"}, "a speech model");
    XS_CHECK(a.has("prompt"), "a speech model reads a text: --prompt \"...\"");
    auto runner = SpeechRunner::create(dir, speech_options(a, service_options(a)));
    SpeechReference reference;
    const SpeechRequest r = speech_request(a, runner->spec(), reference);
    const SpeechResult res = runner->generate(r);
    const std::string out = a.has("out") ? a.get("out") : "out.wav";
    XS_CHECK(std::filesystem::path(out).extension() == ".wav", "--out must name a .wav file, got '", out, "'");
    const std::vector<uint8_t> bytes = audio::encode_wav({runner->spec().sample_rate, res.audio});
    std::ofstream f(out, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    XS_CHECK(f.good(), "could not write ", out);
    const SpeechTiming& t = res.timing;
    const double seconds = static_cast<double>(res.audio.size()) / runner->spec().sample_rate;
    std::fprintf(stderr,
                 "[%s: %.2f s of audio, %lld frames%s, %.0f ms (real-time factor %.2f): reference %.0f, prefill %.0f, "
                 "frames %.0f (%.1f a frame), codec %.0f]\n",
                 out.c_str(), seconds, static_cast<long long>(res.frames), res.truncated ? ", truncated" : "",
                 t.total_ms, t.total_ms / 1000.0 / std::max(seconds, 1e-9), t.reference_ms, t.prefill_ms,
                 t.generate_ms, t.generate_ms / std::max<int64_t>(res.frames, 1), t.codec_ms);
    return 0;
}

int run_transcription(const Args& a, const std::string& dir) {
    refuse_flags(a, {"image", "request", "system", "raw", "think"}, "a transcription model");
    XS_CHECK(a.has("audio"), "a transcription model reads an audio file: --audio clip.wav");
    const ServiceOptions so = service_options(a);
    refuse_split(so, "a transcription model");
    auto service = TranscriberService::create(dir, so.backend, so.session, so.model_id);

    std::ifstream in(a.get("audio"), std::ios::binary);
    XS_CHECK(in.good(), "could not read audio file '", a.get("audio"), "'");
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), {});

    TranscriptionRequest req;
    req.clip = audio::decode(bytes);
    req.language = a.get("language");
    req.transcript_mode = a.get("mode");
    req.sampling = sampling_from(a, service->model().default_sampling);
    if (a.has("max-tokens")) req.max_tokens = a.get_int("max-tokens");

    const std::string format = a.has("format") ? a.get("format") : "text";
    const bool want_ts = a.has("timestamps") || format == "verbose_json" || format == "srt" || format == "vtt";
    if (want_ts) {
        req.want_word_timestamps = true;
        req.want_segment_timestamps = true;
    }

    const bool stream_text = (format == "text" && !want_ts);
    const TranscriptionResult r = service->transcribe(
        req, stream_text ? TextCallback([](std::string_view delta) {
            std::fwrite(delta.data(), 1, delta.size(), stdout);
            std::fflush(stdout);
            return true;
        })
                         : TextCallback{});
    if (r.finish == FinishReason::Error) fail("transcription failed: ", r.error);
    if (stream_text) {
        std::printf("\n");
    } else if (format == "text") {
        std::printf("%s\n", r.text.c_str());
    } else if (format == "json") {
        std::printf("%s\n", server::transcription_response(r).dump(2).c_str());
    } else if (format == "verbose_json") {
        std::printf("%s\n", server::transcription_verbose_response(r, true, true).dump(2).c_str());
    } else if (format == "srt") {
        std::printf("%s", cohere_asr::format_srt(r.segments).c_str());
    } else if (format == "vtt") {
        std::printf("%s", cohere_asr::format_vtt(r.segments).c_str());
    } else {
        fail("--format must be text, json, verbose_json, srt or vtt, got '", format, "'");
    }
    const double total_ms = r.stats.encode_ms + r.stats.prefill_ms + r.stats.decode_ms + r.align_ms;
    std::fprintf(stderr,
                 "[%.2f s audio in %d piece(s): encode %.1f ms, prefill %.1f ms, decode %.1f ms (%d tok, %.1f tok/s)",
                 r.seconds, r.pieces, r.stats.encode_ms, r.stats.prefill_ms, r.stats.decode_ms,
                 r.stats.generated_tokens, r.stats.decode_tok_per_s());
    if (r.align_ms > 0.0) {
        std::fprintf(stderr, ", align %.1f ms (%zu words)", r.align_ms, r.words.size());
    }
    std::fprintf(stderr, " | total %.1f ms (RTF %.4f, %.1fx realtime)]\n", total_ms,
                 total_ms / 1000.0 / std::max(r.seconds, 1e-9), r.seconds * 1000.0 / std::max(total_ms, 1e-9));
    return 0;
}

int cmd_run(const std::vector<std::string>& argv) {
    Args a;
    add_engine_options(a);
    a.value("prompt", "one-shot prompt (default: interactive chat on stdin); an embedding model: the text to embed")
        .value("system", "system prompt")
        .value("max-tokens", "maximum new tokens per turn", "1024")
        .value("temperature", "sampling temperature (default: the model's)")
        .value("top-k", "top-k (default: the model's)")
        .value("top-p", "top-p (default: the model's)")
        .value("seed", "sampling seed; an image model: the noise's")
        .value("out", "image models: the image file to write (.png or .jpg); speech models: a .wav (out.wav)",
               "out.png")
        .value("max-frames", "speech models: the most frames of audio (2048 samples each), default the model's")
        .value("voice", "speech models: built-in voice name (e.g. af_heart, bf_emma, or comma-separated blend)")
        .value("speed", "speech models: speaking speed multiplier (default: 1.0)")
        .value("voice-audio", "speech models: a clip of the voice to clone (WAV, MP3, FLAC), with --voice-text")
        .value("voice-text", "speech models: the transcript of --voice-audio")
        .value("negative-prompt", "image models: what to steer away from (with --cfg-scale above 1)")
        .value("cfg-scale", "image models: classifier-free guidance scale (true CFG; above 1 with a negative prompt)")
        .value("size", "image models: WIDTHxHEIGHT (default: the model's)")
        .value("steps", "image models: denoising steps (default: the model's)")
        .value("image", "image file(s) for the first message, comma-separated (PNG, JPEG, BMP, GIF)")
        .value("audio", "audio file(s) for the first message or transcription (WAV, MP3, FLAC)")
        .value("language", "transcription models: ISO 639-1 language code or name (default: auto-detect)")
        .value("mode", "transcription models: transcript_mode ('verbatim' or 'clean')")
        .value("format", "transcription models: output format (text, json, verbose_json, srt, vtt)")
        .flag("timestamps", "transcription models: compute word and segment timestamps")
        .value("request",
               "decision models: a file holding a System One request ({\"state\", \"questions\"}); its "
               "answers are printed as the API returns them")
        .flag("think", "enable the model's thinking mode")
        .flag("raw", "feed --prompt to the model as is, without the chat template");
    a.parse(argv);
    if (wants_help(a, "run", "<model-dir> | <file.gguf> | --hf <org/name[:QUANT]> [options]")) return 0;
    log::set_level(log::parse_level(a.get("log-level")));
    const std::string dir = model_arg(a, "run").dir.string();
    if (model_kind(dir) == ModelKind::Embedding) return run_embedding(a, dir);
    if (model_kind(dir) == ModelKind::Image) return run_image(a, dir);
    if (model_kind(dir) == ModelKind::Speech) return run_speech(a, dir);
    if (model_kind(dir) == ModelKind::Transcription) return run_transcription(a, dir);
    if (decides(a, dir)) return run_decision(a, dir);
    refuse_flags(a, {"set-size"}, "a language model");
    auto service = EngineService::create(dir, service_options(a));
    const SamplingParams sampling = sampling_from(a, service->model().default_sampling);
    const int max_tokens = a.get_int("max-tokens");
    const nlohmann::json extra = {{"enable_thinking", a.has("think")}};

    if (a.has("raw")) {
        XS_CHECK(a.has("prompt"), "--raw needs --prompt");
        XS_CHECK(!a.has("image") && !a.has("audio"), "--image and --audio need the chat template; drop --raw");
        run_turn(*service, a.get("prompt"), service->tokenizer().encode(a.get("prompt")), {}, sampling, max_tokens);
        return 0;
    }
    nlohmann::json messages = nlohmann::json::array();
    if (a.has("system")) messages.push_back({{"role", "system"}, {"content", a.get("system")}});
    std::vector<MediaInput> media;
    // The first message's media parts: --image files, then --audio files.
    std::vector<std::pair<Modality, std::string>> pending;
    for (const auto& [flag, m] : {std::pair{"image", Modality::Image}, std::pair{"audio", Modality::Audio}}) {
        const std::string list = a.get(flag);
        for (size_t pos = 0; pos <= list.size();) {
            const size_t comma = std::min(list.find(',', pos), list.size());
            if (comma > pos) pending.emplace_back(m, list.substr(pos, comma - pos));
            pos = comma + 1;
        }
    }
    auto turn = [&](const std::string& user_text) {
        nlohmann::json content = user_text;
        if (!pending.empty()) {
            content = nlohmann::json::array();
            for (const auto& [m, path] : pending) {
                media.push_back(service->prepare_media(m, read_file(path)));
                content.push_back({{"type", modality_name(m)}});
            }
            if (!user_text.empty()) content.push_back({{"type", "text"}, {"text", user_text}});
            pending.clear();
        }
        messages.push_back({{"role", "user"}, {"content", content}});
        const std::string text = service->chat_template().render(messages, nullptr, true, extra);
        const std::vector<int32_t> ids = service->chat_template().tokens(service->tokenizer(), messages, nullptr, true,
                                                                         extra);
        const std::string reply = run_turn(*service, text, ids, media, sampling, max_tokens);
        auto parser = chat::make_output_parser(service->model().dialect, chat::prompt_tail(text), /*tools=*/false);
        chat::ParsedDelta d = parser->feed(reply);
        const chat::ParsedDelta end = parser->finish();
        messages.push_back({{"role", "assistant"}, {"content", d.content + end.content}});
    };
    if (a.has("prompt")) {
        turn(a.get("prompt"));
        return 0;
    }
    std::fprintf(stderr, "chatting with %s; empty line or Ctrl-D to quit\n", service->model().id.c_str());
    for (std::string line;;) {
        std::fputs("> ", stdout);
        std::fflush(stdout);
        if (!std::getline(std::cin, line) || line.empty()) break;
        turn(line);
    }
    return 0;
}

double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    const double at = p * static_cast<double>(v.size() - 1);
    const auto lo = static_cast<size_t>(at);
    const size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (at - static_cast<double>(lo));
}

// Latency of a robot policy: warm-up (compile, then untimed runs), then timed calls on a synthetic observation.
int bench_policy(const Args& a, const std::string& dir) {
    refuse_flags(a, {"set-size"}, "a robot policy");
    const ServiceOptions so = service_options(a);
    refuse_split(so, "a robot policy");
    PolicyRunnerOptions ro;
    ro.backend = so.backend;
    ro.session = so.session;
    auto runner = PolicyRunner::create(dir, ro);
    const PolicySpec& spec = runner->spec();
    const int n_cam = a.get_int("cameras") > 0 ? a.get_int("cameras") : static_cast<int>(spec.cameras.size());
    XS_CHECK(n_cam >= 1 && n_cam <= static_cast<int>(spec.cameras.size()), "--cameras must be 1 to ", spec.cameras.size());
    std::vector<int> cameras;
    for (int c = 0; c < n_cam; ++c) cameras.push_back(c);
    const int steps = a.get_int("steps") > 0 ? a.get_int("steps") : spec.denoise_steps;
    const Observation obs = synthetic_observation(spec, cameras, "pick up the red cup and place it on the plate");
    const double compile_ms = runner->warm_up(obs, steps, a.get_int("warmup"));
    std::vector<double> total, prepare, device;
    size_t prompt_tokens = 0;
    for (int run = 0; run < a.get_int("runs"); ++run) {
        ActOptions o;
        o.steps = steps;
        o.seed = static_cast<uint64_t>(run);
        const ActResult r = runner->act(obs, o);
        prompt_tokens = r.prompt_ids.size();
        total.push_back(r.timing.total_ms);
        prepare.push_back(r.timing.prepare_ms);
        device.push_back(r.timing.device_ms);
        if (a.has("verbose")) {
            std::printf("run %d: %.2f ms (prepare %.2f, device %.2f, finish %.2f)\n", run, r.timing.total_ms,
                        r.timing.prepare_ms, r.timing.device_ms, r.timing.finish_ms);
        }
    }
    std::printf("%s: %d camera(s) %lldx%lld, %d flow steps, prompt %zu tokens, %s %s %s, compile %.0f ms\n",
                spec.id.c_str(), n_cam, static_cast<long long>(spec.cameras[0].height),
                static_cast<long long>(spec.cameras[0].width), steps, prompt_tokens, so.backend.c_str(),
                so.session.device.empty() ? "default" : so.session.device.c_str(),
                std::string(dtype_name(so.session.precision)).c_str(), compile_ms);
    std::printf("latency over %zu runs: p50 %.2f ms, p90 %.2f, min %.2f, max %.2f | device p50 %.2f, host prepare p50 "
                "%.2f\n",
                total.size(), percentile(total, 0.5), percentile(total, 0.9), percentile(total, 0.0),
                percentile(total, 1.0), percentile(device, 0.5), percentile(prepare, 0.5));
    return 0;
}

// Latency of a decision model: timed requests after the runner's warm-up. The request is the one in --request, or
// the runtime's sample; --state-tokens swaps its state for filler text of that many tokens.
int bench_decision(const Args& a, const std::string& dir) {
    const ServiceOptions so = service_options(a);
    auto runner = decision_runner(a, dir, decision_options(so));
    DecisionRequest request = a.has("request") ? read_decision_request(a.get("request")) : sample_decision_request();
    // A text state gets a line of its own in front, different every run, so that each run reads a state the session
    // has not read; --state-tokens sizes the prompt with that line in place.
    const bool text = request.state.is_string() || a.get_int("state-tokens") > 0;
    std::string state = request.state.is_string() ? request.state.get<std::string>() : "";
    const auto with_run = [&](int run) { request.state = str_cat("Run ", run, ".\n", state); };
    if (const int want = a.get_int("state-tokens"); want > 0) {
        const auto tokens = [&] {
            with_run(0);
            return static_cast<int>(runner->tokens(request).front().size());
        };
        state.clear();
        int line = 0;
        const auto grow = [&](int lines) {
            for (int i = 0; i < lines; ++i) {
                state += str_cat("Entry ", ++line,
                                 ": the order shipped on time, the invoice matched and the customer confirmed receipt.\n");
            }
        };
        for (int have = tokens(); have < want; have = tokens()) grow(1 + (want - have) / 24);  // a line: about 20 tokens
        for (int have = tokens(); have > want && state.size() > 8; have = tokens()) {
            state.resize(state.size() - std::max<size_t>(1, static_cast<size_t>(have - want) * 3));
        }
    }
    // Each run asks twice: about a state the session has not read, then about that state again, which a model that
    // keeps a state's prefix answers from there.
    std::vector<double> fresh, again, device;
    DecisionResult last;
    for (int run = 0; run < a.get_int("runs"); ++run) {
        if (text) with_run(run);
        last = runner->decide(request);
        fresh.push_back(last.timing.total_ms);
        device.push_back(last.timing.device_ms);
        const DecisionResult repeat = runner->decide(request);
        again.push_back(repeat.timing.total_ms);
        if (a.has("verbose")) {
            std::printf("run %d: %.2f ms (prompt %.2f, device %.2f), the same state again %.2f ms\n", run,
                        last.timing.total_ms, last.timing.prompt_ms, last.timing.device_ms, repeat.timing.total_ms);
        }
    }
    size_t options = 0;
    for (const DecisionQuestion& q : request.questions)
        options += q.options.size();
    std::printf("%s: %zu question(s) with %zu options, %lld tokens in %d sequence(s), %d steps, %s %s %s\n",
                runner->spec().id.c_str(), request.questions.size(), options, static_cast<long long>(last.input_tokens),
                static_cast<int>(last.sequences.size()), last.steps, so.backend.c_str(),
                so.session.device.empty() ? "default" : so.session.device.c_str(),
                std::string(dtype_name(so.session.precision)).c_str());
    std::printf(
        "latency over %zu runs: p50 %.2f ms, p90 %.2f, min %.2f, max %.2f (device p50 %.2f) | the same state "
        "again: p50 %.2f ms\n",
        fresh.size(), percentile(fresh, 0.5), percentile(fresh, 0.9), percentile(fresh, 0.0), percentile(fresh, 1.0),
        percentile(device, 0.5), percentile(again, 0.5));
    return 0;
}

// Speed of an embedding model: the latency of one text a request at a few lengths up to the model's limit (median
// and 90th percentile after untimed runs), then the throughput of a request of --batch texts. A text of n tokens is
// filler text's tokens cut to n less the special tokens, inside them.
int bench_embedding(const Args& a, const std::string& dir) {
    refuse_flags(a, {"prompt-tokens", "gen-tokens", "prompts", "cameras", "steps", "request", "state-tokens"},
                 "an embedding model");
    const ServiceOptions so = service_options(a);
    const auto tokenizer = tok::Tokenizer::load(dir);
    auto runner = EmbeddingRunner::create(dir, embedding_options(a, so));
    const EmbeddingSpec& spec = runner->spec();
    const int runs = a.has("runs") ? a.get_int("runs") : 20;
    const int warmup = a.get_int("warmup");
    const int batch = a.get_int("batch");
    XS_CHECK(runs >= 1 && warmup >= 0 && batch >= 1, "--runs and --batch must be at least 1, --warmup at least 0");
    const auto specials = static_cast<int64_t>(tokenizer->with_special_tokens({}).size());
    std::string text;
    std::vector<int32_t> filler;
    while (static_cast<int64_t>(filler.size()) + specials < spec.max_tokens) {
        text += "Embedding models turn text into vectors, so that a search can compare a query with every document. ";
        filler = tokenizer->encode(text);
    }
    const auto sequence = [&](int64_t n) {
        return tokenizer->with_special_tokens({filler.begin(), filler.begin() + (n - specials)});
    };
    std::vector<int64_t> lengths;
    for (const int64_t n : {int64_t{16}, int64_t{128}, int64_t{512}, spec.max_tokens}) {
        if (n > specials && n <= spec.max_tokens && std::find(lengths.begin(), lengths.end(), n) == lengths.end()) {
            lengths.push_back(n);
        }
    }
    std::printf("%s (%s): %lld values, %s pooling%s, up to %lld tokens; %s %s %s\n", spec.id.c_str(), spec.arch.c_str(),
                static_cast<long long>(spec.dimension), pooling_name(spec.pooling), spec.normalize ? ", normalized" : "",
                static_cast<long long>(spec.max_tokens), so.backend.c_str(),
                so.session.device.empty() ? "default" : so.session.device.c_str(),
                std::string(dtype_name(so.session.precision)).c_str());
    std::printf("one text a request, p50 / p90 of %d runs after %d untimed:\n", runs, warmup);
    for (const int64_t n : lengths) {
        const std::vector<std::vector<int32_t>> one = {sequence(n)};
        for (int i = 0; i < warmup; ++i)
            runner->embed(one);
        std::vector<double> total, device;
        for (int i = 0; i < runs; ++i) {
            const EmbeddingResult r = runner->embed(one);
            total.push_back(r.timing.total_ms);
            device.push_back(r.timing.device_ms);
        }
        std::printf("  %6lld tokens: %8.2f / %8.2f ms (device p50 %.2f) | %.0f tokens/s\n", static_cast<long long>(n),
                    percentile(total, 0.5), percentile(total, 0.9), percentile(device, 0.5),
                    static_cast<double>(n) * 1000.0 / percentile(total, 0.5));
    }
    const int64_t n = std::min<int64_t>(128, spec.max_tokens);
    const std::vector<std::vector<int32_t>> texts(static_cast<size_t>(batch), sequence(n));
    runner->embed(texts);
    std::vector<double> total;
    for (int i = 0; i < runs; ++i)
        total.push_back(runner->embed(texts).timing.total_ms);
    const double ms = percentile(total, 0.5);
    std::printf("%d texts of %lld tokens a request: %.1f texts/s, %.0f tokens/s (p50 %.2f ms a request)\n", batch,
                static_cast<long long>(n), batch * 1000.0 / ms, static_cast<double>(batch * n) * 1000.0 / ms, ms);
    return 0;
}

// Greedy decode speed over real prompts (what speculative decoding is measured on: its acceptance depends on the text).
// `lanes` > 1 (--sequences): the prompts N at a time, cycled to at least N requests, from N threads (the engine
// decodes the requests in flight together): each request's decode speed, and the tokens of all over the run's wall
// time.
int bench_prompts(EngineService& service, const std::string& path, int n_gen, int runs, int64_t lanes,
                  const SamplingParams& sampling, int logprobs) {
    std::ifstream in(path);
    XS_CHECK(in.good(), "cannot read '", path, "'");
    std::vector<std::vector<int32_t>> prompts;
    for (std::string line; std::getline(in, line);) {
        if (line.empty()) continue;
        // A line that is a JSON string is read as one: a prompt of several lines (code) is written with its escapes.
        if (line.front() == '"') {
            const nlohmann::json s = nlohmann::json::parse(line, nullptr, /*allow_exceptions=*/false);
            XS_CHECK(s.is_string(), "'", path, "': a line that starts with a quote must be a JSON string");
            line = s.get<std::string>();
        }
        const nlohmann::json messages = nlohmann::json::array({{{"role", "user"}, {"content", line}}});
        prompts.push_back(service.chat_template().tokens(service.tokenizer(), messages, nlohmann::json::array(), true,
                                                         nlohmann::json{{"enable_thinking", false}}));
    }
    XS_CHECK(!prompts.empty(), "'", path, "' holds no prompt");
    std::vector<size_t> order(std::max(prompts.size(), static_cast<size_t>(lanes)));
    for (size_t i = 0; i < order.size(); ++i) order[i] = i % prompts.size();
    for (int run = 0; run < runs; ++run) {
        GenerateStats total;
        std::mutex mutex;
        std::string error;
        size_t next = 0;
        int generated = 0;  // every token, the first included: what the run's wall time produced
        const auto lane = [&] {
            for (;;) {
                size_t at = 0;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (next == order.size() || !error.empty()) return;
                    at = next++;
                }
                GenerateRequest req;
                req.prompt = prompts[order[at]];
                req.sampling = sampling;
                req.logprobs = logprobs;
                req.max_new_tokens = n_gen;
                req.stop_token_ids = service.model().stop_token_ids;
                const GenerateResult r = service.generate(req, {});
                std::lock_guard<std::mutex> lock(mutex);
                if (r.finish == FinishReason::Error) error = r.error;
                const GenerateStats& s = r.stats;
                total.prompt_tokens += s.prompt_tokens - s.cached_tokens;
                total.prefill_ms += s.prefill_ms;
                total.generated_tokens += s.generated_tokens - 1;  // decode speed counts the tokens after the first
                total.decode_ms += s.decode_ms;
                total.spec_rounds += s.spec_rounds;
                total.spec_drafted += s.spec_drafted;
                total.spec_accepted += s.spec_accepted;
                total.spec_draft_ms += s.spec_draft_ms;
                total.spec_verify_ms += s.spec_verify_ms;
                generated += s.generated_tokens;
            }
        };
        Timer wall;
        std::vector<std::thread> threads;
        for (int64_t k = 1; k < lanes; ++k) threads.emplace_back(lane);
        lane();
        for (std::thread& t : threads) t.join();
        if (!error.empty()) fail("generation failed: ", error);
        std::printf("run %d: %zu prompts, %d prompt tok, prefill %.1f tok/s | %d tok after the first, decode %.1f tok/s",
                    run, order.size(), total.prompt_tokens, total.prefill_tok_per_s(), total.generated_tokens,
                    total.decode_ms > 0 ? total.generated_tokens * 1000.0 / total.decode_ms : 0.0);
        if (lanes > 1) {
            std::printf(" each, %lld at a time: %.1f tok/s in all", static_cast<long long>(lanes),
                        generated * 1000.0 / wall.elapsed_ms());
        }
        if (total.spec_rounds > 0) {
            std::printf(" | %.2f tok per verify, %d of %d drafts accepted | a draft %.2f ms, a verify %.1f ms, a round %.1f ms",
                        total.tokens_per_round(), total.spec_accepted, total.spec_drafted,
                        total.spec_drafted > 0 ? total.spec_draft_ms / total.spec_drafted : 0.0,
                        total.spec_verify_ms / total.spec_rounds, total.decode_ms / total.spec_rounds);
        }
        std::printf("\n");
    }
    return 0;
}

// Speed of an image model: generations of one prompt at --size and --steps after untimed ones, each phase's median.
int bench_image(const Args& a, const std::string& dir) {
    refuse_flags(a, {"prompt-tokens", "gen-tokens", "prompts", "cameras", "request", "state-tokens", "batch"},
                 "an image model");
    const ServiceOptions so = service_options(a);
    auto runner = ImageRunner::create(dir, image_options(a, so));
    const ImageModelSpec& spec = runner->spec();
    ImageRequest r = image_request(a);
    if (r.prompt.empty()) r.prompt = "A lighthouse on a cliff at dusk, waves breaking below, oil painting";
    r = resolve_image_request(spec, r);
    const int runs = a.get_int("runs"), warmup = a.get_int("warmup");
    XS_CHECK(runs >= 1 && warmup >= 0, "--runs must be at least 1, --warmup at least 0");
    for (int i = 0; i < warmup; ++i) runner->generate(r);
    std::vector<double> total, encode, prefix, steps, decode;
    for (int run = 0; run < runs; ++run) {
        r.seed = static_cast<uint64_t>(run);
        const ImageTiming t = runner->generate(r).timing;
        total.push_back(t.total_ms);
        encode.push_back(t.encode_ms);
        prefix.push_back(t.prefix_ms);
        steps.push_back(t.denoise_ms / t.steps);
        decode.push_back(t.decode_ms);
        if (a.has("verbose")) {
            std::printf("run %d: %.0f ms (text %.0f, prefix %.0f, steps %.0f, decoder %.0f)\n", run, t.total_ms,
                        t.encode_ms, t.prefix_ms, t.denoise_ms, t.decode_ms);
        }
    }
    std::printf("%s (%s): %lldx%lld, %d steps%s, %s %s %s\n", spec.id.c_str(), spec.arch.c_str(),
                static_cast<long long>(r.width), static_cast<long long>(r.height), r.steps,
                r.guidance > 1.0f ? ", guided" : "", so.backend.c_str(),
                so.session.device.empty() ? "default" : so.session.device.c_str(),
                std::string(dtype_name(so.session.precision)).c_str());
    std::printf("p50 of %d runs after %d untimed: %.0f ms an image | text %.1f ms, prefix %.1f ms, %.1f ms a step, "
                "decoder %.1f ms\n",
                runs, warmup, percentile(total, 0.5), percentile(encode, 0.5), percentile(prefix, 0.5),
                percentile(steps, 0.5), percentile(decode, 0.5));
    return 0;
}

int bench_speech(const Args& a, const std::string& dir) {
    refuse_flags(a, {"prompt-tokens", "gen-tokens", "prompts", "cameras", "request", "state-tokens", "batch", "steps"},
                 "a speech model");
    auto runner = SpeechRunner::create(dir, speech_options(a, service_options(a)));
    SpeechReference reference;
    SpeechRequest r = speech_request(a, runner->spec(), reference);
    if (r.text.empty()) {
        r.text = "The quick brown fox jumps over the lazy dog. Speech synthesis on an Intel GPU, measured end to end.";
    }
    const int runs = a.get_int("runs"), warmup = a.get_int("warmup");
    XS_CHECK(runs >= 1 && warmup >= 0, "--runs must be at least 1, --warmup at least 0");
    // A player that starts 100 ms after the first piece arrives: the time it would wait for audio after that.
    const int rate = runner->spec().sample_rate;
    Timer clock;
    double play_end = 0, stalls = 0;
    int stall_count = 0;
    const AudioSink stream = [&](std::span<const float> piece) {
        const double now = clock.elapsed_ms();
        if (play_end == 0) play_end = now + 100;
        if (now > play_end) {
            stalls += now - play_end;
            ++stall_count;
            play_end = now;
        }
        play_end += 1000.0 * static_cast<double>(piece.size()) / rate;
        return true;
    };
    for (int i = 0; i < warmup; ++i) runner->generate(r, stream);
    std::vector<double> total, first, per_frame, rtf, prefill, codec, seconds, backbone, predictor, stall_ms, stall_n;
    for (int run = 0; run < runs; ++run) {
        clock.reset();
        play_end = 0;
        stalls = 0;
        stall_count = 0;
        const SpeechResult res = runner->generate(r, stream);
        stall_ms.push_back(stalls);
        stall_n.push_back(stall_count);
        const SpeechTiming& t = res.timing;
        const double s = static_cast<double>(res.audio.size()) / runner->spec().sample_rate;
        total.push_back(t.total_ms);
        first.push_back(t.first_audio_ms);
        per_frame.push_back(t.generate_ms / std::max<int64_t>(res.frames, 1));
        rtf.push_back(t.total_ms / 1000.0 / std::max(s, 1e-9));
        prefill.push_back(t.prefill_ms);
        codec.push_back(t.codec_ms);
        seconds.push_back(s);
        backbone.push_back(t.backbone_ms / std::max<int64_t>(res.frames, 1));
        predictor.push_back(t.predictor_ms / std::max<int64_t>(res.frames, 1));
        if (a.has("verbose")) {
            std::printf("run %d: %.2f s of audio (%lld frames) in %.0f ms, first audio %.0f ms, a player waits %d "
                        "times, %.0f ms\n",
                        run, s, static_cast<long long>(res.frames), t.total_ms, t.first_audio_ms, stall_count, stalls);
        }
    }
    const ServiceOptions so = service_options(a);
    std::printf("%s (%s): %s %s %s, streamed, seed %llu\n", runner->spec().id.c_str(), runner->spec().arch.c_str(),
                so.backend.c_str(), so.session.device.empty() ? "default" : so.session.device.c_str(),
                std::string(dtype_name(so.session.precision)).c_str(),
                static_cast<unsigned long long>(r.sampling.seed));
    std::printf("p50 of %d runs after %d untimed: %.2f s of audio in %.0f ms (real-time factor %.3f), first audio "
                "%.0f ms | prefill %.1f ms, %.2f ms a frame (backbone %.2f, code predictor %.2f), codec %.0f ms\n",
                runs, warmup, percentile(seconds, 0.5), percentile(total, 0.5), percentile(rtf, 0.5),
                percentile(first, 0.5), percentile(prefill, 0.5), percentile(per_frame, 0.5),
                percentile(backbone, 0.5), percentile(predictor, 0.5), percentile(codec, 0.5));
    std::printf("a player starting 100 ms after the first piece waits %.0f times for audio, %.0f ms in all (p50)\n",
                percentile(stall_n, 0.5), percentile(stall_ms, 0.5));
    return 0;
}

int bench_transcription(const Args& a, const std::string& dir) {
    const ServiceOptions so = service_options(a);
    refuse_split(so, "a transcription model");
    auto service = TranscriberService::create(dir, so.backend, so.session, so.model_id);

    TranscriptionRequest req;
    if (a.has("audio")) {
        std::ifstream in(a.get("audio"), std::ios::binary);
        XS_CHECK(in.good(), "could not read audio file '", a.get("audio"), "'");
        const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), {});
        req.clip = audio::decode(bytes);
    } else {
        req.clip.sample_rate = 16000;
        req.clip.samples.assign(16000 * 5, 0.0f);  // 5 s synthetic silence fallback
    }
    req.language = a.get("language");
    req.transcript_mode = a.get("mode");
    req.sampling = sampling_from(a, service->model().default_sampling);
    req.want_word_timestamps = a.has("timestamps");
    req.want_segment_timestamps = a.has("timestamps");

    const int warmup = a.get_int("warmup");
    const int runs = a.get_int("runs");
    for (int w = 0; w < warmup; ++w) (void)service->transcribe(req, {});

    std::vector<double> enc, pre, dec, align, total, rtf, tok_s;
    int gen_toks = 0;
    double audio_s = 0.0;
    std::string last_text;
    for (int run = 0; run < runs; ++run) {
        const TranscriptionResult r = service->transcribe(req, {});
        if (r.finish == FinishReason::Error) fail("transcription failed: ", r.error);
        const double tot = r.stats.encode_ms + r.stats.prefill_ms + r.stats.decode_ms + r.align_ms;
        enc.push_back(r.stats.encode_ms);
        pre.push_back(r.stats.prefill_ms);
        dec.push_back(r.stats.decode_ms);
        align.push_back(r.align_ms);
        total.push_back(tot);
        rtf.push_back(tot / 1000.0 / std::max(r.seconds, 1e-9));
        tok_s.push_back(r.stats.decode_tok_per_s());
        gen_toks = r.stats.generated_tokens;
        audio_s = r.seconds;
        last_text = r.text;
        if (a.has("verbose")) {
            std::printf("run %d: %.2f s audio -> %d tok | enc %.1f ms, dec %.1f ms (%.1f tok/s), align %.1f ms | "
                        "total %.1f ms (RTF %.4f)\n",
                        run, r.seconds, gen_toks, r.stats.encode_ms, r.stats.decode_ms, r.stats.decode_tok_per_s(),
                        r.align_ms, tot, tot / 1000.0 / std::max(r.seconds, 1e-9));
        }
    }
    std::printf("%s (%s): %s %s %s\n", service->model().id.c_str(), service->model().arch.c_str(), so.backend.c_str(),
                so.session.device.empty() ? "default" : so.session.device.c_str(),
                std::string(dtype_name(so.session.precision)).c_str());
    std::printf("p50 of %d runs after %d untimed: %.2f s audio (%d tok) in %.1f ms (RTF %.4f, %.1fx realtime) | "
                "encode %.1f ms, prefill %.1f ms, decode %.1f ms (%.1f tok/s)",
                runs, warmup, audio_s, gen_toks, percentile(total, 0.5), percentile(rtf, 0.5),
                audio_s * 1000.0 / std::max(percentile(total, 0.5), 1e-9), percentile(enc, 0.5), percentile(pre, 0.5),
                percentile(dec, 0.5), percentile(tok_s, 0.5));
    if (req.want_word_timestamps) std::printf(", align %.1f ms", percentile(align, 0.5));
    std::printf("\ntranscript: %s\n", last_text.c_str());
    return 0;
}

int cmd_bench(const std::vector<std::string>& argv) {
    Args a;
    add_engine_options(a);
    a.value("prompt-tokens", "prompt length (language models)", "512")
        .value("gen-tokens", "tokens to generate (language models)", "128")
        .value("prompts", "language models: a file of prompts, one per line (or a JSON string a line, for prompts of "
               "several lines), each a user message through the chat template (thinking off) generating up to "
               "--gen-tokens until the end of the turn; instead of --prompt-tokens")
        .value("runs", "timed runs (embedding models: per length, 20 by default)", "3")
        .value("cameras", "policies: cameras present, the first N (default: all)", "0")
        .value("steps", "policies: flow steps (default: the checkpoint's); image models: denoising steps", "0")
        .value("size", "image models: WIDTHxHEIGHT (default: the model's)")
        .value("negative-prompt", "image models: a negative prompt (with --cfg-scale above 1)")
        .value("cfg-scale", "image models: classifier-free guidance scale")
        .value("prompt", "image models: the prompt; speech models: the text (default: a short one)")
        .value("seed", "speech and language models: the sampling seed (default: the model's; a language model: "
               "a fresh one a request)")
        .value("temperature", "speech models: sampling temperature (default: the model's); language models: greedy "
               "unless given")
        .value("top-p", "speech and language models: top-p (default: the model's; a language model: off)")
        .value("top-k", "speech and language models: top-k (default: the model's; a language model: off)")
        .value("min-p", "language models: min-p (default: off)")
        .value("logprobs", "language models: each generated token's log-probability and this many of the most likely "
               "tokens' (default: none)")
        .value("max-frames", "speech models: the most frames of audio")
        .value("voice", "speech models: built-in voice name (e.g. af_heart, bf_emma, or comma-separated blend)")
        .value("speed", "speech models: speaking speed multiplier (default: 1.0)")
        .value("voice-audio", "speech models: a clip of the voice to clone, with --voice-text")
        .value("voice-text", "speech models: the transcript of --voice-audio")
        .value("audio", "transcription models: audio file to benchmark (WAV, MP3, FLAC)")
        .value("language", "transcription models: ISO 639-1 language code or name (default: auto-detect)")
        .value("mode", "transcription models: transcript_mode ('verbatim' or 'clean')")
        .flag("timestamps", "transcription models: include word/segment alignment head in timing")
        .value("warmup", "policies and embedding models: untimed runs after compiling", "3")
        .value("batch", "embedding models: texts in the request that measures throughput", "32")
        .value("request",
               "decision models: a file holding a System One request (default: a short sample of each "
               "question type)")
        .value("state-tokens",
               "decision models: replace the request's state with filler so the prompt has this many "
               "tokens",
               "0")
        .flag("verbose", "policies and decision models: print every run");
    a.parse(argv);
    if (wants_help(a, "bench", "<model-dir> | <file.gguf> | --hf <org/name[:QUANT]> [options]")) return 0;
    log::set_level(log::parse_level(a.get("log-level")));
    const std::string dir = model_arg(a, "bench").dir.string();
    if (model_kind(dir) != ModelKind::Language || decides(a, dir)) {
        refuse_flags(a, {"min-p", "logprobs"}, "a model that does not generate text");
    }
    if (model_kind(dir) == ModelKind::Policy) return bench_policy(a, dir);
    if (model_kind(dir) == ModelKind::Embedding) return bench_embedding(a, dir);
    if (model_kind(dir) == ModelKind::Image) return bench_image(a, dir);
    if (model_kind(dir) == ModelKind::Speech) return bench_speech(a, dir);
    if (model_kind(dir) == ModelKind::Transcription) return bench_transcription(a, dir);
    if (decides(a, dir)) return bench_decision(a, dir);
    refuse_flags(a, {"set-size"}, "a language model");
    auto service = EngineService::create(dir, service_options(a));
    const int n_gen = a.get_int("gen-tokens");
    // Greedy unless the flags ask for sampling, whatever the model's defaults: one build's runs compare with another's.
    SamplingParams sampling;
    sampling.temperature = 0.0f;
    sampling = sampling_from(a, sampling);
    if (a.has("min-p")) sampling.min_p = static_cast<float>(a.get_double("min-p"));
    const int logprobs = a.has("logprobs") ? a.get_int("logprobs") : -1;
    if (!a.get("prompts").empty()) {
        return bench_prompts(*service, a.get("prompts"), n_gen, a.get_int("runs"), a.get_int("sequences"), sampling,
                             logprobs);
    }
    const int n_prompt = a.get_int("prompt-tokens");
    // Doubled, not grown a sentence at a time: each check encodes the whole text.
    std::string text =
        "The quick brown fox jumps over the lazy dog while the engine measures how fast it reads and writes. ";
    while (static_cast<int>(service->tokenizer().encode(text).size()) < n_prompt + 16) text += text;
    for (int run = 0; run < a.get_int("runs"); ++run) {
        // A different first token per run, so no run reuses the previous run's KV cache.
        std::vector<int32_t> prompt = service->tokenizer().encode("Run " + std::to_string(run) + ": " + text);
        prompt.resize(static_cast<size_t>(n_prompt));
        GenerateRequest req;
        req.prompt = prompt;
        req.sampling = sampling;
        req.logprobs = logprobs;
        req.max_new_tokens = n_gen;
        const GenerateResult r = service->generate(req, {});
        if (r.finish == FinishReason::Error) fail("generation failed: ", r.error);
        std::printf("run %d: prompt %d tok, prefill %.1f ms (%.1f tok/s) | generated %d tok, decode %.1f tok/s", run,
                    r.stats.prompt_tokens, r.stats.prefill_ms, r.stats.prefill_tok_per_s(), r.stats.generated_tokens,
                    r.stats.decode_tok_per_s());
        if (r.stats.spec_rounds > 0) std::printf(" (%.2f per verify)", r.stats.tokens_per_round());
        std::printf("\n");
    }
    return 0;
}

// `perplexity`: the text in chunks of --ctx tokens, each from an empty cache, its second half scored (llama.cpp's
// llama-perplexity). --save-base writes the scored rows' log-probabilities; --kl-base reads another run's and compares.
int cmd_perplexity(const std::vector<std::string>& argv) {
    Args a;
    a.value("backend", "backend", default_backend())
        .value("device", "device, e.g. GPU, GPU.1, CPU (default: the backend's choice)")
        .value("devices", "the model's layers split across these devices, as serve's --devices")
        .value("split", "--devices: a share of the layers a device, as serve's --split")
        .value("split-layers", "--devices: the first layer of each device after the first, as serve's --split-layers")
        .value("precision", "compute precision: f16 | f32", "f16")
        .value("kv-dtype", "KV cache, as serve's --kv-dtype", "auto")
        .value("backend-opt", "backend options as key=value[,key=value]")
        .value("text", "the text to score (UTF-8; the model's special tokens written in it count as those tokens); "
               "with --kl-base the base file's chunks are scored and the text, when given, must give the same")
        .value("ctx", "tokens a chunk (its first, a bos when the tokenizer adds one, then the text's)", "2048")
        .value("chunks", "chunks at most (0: as many as the text fills)", "0")
        .value("step", "rows a run", "512")
        .value("save-base", "write the scored rows' log-probabilities to this file (f16: about vocabulary x 2 bytes "
               "a scored token)")
        .value("kl-base", "a file --save-base wrote (the checkpoint's run): compare with it")
        .value("hf",
               "instead of <model>: a Hugging Face repository (org/name), or one GGUF file of it (org/name:QUANT)")
        .value("ple",
               "a GGUF model: its n-gram table from this file of its own, in place of the model's (llama.cpp's --ple)")
        .value("log-level", "debug | info | warn | error", "info")
        .flag("help", "show this help")
        .alias("-hf", "hf");
    a.parse(argv);
    if (wants_help(a, "perplexity", "<model-dir> | <file.gguf> | --hf <org/name[:QUANT]> --text <file> [options]")) {
        return 0;
    }
    log::set_level(log::parse_level(a.get("log-level")));
    hub::ModelSpec spec;
    std::vector<std::string> pos = a.positionals();
    if (a.has("hf")) {
        spec.hf = a.get("hf");
    } else if (!pos.empty()) {
        spec.path = pos.front();
        pos.erase(pos.begin());
    }
    spec.ple = a.get("ple");
    if (!pos.empty() || (spec.path.empty() && spec.hf.empty())) {
        fail("usage: xpu-serve perplexity <model-dir | file.gguf> --text <file> [options]");
    }
    if (a.has("save-base") && a.has("kl-base")) fail("give --save-base or --kl-base, not both");
    if (!a.has("text") && !a.has("kl-base")) fail("perplexity needs --text <file> (or --kl-base <file>)");
    const std::string dir = hub::resolve_model(spec, hub::FileRole::Model, source_options()).dir.string();
    if (model_kind(dir) != ModelKind::Language) fail("perplexity scores a language model; '", dir, "' is not one");
    std::unique_ptr<eval::BaseReader> base;
    if (a.has("kl-base")) base = std::make_unique<eval::BaseReader>(a.get("kl-base"));
    if (base && (a.has("ctx") || a.has("chunks"))) fail("--ctx and --chunks come from --kl-base's file");
    std::vector<std::vector<int32_t>> chunks;
    if (a.has("text")) {
        std::ifstream in(a.get("text"), std::ios::binary);
        if (!in) fail("cannot read --text file '", a.get("text"), "'");
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto tokenizer = tok::Tokenizer::load(dir);
        const std::vector<int32_t> prefix = sequence_prefix(dir, *tokenizer);  // a bos, where sequences start with one
        const int64_t context = base ? base->context() : a.get_int("ctx");
        chunks = eval::make_chunks(tokenizer->encode(text), prefix, context,
                                   base ? static_cast<int64_t>(base->chunks().size()) : a.get_int("chunks"));
        if (base && chunks != base->chunks()) {
            fail("--text does not give the chunks of --kl-base (another text, tokenizer or --ctx)");
        }
    } else {
        chunks = base->chunks();
    }
    // The context bounds what the model builds (Qwen4 attends densely within its sparse attention's budget).
    const auto model = load_model(
        dir, LoadOptions{.vision = false, .batch = true, .max_context = static_cast<int64_t>(chunks.front().size())});
    if (model->batch_graph() == nullptr) {
        fail("perplexity needs the logits of every row: ", model->info().arch, " builds no batch graph");
    }

    SessionOptions so;
    so.device = a.get("device");
    const std::string& p = a.get("precision");
    if (p != "f16" && p != "f32") fail("--precision must be f16 or f32, got '", p, "'");
    so.precision = p == "f16" ? DType::F16 : DType::F32;
    so.kv = quant::parse_kv_formats(a.get("kv-dtype"));
    parse_backend_opts(a, so.extra);
    so.max_context = static_cast<int64_t>(chunks.front().size());
    eval::PerplexityOptions po;
    po.step = a.get_int("step");
    if (po.step < 1) fail("--step must be at least 1, got ", po.step);
    so.max_step_tokens = {po.step};
    const auto backend = make_backend(a.get("backend"));
    std::unique_ptr<Session> session;
    if (a.has("devices")) {
        if (a.has("device")) fail("give --device or --devices, not both");
        const graph::Graph* programs[] = {model->batch_graph()};
        const split::Request request = split::parse_request(a.get("devices"), a.get("split"), a.get("split-layers"));
        const split::Plan plan = split::plan(programs, {}, model->weights(), so, request, backend->devices());
        log::info("split: ", plan.describe());
        session = split::compile(*backend, programs, model->weights(), so, plan);
    } else {
        if (a.has("split") || a.has("split-layers")) {
            fail("--split and --split-layers divide the layers among --devices");
        }
        session = backend->compile(*model->batch_graph(), model->weights(), so);
    }

    std::unique_ptr<eval::BaseWriter> save;
    Timer timer;
    if (a.has("save-base")) {
        save = std::make_unique<eval::BaseWriter>(a.get("save-base"), model->info().vocab_size, chunks);
    }
    const eval::PerplexityReport r = eval::perplexity(*model, *session, chunks, po, save.get(), base.get());
    std::printf("%lld chunks of %zu tokens, %lld tokens scored, in %.1f s\n", static_cast<long long>(r.chunks),
                chunks.front().size(), static_cast<long long>(r.scored), timer.elapsed_ms() / 1000.0);
    std::printf("perplexity %.4f +- %.4f\n", r.perplexity(), r.perplexity() * r.nll_stderr);
    if (r.compared) {
        std::printf("base perplexity %.4f, ratio %.4f\n", r.base_perplexity(), r.perplexity() / r.base_perplexity());
        std::printf("KL divergence from the base: mean %.5f +- %.5f, median %.5f, 99th percentile %.4f, max %.3f\n",
                    r.kl.mean, r.kl.stderr_mean, r.kl.median, r.kl.p99, r.kl.max);
        std::printf("same top token %.2f %%, RMS change of the next token's probability %.2f %%\n",
                    100.0 * r.same_top, 100.0 * r.rms_delta_p);
    }
    return 0;
}

}  // namespace
}  // namespace xs::cli

int main(int argc, char** argv) {
    using namespace xs::cli;
    std::vector<std::string> args(argv + 1, argv + argc);
    if (args.empty() || args[0] == "--help" || args[0] == "-h" || args[0] == "help") {
        std::fputs(kUsage, stdout);
        return args.empty() ? 1 : 0;
    }
    const std::string command = args[0];
    args.erase(args.begin());
    try {
        if (command == "serve") return cmd_serve(args);
        if (command == "run") return cmd_run(args);
        if (command == "bench") return cmd_bench(args);
        if (command == "convert") return cmd_convert(args);
        if (command == "perplexity") return cmd_perplexity(args);
        if (command == "info") return cmd_info();
        if (command == "--version" || command == "version") {
            std::printf("xpu-serve %s\n", XS_VERSION);
            return 0;
        }
        std::fprintf(stderr, "unknown command '%s'\n\n%s", command.c_str(), kUsage);
        return 1;
    } catch (const std::exception& e) {
        xs::log::error(e.what());
        return 1;
    }
}
