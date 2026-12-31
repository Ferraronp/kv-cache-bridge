#include "llama.h"
#include "ggml-backend.h"
#include "kv_cuda.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

extern "C" bool llama_state_seq_external(
    llama_context *, llama_seq_id, const uint8_t *, size_t, size_t,
    int (*)(void *, void *, size_t, size_t), void *);

using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void require(bool ok, const char * detail) {
    if (!ok) throw std::runtime_error(detail);
}
void cuda_check(int result) { require(result == 0, kv_error()); }

#ifdef KV_EXPERIMENTS
constexpr uint32_t max_prompt = 32768;
#else
constexpr uint32_t max_prompt = 4096;
#endif
constexpr uint32_t swa_window = 512;
constexpr uint32_t kv_sections = 48;
constexpr uint32_t max_slot_bytes = 16384 * max_prompt + 40960 * swa_window;
constexpr uint32_t max_metadata_bytes = 2 * (24 + 7 * sizeof(uint32_t)) + 12 * (max_prompt + swa_window) + 12 * kv_sections;

struct Placement {
    uint32_t source_offset;
    uint32_t source_bytes;
    uint32_t target_bytes;
    uint32_t dtype;

    size_t block_bytes() const {
        switch (dtype) {
        case GGML_TYPE_F16: return 2;
#ifdef KV_RESIDENT
        case GGML_TYPE_F8_E4M3: return 1;
#endif
        case GGML_TYPE_Q8_0: return 34;
        case GGML_TYPE_Q4_0: return 18;
        default: throw std::runtime_error("Unknown A-to-KV placement type");
        }
    }

    size_t block_values() const { return ggml_blck_size(static_cast<ggml_type>(dtype)); }
};
static_assert(sizeof(Placement) == 16);

struct Input {
    std::vector<llama_token> prompt;
    llama_token seed;
    std::vector<uint8_t> metadata;
    std::vector<llama_token> forced;
    std::array<Placement, kv_sections> placements{};
    uint64_t arena_offset;
    size_t source_bytes;
    size_t target_bytes;
    llama_pos swa_first;

    explicit Input(const std::filesystem::path & path) {
        std::ifstream file(path, std::ios::binary);
        std::array<char, 4> magic{};
        std::array<uint32_t, 8> fields{};
        file.read(magic.data(), magic.size());
        file.read(reinterpret_cast<char *>(fields.data()), sizeof(fields));
        file.read(reinterpret_cast<char *>(&arena_offset), sizeof(arena_offset));
        require(file.good() && std::memcmp(magic.data(), "KVC3", 4) == 0, "Invalid placement control header");
        const auto [n, first, n_meta, n_dst, n_forced, n_src, sections, first_swa] = fields;
        require(n >= 2 && n <= max_prompt && first < 262144 && n_forced <= 128 &&
                n_meta > 0 && n_meta <= max_metadata_bytes && n_dst > 0 && n_dst <= n_src &&
                n_src <= max_slot_bytes && sections == kv_sections &&
                first_swa == n - std::min(n, swa_window), "Invalid placement sizes or positions");
        const auto expected_src = 16384 * n + 40960 * std::min(n, swa_window);
        require(n_src == expected_src, "Unexpected FP16 source slot size");
        prompt.resize(n);
        seed = static_cast<llama_token>(first);
        metadata.resize(n_meta);
        forced.resize(n_forced);
        source_bytes = n_src;
        target_bytes = n_dst;
        swa_first = first_swa;
        file.read(reinterpret_cast<char *>(prompt.data()), prompt.size() * sizeof(llama_token));
        file.read(reinterpret_cast<char *>(metadata.data()), metadata.size());
        file.read(reinterpret_cast<char *>(placements.data()), sizeof(placements));
        if (!forced.empty()) file.read(reinterpret_cast<char *>(forced.data()), forced.size() * sizeof(llama_token));
        require(file.good() && file.peek() == EOF, "Truncated or oversized placement control");

        auto sorted = placements;
        std::sort(sorted.begin(), sorted.end(), [](const auto & a, const auto & b) {
            return a.source_offset < b.source_offset;
        });
        size_t used_src = 0, used_dst = 0;
        for (const auto & p : sorted) {
            const size_t block = p.block_bytes();
            require(p.source_offset == used_src && p.target_bytes > 0 && p.target_bytes % block == 0 &&
                    p.target_bytes / block * p.block_values() * 2 == p.source_bytes &&
                    p.source_bytes <= source_bytes - used_src && p.target_bytes <= target_bytes - used_dst,
                    "Invalid or overlapping direct placement span");
            used_src += p.source_bytes;
            used_dst += p.target_bytes;
        }
        require(used_src == source_bytes && used_dst == target_bytes, "Incomplete placement coverage");
    }
};

#ifdef KV_RESIDENT
#include "kv_live.h"
#endif

struct Mapping {
    void * ptr{};
    explicit Mapping(const char * path) {
        std::ifstream file(path, std::ios::binary);
        std::array<unsigned char, 64> handle{};
        file.read(reinterpret_cast<char *>(handle.data()), handle.size());
        require(file.good() && file.peek() == EOF, "Invalid CUDA IPC handle file");
        cuda_check(kv_open(handle.data(), &ptr));
    }
    ~Mapping() { kv_close(ptr); }
};

struct DirectPlacement {
    void * phase{};
    const uint8_t * source;
    const Input & input;
    const char * range;
    size_t section = 0;
    size_t section_used = 0;
    size_t written = 0;
    size_t copies = 0;
    size_t kernels = 0;

    static int run(void * user, void * dst, size_t offset, size_t count) {
        auto & op = *static_cast<DirectPlacement *>(user);
        if (offset != op.written || !count || op.section >= op.input.placements.size()) return 1;
        const auto & span = op.input.placements[op.section];
        const size_t block = span.block_bytes();
        const size_t values = span.block_values();
        if (count > span.target_bytes - op.section_used || count % block) return 1;
        if (!op.phase && kv_begin(op.range, &op.phase)) return 1;
        const uint8_t * src = op.source + span.source_offset + (op.section_used / block * values * 2);
        int rc = 0;
        if (span.dtype == GGML_TYPE_F16) {
            rc = kv_copy(op.phase, dst, src, count);
            ++op.copies;
        } else {
            rc = kv_quant(op.phase, dst, src, (count / block) * values, span.dtype);
            ++op.kernels;
        }
        op.written += count;
        op.section_used += count;
        if (op.section_used == span.target_bytes) {
            ++op.section;
            op.section_used = 0;
        }
        return rc;
    }
};

struct Batch {
    llama_batch value;
    explicit Batch(int capacity) : value(llama_batch_init(capacity, 0, 1)) {}
    ~Batch() { llama_batch_free(value); }

    void eval(llama_context * ctx, const llama_token * tokens, int count, llama_pos start, bool want_logits = true) {
        value.n_tokens = count;
        for (int i = 0; i < count; ++i) {
            value.token[i] = tokens[i];
            value.pos[i] = start + i;
            value.n_seq_id[i] = 1;
            value.seq_id[i][0] = 0;
            value.logits[i] = want_logits && i == count - 1;
        }
        require(llama_decode(ctx, value) == 0, "llama_decode failed");
        llama_synchronize(ctx);
    }
};

using Path = std::filesystem::path;

void load_backends() {
    const char * path = std::getenv("LLAMA_KV_BACKEND_DIR");
    require(path && *path, "LLAMA_KV_BACKEND_DIR is missing");
    ggml_backend_load_all_from_path(path);
    llama_backend_init();
}

ggml_type cache_type(const std::string & name) {
    if (name == "f16") return GGML_TYPE_F16;
#ifdef KV_RESIDENT
    if (name == "f8_e4m3") return GGML_TYPE_F8_E4M3;
#endif
    if (name == "q8_0") return GGML_TYPE_Q8_0;
    if (name == "q4_0") return GGML_TYPE_Q4_0;
    throw std::runtime_error("Unknown cache type " + name);
}

void check_flash(ggml_backend_dev_t device, ggml_type k, ggml_type v) {
    auto backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>(
        ggml_backend_dev_init(device, nullptr), ggml_backend_free);
    require(backend != nullptr, "Could not initialize CUDA for Flash Attention probe");
    for (int d : {256, 512}) {
        for (int queries : {1, 8}) {
            const ggml_init_params params{ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
            auto probe = std::unique_ptr<ggml_context, decltype(&ggml_free)>(ggml_init(params), ggml_free);
            require(probe != nullptr, "Could not allocate Flash Attention graph metadata");
            auto * q = ggml_new_tensor_4d(probe.get(), GGML_TYPE_F32, d, queries, 8, 1);
            auto * key = ggml_new_tensor_4d(probe.get(), k, d, 256, 2, 1);
            auto * val = ggml_new_tensor_4d(probe.get(), v, d, 256, 2, 1);
            auto * mask = ggml_new_tensor_4d(probe.get(), GGML_TYPE_F16, 256, queries, 1, 1);
            auto * attn = ggml_flash_attn_ext(probe.get(), q, key, val, mask, 1.0f / std::sqrt(d), 0.0f, 0.0f);
            require(ggml_backend_dev_supports_op(device, attn), "CUDA backend rejected this K/V Flash Attention shape");
            auto * graph = ggml_new_graph(probe.get());
            ggml_build_forward_expand(graph, attn);
            auto buf = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>(
                ggml_backend_alloc_ctx_tensors(probe.get(), backend.get()), ggml_backend_buffer_free);
            require(buf != nullptr, "Could not allocate Flash Attention device tensors");
            ggml_backend_buffer_clear(buf.get(), 0);
            require(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS, "CUDA Flash Attention probe failed");
            std::vector<float> output(ggml_nelements(attn));
            ggml_backend_tensor_get(attn, output.data(), 0, output.size() * sizeof(float));
            require(std::all_of(output.begin(), output.end(), [](float x) { return x == 0.0f; }),
                    "CUDA Flash Attention probe produced unexpected output");
        }
    }
}

std::vector<llama_token> read_token_file(const Path & path, uint32_t limit) {
    std::ifstream file(path, std::ios::binary);
    uint32_t count = 0;
    file.read(reinterpret_cast<char *>(&count), sizeof(count));
    require(file.good() && count > 0 && count <= limit, "Invalid token file count");
    std::vector<llama_token> ids(count);
    file.read(reinterpret_cast<char *>(ids.data()), count * sizeof(llama_token));
    require(file.good() && file.peek() == EOF, "Invalid token file");
    return ids;
}

const float * logits_at_last(llama_context * ctx) {
    const float * logits = llama_get_logits_ith(ctx, -1);
    require(logits != nullptr, "llama.cpp did not return logits");
    return logits;
}

void valid_token(const llama_vocab * vocab, llama_token id) {
    require(id >= 0 && id < llama_vocab_n_tokens(vocab), "Token ID out of GGUF vocabulary");
}

llama_token greedy(const llama_vocab * vocab, const float * logits, bool & suppressed) {
    float best = -std::numeric_limits<float>::infinity();
    float best_eog = best;
    llama_token result = -1;
    const auto size = llama_vocab_n_tokens(vocab);
    for (llama_token id = 0; id < size; ++id) {
        const float logit = logits[id];
        if (!std::isfinite(logit) || logit <= best) continue;
        if (llama_vocab_is_eog(vocab, id)) {
            best_eog = std::max(best_eog, logit);
        } else {
            best = logit;
            result = id;
        }
    }
    require(result >= 0, "No finite non-EOG logit in llama.cpp output");
    suppressed = best_eog > best;
    return result;
}

double warmup(llama_context * ctx, const llama_vocab * vocab, const Path & path, int steps, uint32_t seed) {
    auto ids = read_token_file(path, 512);
    for (auto id : ids) valid_token(vocab, id);
    Batch batch(static_cast<int>(ids.size()));
    const auto start = Clock::now();
    batch.eval(ctx, ids.data(), ids.size(), 0);
    auto prep = llama_sampler_chain_default_params();
    auto chain = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>(
        llama_sampler_chain_init(prep), llama_sampler_free);
    llama_sampler_chain_add(chain.get(), llama_sampler_init_top_k(32));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_dist(seed));
    std::vector<llama_token> generated;
    for (int i = 0; i < steps; ++i) {
        llama_token id = llama_sampler_sample(chain.get(), ctx, -1);
        if (llama_vocab_is_eog(vocab, id)) {
            bool suppressed;
            id = greedy(vocab, logits_at_last(ctx), suppressed);
        }
        // The conventional sampler is seeded. Keep the loop at the requested length.
        generated.push_back(id);
        batch.eval(ctx, &id, 1, ids.size() + i);
    }
    const double elapsed = ms(start);
    std::ofstream out(path.parent_path() / "warm_generated.json");
    out << '[';
    for (size_t i = 0; i < generated.size(); ++i) {
        if (i) out << ',';
        out << generated[i];
    }
    out << "]\n";
    out.flush();
    require(out.good(), "Could not write warmup output token IDs");
    return elapsed;
}

void decode_request(llama_context * ctx, const llama_vocab * vocab, const Mapping * mapping,
                    const Path & dir, int context, int steps, size_t arena_bytes,
                    const std::string & command, bool first_reply = false) {
    const bool native_diagnostic = command == "NATIVE_DIAG_INTERNAL";
    const bool diagnostic = command == "DIAG" || native_diagnostic;
    const bool dump = command == "DUMP";
    const Input input(dir / "request.bin");
    const auto n = static_cast<int>(input.prompt.size());
    require(n + steps <= context, "Configured context is too short for the prompt plus continuation");
    require(input.forced.empty() || (diagnostic && input.forced.size() == static_cast<size_t>(steps)),
            "Unexpected forced token count");
    for (auto id : input.prompt) valid_token(vocab, id);
    for (auto id : input.forced) valid_token(vocab, id);
    valid_token(vocab, input.seed);

    const auto placement_start = Clock::now();
    float gpu_ms = 0;
    size_t copies = 0, kernels = 0;
    if (mapping) {
        require(input.arena_offset <= arena_bytes && input.source_bytes <= arena_bytes - input.arena_offset,
                "FP16 source slot exceeds the CUDA IPC allocation");
        const auto * src = static_cast<const uint8_t *>(mapping->ptr) + input.arena_offset;
        const char * range = dump ? "kv_archive_place" : diagnostic ? "kv_diag_place" : "kv_llama_place";
        DirectPlacement placement{nullptr, src, input, range};
        const bool restored = llama_state_seq_external(ctx, 0, input.metadata.data(), input.metadata.size(),
                                                        input.target_bytes, DirectPlacement::run, &placement);
        if (placement.phase) cuda_check(kv_end(placement.phase, &gpu_ms));
        require(restored && placement.written == input.target_bytes && placement.section == kv_sections,
                "Direct placement into the live llama.cpp KV tensors failed");
        copies = placement.copies;
        kernels = placement.kernels;
    }
    auto mem = llama_get_memory(ctx);
    const auto first_pos = llama_memory_seq_pos_min(mem, 0);
    require((native_diagnostic ? first_pos >= 0 && first_pos <= input.swa_first : first_pos == input.swa_first) &&
            llama_memory_seq_pos_max(mem, 0) == n - 1,
            "Restored SWA position range disagrees with the prompt");
    const double placement_ms = ms(placement_start);

    if (dump) {
        // llama-server b11896 uses this wrapper for the saved prompt token list.
        std::vector<llama_token> tokens{-1, 1, n};
        tokens.insert(tokens.end(), input.prompt.begin(), input.prompt.end());
        tokens.push_back(0);
        const auto path = dir / "snapshot.bin";
        require(llama_state_seq_save_file(ctx, path.c_str(), 0, tokens.data(), tokens.size()) > 0,
                "Could not archive the imported live cache");
        return;
    }

    std::ofstream raw;
    const int vocab_size = llama_vocab_n_tokens(vocab);
    if (diagnostic) {
        raw.open(dir / "logits.f32", std::ios::binary | std::ios::trunc);
        require(raw.good(), "Cannot write full logits");
    }
    Batch batch(1);
    llama_token token = input.seed;
    std::vector<llama_token> generated;
    std::vector<int> eog_steps;
    generated.reserve(steps);
    double first_ms = 0;
    const auto start = Clock::now();
    for (int i = 0; i < steps; ++i) {
        batch.eval(ctx, &token, 1, n + i);
        const float * logits = logits_at_last(ctx);
        bool suppressed;
        llama_token prediction = greedy(vocab, logits, suppressed);
        if (i == 0) {
            first_ms = ms(start);
            if (first_reply) std::cout << "FIRST_LLAMA " << prediction << std::endl;
        }
        generated.push_back(prediction);
        if (suppressed) eog_steps.push_back(i);
        token = input.forced.empty() ? prediction : input.forced[i];
        if (diagnostic) raw.write(reinterpret_cast<const char *>(logits), vocab_size * sizeof(float));
    }
    const double elapsed = ms(start);
    if (first_reply) std::cout << "GENERATED" << std::endl;
    if (diagnostic) {
        raw.flush();
        require(raw.good(), "Writing full logits failed");
    }
    require(llama_memory_seq_pos_max(mem, 0) == n + steps - 1, "Decode positions did not advance");
    std::ofstream out(dir / "report.json");
    out << std::setprecision(9)
        << "{\"placement_wall_ms\":" << placement_ms
        << ",\"placement_cuda_event_ms\":" << gpu_ms
        << ",\"source_kv_bytes\":" << input.source_bytes
        << ",\"placement_payload_bytes\":" << input.target_bytes
        << ",\"placement_copy_count\":" << copies
        << ",\"placement_quant_kernels\":" << kernels
        << ",\"quant_gpu_ms\":" << (kernels ? gpu_ms : 0.0f)
        << ",\"swa_first_position\":" << input.swa_first
        << ",\"prompt_tokens_reused\":" << n
        << ",\"prompt_tokens_recomputed\":0"
        << ",\"seed_trt_token\":" << input.seed
        << ",\"decode_wall_ms\":" << elapsed
        << ",\"first_llama_token_ms\":" << first_ms
        << ",\"decode_tokens_per_s\":" << 1000 * generated.size() / elapsed
        << ",\"vocab_size\":" << vocab_size
        << ",\"eog_steps\":[";
    for (size_t i = 0; i < eog_steps.size(); ++i) {
        if (i) out << ',';
        out << eog_steps[i];
    }
    out << "],\"llama_output_tokens\":[";
    for (size_t i = 0; i < generated.size(); ++i) {
        if (i) out << ',';
        out << generated[i];
    }
    out << "]}\n";
    out.flush();
    require(out.good(), "Writing llama.cpp report failed");
}

#ifdef KV_EXPERIMENTS
#include "llama_experiments.inc"
#include "llama_batch.inc"
#include "llama_stream.inc"
#endif

int main(int argc, char ** argv) try {
    load_backends();
    if (argc == 2 && std::string(argv[1]) == "--check-libraries") {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i)
            std::cout << ggml_backend_dev_name(ggml_backend_dev_get(i)) << '\n';
        require(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) != nullptr, "CPU backend unavailable");
        return 0;
    }
    auto device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    require(device != nullptr, "Official CUDA backend did not register a GPU");
    if (argc == 4 && std::string(argv[1]) == "--check-flash") {
        check_flash(device, cache_type(argv[2]), cache_type(argv[3]));
        std::cout << "FLASH_OK\n";
        return 0;
    }
    require(argc == 13
#ifdef KV_EXPERIMENTS
            || argc == 14 || argc == 18
#endif
            , "Usage: kv_llama MODEL CONTROL_DIR IPC_A UUID CTX K V STEPS WARM_STEPS SEED ARENA_BYTES CUBIN [BATCH [LIVE_TOKENS STEP_TOKENS HEADROOM_MIB HYBRID]]");
    const Path dir(argv[2]);
    const int context = std::stoi(argv[5]);
    const int steps = std::stoi(argv[8]);
    const int warm_steps = std::stoi(argv[9]);
    const uint32_t seed = std::stoul(argv[10]);
    const size_t arena_bytes = std::stoull(argv[11]);
    const bool continuous = argc == 18;
    const bool stream_hybrid = continuous && std::strcmp(argv[17], "1") == 0;
    const bool batch_mode = argc == 14 || continuous;
    int max_batch = batch_mode ? std::stoi(argv[13]) : 1;
    require(max_batch > 0 && max_batch <= (continuous ? 64 : 8) && (!batch_mode || (std::strcmp(argv[3], "-") == 0 && steps >= 2)),
            "Invalid resident batch configuration");
    require(steps > 0 && steps <= 128 && warm_steps > 0, "Invalid generation length");
    cuda_check(kv_init());
    std::array<char, 33> identity{};
    cuda_check(kv_uuid(identity.data()));
    require(identity.data() == std::string(argv[4]), "llama.cpp opened a different GPU");

    const auto load_start = Clock::now();
    auto params = llama_model_default_params();
    params.n_gpu_layers = -1;
    params.split_mode = LLAMA_SPLIT_MODE_NONE;
    auto model = std::unique_ptr<llama_model, decltype(&llama_model_free)>(
        llama_model_load_from_file(argv[1], params), llama_model_free);
    require(model != nullptr, "Could not load base GGUF");
#ifdef KV_EXPERIMENTS
    require(context <= llama_model_n_ctx_train(model.get()), "Context exceeds the GGUF training context");
#endif
    const auto * vocab = llama_model_get_vocab(model.get());

    auto cp = llama_context_default_params();
    cp.n_ctx = context * max_batch;
    cp.n_batch = batch_mode ? 512 * max_batch : context;
    cp.n_ubatch = 128;
    cp.n_seq_max = max_batch;
    if (batch_mode) cp.kv_unified = false;
    if (continuous) {
        const auto requested = std::stoul(argv[14]);
        const auto step_budget = std::stoul(argv[15]);
        const auto reserve_mib = std::stoul(argv[16]);
        require(step_budget >= unsigned(max_batch) && step_budget <= 16384 && reserve_mib <= 16384,
                "Invalid continuous capacity or scratch reserve");
        size_t free_bytes = 0, total_bytes = 0;
        ggml_backend_dev_memory(device, &free_bytes, &total_bytes);
        const size_t reserve = reserve_mib << 20;
        const size_t available = free_bytes > reserve ? free_bytes - reserve : 0;
        if (stream_hybrid) {
            // Each slot has independent pages until IPC finishes. With a
            // unified cache another sequence may reclaim an expired SWA row
            // from a receive plan that has yet to be written by TRT.
            const size_t local_cells = std::min<size_t>(context, ((512 + cp.n_ubatch + 255) / 256) * 256);
            const size_t slot_bytes = size_t(context) * 16384 + local_cells * 40960;
            max_batch = std::min<size_t>(max_batch, available / slot_bytes);
            cp.n_seq_max = max_batch;
            cp.n_ctx = context * max_batch;
            cp.kv_unified = false;
        } else {
            const size_t local_cells = ((512 * max_batch + cp.n_ubatch + 255) / 256) * 256;
            const size_t local_bytes = local_cells * 40960;
            const size_t cells = available > local_bytes ? (available - local_bytes) / 16384 : 0;
            const size_t limit = requested ? std::min<size_t>((requested + 255) / 256 * 256, cells) : cells;
            cp.n_ctx = std::min<size_t>(size_t(context) * max_batch, limit) / 256 * 256;
            cp.kv_unified = true;
        }
        require(cp.n_ctx >= unsigned(context), "Continuous context cannot fit one full request with the reserved VRAM");
        cp.n_batch = std::min<unsigned>(step_budget, cp.n_ctx);
    }
    cp.type_k = cache_type(argv[6]);
    cp.type_v = cache_type(argv[7]);
    cp.swa_full = !continuous;
    cp.offload_kqv = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto ctx = std::unique_ptr<llama_context, decltype(&llama_free)>(
        llama_init_from_model(model.get(), cp), llama_free);
    require(ctx != nullptr, "Could not initialize llama.cpp context");
    if (batch_mode) require(llama_n_ctx_seq(ctx.get()) >= static_cast<uint32_t>(context), "Batch context too small");
    llama_synchronize(ctx.get());
    std::unique_ptr<Mapping> mapping;
#ifdef KV_RESIDENT
    const bool resident = std::strcmp(argv[3], "-") == 0;
    std::unique_ptr<Input> pending;
#ifdef KV_EXPERIMENTS
    BatchInputs batch_pending;
#endif
#else
    const bool resident = false;
#endif
    if (!resident) {
        mapping = std::make_unique<Mapping>(argv[3]);
        if (cp.type_k != GGML_TYPE_F16 || cp.type_v != GGML_TYPE_F16) cuda_check(kv_load_quant(argv[12]));
    }
    const double load_ms = ms(load_start);

#ifdef KV_EXPERIMENTS
    std::unique_ptr<StreamBatch> stream;
    if (continuous) {
        require(llama_model_n_layer(model.get()) == 42 && cp.type_k == GGML_TYPE_F16 && cp.type_v == GGML_TYPE_F16,
                "Continuous runner expects Gemma4 E4B FP16 KV");
        stream = std::make_unique<StreamBatch>(ctx.get(), vocab, max_batch, llama_n_batch(ctx.get()), context, stream_hybrid);
    }
#endif
    // Only a private stream per sequence permits simultaneous IPC placement
    // and decode. Advertise this explicitly to the continuous controller.
    std::cout << "READY " << load_ms;
    if (continuous) {
        std::cout << ' ' << llama_n_ctx(ctx.get()) << ' ' << llama_n_batch(ctx.get()) << ' ' << max_batch;
        if (stream_hybrid && !cp.kv_unified && llama_n_ctx_seq(ctx.get()) * max_batch == llama_n_ctx(ctx.get())) {
            std::cout << " private-streams";
        }
    }
    std::cout << std::endl;
    std::string cmd;
    while (std::getline(std::cin, cmd)) {
        if (cmd == "QUIT") return 0;
#ifdef KV_EXPERIMENTS
        if (stream && cmd.rfind("CONT_", 0) == 0) {
            std::istringstream input(cmd);
            std::string operation;
            int slot, count, suffix;
            input >> operation;
            if (operation == "CONT_ADD") {
                require(bool(input >> slot >> count >> suffix), "Missing continuous request controls");
                stream->add(dir, slot, count, suffix);
                std::cout << "CONT_ADDED" << std::endl;
            } else if (operation == "CONT_ACTIVATE") {
                require(bool(input >> slot), "Missing continuous activation slot");
                stream->activate(slot);
                std::cout << "CONT_ACTIVE" << std::endl;
            } else if (operation == "CONT_STEP") {
                stream->step();
            } else {
                throw std::runtime_error("Unknown continuous runner command");
            }
            continue;
        }
#endif
        if (cmd == "WARM") {
            const double elapsed = warmup(ctx.get(), vocab, dir / "warm.ids", warm_steps, seed);
            std::cout << "WARM " << elapsed << std::endl;
        } else if (cmd == "CLEAR") {
#ifdef KV_RESIDENT
            pending.reset();
#ifdef KV_EXPERIMENTS
            batch_pending.clear();
#endif
#endif
            const auto start = Clock::now();
            llama_synchronize(ctx.get());
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            llama_synchronize(ctx.get());
            require(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == -1, "KV clear left occupied positions");
            std::cout << "CLEAR " << ms(start) << std::endl;
#ifdef KV_RESIDENT
        } else if (cmd == "PLAN") {
            require(resident && !pending, "Receive slot already prepared");
            const auto begin = Clock::now();
            pending = std::make_unique<Input>(dir / "request.bin");
            require(pending->prompt.size() + steps <= static_cast<size_t>(context), "Prompt exceeds context");
            llama_synchronize(ctx.get());
            ReceivePlan plan(dir / "receive.bin");
            require(llama_state_seq_external(ctx.get(), 0, pending->metadata.data(), pending->metadata.size(),
                        pending->target_bytes, ReceivePlan::export_slot, &plan) && plan.written == pending->target_bytes,
                    "Failed to expose llama.cpp's working KV allocation");
            plan.file.close();
            require(plan.file.good(), "Could not write receive metadata");
            std::cout << "PLANNED " << ms(begin) << std::endl;
#ifdef KV_EXPERIMENTS
        } else if (cmd == "BATCH_PLAN") {
            require(batch_mode && batch_pending.empty() && !pending, "Batch receive slots already prepared");
            batch_pending = batch_inputs(dir, max_batch, context, steps);
            const double elapsed = plan_batch(ctx.get(), dir, batch_pending);
            std::cout << "BATCH_PLANNED " << elapsed << std::endl;
        } else if (cmd == "BATCH_NATIVE" || cmd == "BATCH_DECODE"
                || cmd == "BATCH_DECODE_PREFIX" || cmd == "BATCH_CHECK_PREFIX") {
            require(batch_mode && !pending, "Batch runner configuration was not selected");
            const bool prefix = cmd == "BATCH_DECODE_PREFIX" || cmd == "BATCH_CHECK_PREFIX";
            const bool hybrid = cmd != "BATCH_NATIVE";
            auto ready = batch_inputs(dir, max_batch, context, steps + int(prefix));
            require(hybrid ? batch_pending.size() == ready.size() : batch_pending.empty(),
                    "Batch plan and decode sizes differ");
            if (hybrid) {
                for (size_t i = 0; i < ready.size(); ++i) {
                    require(ready[i].prompt == batch_pending[i].prompt &&
                            ready[i].metadata == batch_pending[i].metadata &&
                            ready[i].target_bytes == batch_pending[i].target_bytes, "Batch receive slot changed");
                }
            }
            batch_pending.clear();
            const auto suffix = prefix ? read_token_file(dir / "last-prompt.ids", max_batch) : std::vector<llama_token>{};
            require(!prefix || suffix.size() == ready.size(), "Missing last prompt tokens for the batch");
            run_batch(ctx.get(), vocab, dir, ready, steps, hybrid, suffix, cmd == "BATCH_CHECK_PREFIX");
        } else if (cmd == "NATIVE" || cmd == "NATIVE_KV" || cmd == "NATIVE_DIAG") {
            require(resident && !pending, "Native request requires an empty sequence");
            native_request(ctx.get(), vocab, dir, context, steps, cmd);
        } else if (cmd == "SNAPSHOT") {
            require(resident && pending, "Snapshot requires a live imported sequence");
            snapshot_kv(ctx.get(), dir);
            std::cout << "SNAPSHOT" << std::endl;
        } else if (cmd == "HYBRID" || cmd == "HYBRID_DIAG") {
            const Input ready(dir / "request.bin");
            require(resident && pending && ready.prompt == pending->prompt &&
                    ready.metadata == pending->metadata && ready.target_bytes == pending->target_bytes,
                    "Live placement does not match the prepared slot");
            pending.reset();
            require(steps > 1, "Hybrid timing requires at least two generated tokens");
            const bool diag = cmd == "HYBRID_DIAG";
            decode_request(ctx.get(), vocab, nullptr, dir, context, steps - 1, 0, diag ? "DIAG" : "RUN", !diag);
            std::cout << "DONE" << std::endl;
#endif
#endif
        } else if (cmd == "RUN" || cmd == "DIAG" || cmd == "DUMP") {
#ifdef KV_RESIDENT
            if (resident) {
                const Input ready(dir / "request.bin");
                require(pending && ready.prompt == pending->prompt && ready.metadata == pending->metadata &&
                        ready.target_bytes == pending->target_bytes, "Live placement does not match the prepared slot");
                pending.reset();
            }
#endif
            decode_request(ctx.get(), vocab, mapping.get(), dir, context, steps, arena_bytes, cmd);
            std::cout << (cmd == "DUMP" ? "DUMPED" : "DONE") << std::endl;
        } else {
            throw std::runtime_error("Invalid runner command");
        }
    }
    return 0;
} catch (const std::exception & exc) {
    std::cerr << "kv_llama: " << exc.what() << '\n';
    return 1;
}
