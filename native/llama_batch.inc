// One llama_decode per scheduler round across independent sequence IDs.
using BatchInputs = std::vector<Input>;

BatchInputs batch_inputs(const Path & dir, int limit, int context, int steps) {
    int count = 0;
    std::ifstream size(dir / "batch.size");
    require(bool(size >> count) && count > 0 && count <= limit, "Invalid request batch size");
    BatchInputs inputs;
    for (int slot = 0; slot < count; ++slot) {
        inputs.emplace_back(dir / ("slot-" + std::to_string(slot)) / "request.bin");
        const auto & input = inputs.back();
        require(input.prompt.size() + steps <= static_cast<size_t>(context) && input.forced.empty(),
                "Invalid batch prompt length or forced continuation");
    }
    return inputs;
}

double plan_batch(llama_context * ctx, const Path & dir, const BatchInputs & inputs) {
    llama_synchronize(ctx);
    const auto start = Clock::now();
    for (size_t slot = 0; slot < inputs.size(); ++slot) {
        const auto & input = inputs[slot];
        ReceivePlan plan(dir / ("slot-" + std::to_string(slot)) / "receive.bin");
        require(llama_state_seq_external(ctx, slot, input.metadata.data(), input.metadata.size(), input.target_bytes,
                                         ReceivePlan::export_slot, &plan) && plan.written == input.target_bytes,
                "Could not expose the batch sequence's live llama.cpp KV");
        plan.file.close();
        require(plan.file.good(), "Could not write batch receive metadata");
    }
    return ms(start);
}

int append_token(Batch & batch, llama_token token, llama_pos pos, llama_seq_id seq, bool logits) {
    const int i = batch.value.n_tokens++;
    batch.value.token[i] = token;
    batch.value.pos[i] = pos;
    batch.value.n_seq_id[i] = 1;
    batch.value.seq_id[i][0] = seq;
    batch.value.logits[i] = logits;
    return i;
}

void eval_batch(llama_context * ctx, const Batch & batch) {
    require(llama_decode(ctx, batch.value) == 0, "llama_decode failed for batch");
    llama_synchronize(ctx);
}

llama_token batch_prediction(llama_context * ctx, const llama_vocab * vocab, int index) {
    bool suppressed;
    const float * logits = llama_get_logits_ith(ctx, index);
    require(logits != nullptr, "Missing batch sequence logits");
    return greedy(vocab, logits, suppressed);
}

void run_batch(llama_context * ctx, const llama_vocab * vocab, const Path & dir,
               const BatchInputs & inputs, int steps, bool hybrid,
               const std::vector<llama_token> & last_prompt, bool check_logits) {
    const int count = inputs.size();
    const bool prefix = !last_prompt.empty();
    constexpr int chunk = 512;
    Batch batch(chunk * count);
    const auto mem = llama_get_memory(ctx);
    std::vector<std::vector<llama_token>> output(count);
    std::vector<int> logits(count);
    size_t longest = 0, prompt_tokens = 0, payload_bytes = 0;
    for (int slot = 0; slot < count; ++slot) {
        const auto & input = inputs[slot];
        for (auto token : input.prompt) valid_token(vocab, token);
        prompt_tokens += input.prompt.size();
        longest = std::max(longest, input.prompt.size());
        if (hybrid) {
            require(llama_memory_seq_pos_min(mem, slot) == input.swa_first &&
                    llama_memory_seq_pos_max(mem, slot) == static_cast<llama_pos>(input.prompt.size()) - 1,
                    "Imported batch sequence positions disagree with its prompt");
            if (!prefix) {
                valid_token(vocab, input.seed);
                output[slot].push_back(input.seed);
            }
            payload_bytes += input.target_bytes;
        } else {
            require(llama_memory_seq_pos_max(mem, slot) == -1, "Native batch sequence was not cleared");
        }
    }
    const auto start = Clock::now();
    int peak_prefill_batch = 0;
    std::vector<double> first_tokens(count, 0.0);
    if (!hybrid) {
        for (size_t pos = 0; pos < longest; pos += chunk) {
            batch.value.n_tokens = 0;
            int round_requests = 0;
            std::fill(logits.begin(), logits.end(), -1);
            for (int slot = 0; slot < count; ++slot) {
                const auto & prompt = inputs[slot].prompt;
                if (pos >= prompt.size()) continue;
                ++round_requests;
                const size_t stop = std::min(pos + chunk, prompt.size());
                for (size_t i = pos; i < stop; ++i) {
                    const bool last = i + 1 == prompt.size();
                    const int index = append_token(batch, prompt[i], i, slot, last);
                    if (last) logits[slot] = index;
                }
            }
            peak_prefill_batch = std::max(peak_prefill_batch, round_requests);
            eval_batch(ctx, batch);
            for (int slot = 0; slot < count; ++slot) {
                if (logits[slot] < 0) continue;
                output[slot].push_back(batch_prediction(ctx, vocab, logits[slot]));
                first_tokens[slot] = ms(start);
            }
        }
    }
    const double prefill_ms = hybrid ? 0.0 : ms(start);
    const auto decode = Clock::now();
    if (prefix) {
        batch.value.n_tokens = 0;
        for (int slot = 0; slot < count; ++slot) {
            valid_token(vocab, last_prompt[slot]);
            logits[slot] = append_token(batch, last_prompt[slot], inputs[slot].prompt.size(), slot, true);
        }
        eval_batch(ctx, batch);
        std::ofstream first_logits;
        if (check_logits) {
            first_logits.open(dir / "first-logits.f32", std::ios::binary | std::ios::trunc);
            require(first_logits.good(), "Cannot write first-token logits");
        }
        for (int slot = 0; slot < count; ++slot) {
            const auto pos = static_cast<llama_pos>(inputs[slot].prompt.size());
            require(llama_memory_seq_pos_max(mem, slot) == pos, "Last prompt token was not appended at the prefix boundary");
            output[slot].push_back(batch_prediction(ctx, vocab, logits[slot]));
            first_tokens[slot] = ms(decode);
            if (check_logits) {
                const float * row = llama_get_logits_ith(ctx, logits[slot]);
                first_logits.write(reinterpret_cast<const char *>(row), llama_vocab_n_tokens(vocab) * sizeof(float));
            }
        }
        if (check_logits) {
            first_logits.close();
            require(first_logits.good(), "Could not write all first-token logits");
        }
        std::cout << "BATCH_FIRST" << std::endl;
    }
    for (int step = 1; step < steps; ++step) {
        batch.value.n_tokens = 0;
        for (int slot = 0; slot < count; ++slot) {
            const auto pos = inputs[slot].prompt.size() + int(prefix) + step - 1;
            logits[slot] = append_token(batch, output[slot].back(), pos, slot, true);
        }
        eval_batch(ctx, batch);
        for (int slot = 0; slot < count; ++slot) {
            output[slot].push_back(batch_prediction(ctx, vocab, logits[slot]));
            if (hybrid && !prefix && step == 1) first_tokens[slot] = ms(decode);
        }
    }
    const double decode_ms = ms(decode);
    const double total_ms = ms(start);
    for (int slot = 0; slot < count; ++slot) {
        require(llama_memory_seq_pos_max(mem, slot) == static_cast<llama_pos>(inputs[slot].prompt.size()) + int(prefix) + steps - 2,
                "Batch decode did not advance each sequence exactly once per step");
    }
    std::ofstream report(dir / "llama_batch.json");
    report << std::setprecision(10)
           << "{\"prefill_ms\":" << prefill_ms << ",\"decode_ms\":" << decode_ms
           << ",\"engine_total_ms\":" << total_ms << ",\"max_context_batch\":" << peak_prefill_batch
           << ",\"max_decode_batch\":" << count
           << ",\"prompt_tokens_reused\":" << (hybrid ? prompt_tokens : 0)
           << ",\"prompt_tokens_recomputed\":" << (hybrid ? 0 : prompt_tokens)
           << ",\"last_prompt_tokens_evaluated\":" << (prefix ? count : 0)
           << ",\"vocab_size\":" << llama_vocab_n_tokens(vocab)
           << ",\"transfer_payload_bytes\":" << payload_bytes << ",\"first_tokens_ms\":[";
    for (int slot = 0; slot < count; ++slot) {
        if (slot) report << ',';
        report << first_tokens[slot];
    }
    report << "],\"output_tokens\":[";
    for (int slot = 0; slot < count; ++slot) {
        if (slot) report << ',';
        report << '[';
        for (int step = 0; step < steps; ++step) {
            if (step) report << ',';
            report << output[slot][step];
        }
        report << ']';
    }
    report << "]}\n";
    report.close();
    require(report.good(), "Could not write the llama.cpp batch report");
    std::cout << "BATCH_DONE" << std::endl;
}
