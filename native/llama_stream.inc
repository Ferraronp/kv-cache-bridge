// Allow a newly admitted sequence to prefill beside existing decode sequences.
class StreamBatch {
    enum class Phase { free, waiting_for_kv, prefill, decode };
    struct Slot {
        Phase phase = Phase::free;
        std::vector<llama_token> prompt;
        int position = 0;
        int remaining = 0;
        llama_token last = -1;
        llama_pos swa_first = 0;
    };
    struct Work {
        int slot;
        int prompt_tokens;
        int logit;
    };

public:
    StreamBatch(llama_context * ctx, const llama_vocab * vocab, int capacity, int budget, int context, bool hybrid)
        : ctx(ctx), vocab(vocab), slots(capacity), batch(budget), budget(budget), context(context), hybrid(hybrid) {}

    void add(const Path & dir, int index, int steps, llama_token suffix) {
        auto & slot = get(index);
        require(slot.phase == Phase::free && steps >= 2 && steps <= 128, "Invalid load of continuous slot");
        require(llama_memory_seq_pos_max(llama_get_memory(ctx), index) == -1,
                "Continuous slot still has cached positions");
        require(hybrid == (suffix >= 0), "Continuous request differs from the cache mode");
        const auto folder = dir / ("slot-" + std::to_string(index));
        Input input(folder / "request.bin");
        require(input.forced.empty() && input.prompt.size() + steps + hybrid <= size_t(context),
                "Continuous request exceeds its per-request context");
        for (auto token : input.prompt) valid_token(vocab, token);
        if (hybrid) {
            valid_token(vocab, suffix);
            ReceivePlan plan(folder / "receive.bin");
            require(llama_state_seq_external(ctx, index, input.metadata.data(), input.metadata.size(),
                                             input.target_bytes, ReceivePlan::export_slot, &plan)
                    && plan.written == input.target_bytes, "Could not reserve a continuous KV slot");
            plan.file.close();
            require(plan.file.good(), "Could not write continuous KV receive plan");
            slot.position = input.prompt.size();
            input.prompt.push_back(suffix);
            slot.swa_first = input.swa_first;
        }
        slot.prompt = std::move(input.prompt);
        slot.remaining = steps;
        slot.phase = hybrid ? Phase::waiting_for_kv : Phase::prefill;
    }

    void activate(int index) {
        auto & slot = get(index);
        const auto mem = llama_get_memory(ctx);
        require(slot.phase == Phase::waiting_for_kv
                && llama_memory_seq_pos_max(mem, index) == slot.position - 1
                && llama_memory_seq_pos_min(mem, index) == slot.swa_first,
                "Continuous prefix positions disagree with the receive plan");
        slot.phase = Phase::prefill;
    }

    void step() {
        batch.value.n_tokens = 0;
        std::vector<Work> work;
        int decoding = 0;
        for (int i = 0; i < int(slots.size()); ++i) {
            auto & slot = slots[i];
            // The pinned non-unified llama.cpp splits on gaps in sequence
            // IDs. Insert the one-token tails in slot order with decode.
            // Never submit a slot while the producer owns its KV stream.
            if (hybrid && slot.phase == Phase::prefill) {
                require(slot.position + 1 == int(slot.prompt.size()), "Missing hybrid suffix");
                work.push_back({i, 1, append_token(batch, slot.prompt.back(), slot.position++, i, true)});
                continue;
            }
            if (slot.phase != Phase::decode) continue;
            ++decoding;
            work.push_back({i, 0, append_token(batch, slot.last, slot.position++, i, true)});
        }
        for (int n = 0; !hybrid && n < int(slots.size()) && batch.value.n_tokens < budget; ++n) {
            const int i = (cursor + n) % slots.size();
            auto & slot = slots[i];
            if (slot.phase != Phase::prefill) continue;
            const int tokens = std::min({512, budget - batch.value.n_tokens,
                                         int(slot.prompt.size()) - slot.position});
            const int end = slot.position + tokens;
            int logit = -1;
            while (slot.position < end) {
                const auto position = slot.position++;
                const bool last = slot.position == int(slot.prompt.size());
                const int row = append_token(batch, slot.prompt[position], position, i, last);
                if (last) logit = row;
            }
            work.push_back({i, tokens, logit});
        }
        cursor = (cursor + 1) % slots.size();
        if (!work.empty()) eval_batch(ctx, batch);
        std::cout << "CONT_STEP {\"decode\":" << decoding << ",\"contexts\":" << work.size() - decoding
                  << ",\"work\":[";
        for (size_t k = 0; k < work.size(); ++k) {
            const auto & w = work[k];
            auto & slot = slots[w.slot];
            llama_token token = -1;
            bool done = false;
            if (w.logit >= 0) {
                token = slot.last = batch_prediction(ctx, vocab, w.logit);
                done = --slot.remaining == 0;
                if (done) {
                    require(llama_memory_seq_rm(llama_get_memory(ctx), w.slot, -1, -1),
                            "Could not release a continuous sequence");
                    slot = Slot{};
                } else {
                    slot.phase = Phase::decode;
                }
            }
            if (k) std::cout << ',';
            std::cout << '[' << w.slot << ',' << w.prompt_tokens << ',' << token << ',' << (done ? 1 : 0) << ']';
        }
        std::cout << "]}" << std::endl;
    }

private:
    Slot & get(int index) {
        require(index >= 0 && index < int(slots.size()), "Invalid continuous sequence slot");
        return slots[index];
    }

    llama_context * ctx;
    const llama_vocab * vocab;
    std::vector<Slot> slots;
    Batch batch;
    const int budget;
    const int context;
    const bool hybrid;
    int cursor = 0;
};
