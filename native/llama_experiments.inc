// SM89 native prefill and diagnostic commands for the existing llama.cpp worker.
void snapshot_kv(llama_context * ctx, const Path & dir) {
    const llama_token placeholder = 0;
    const auto path = dir / "snapshot.bin";
    require(llama_state_seq_save_file(ctx, path.c_str(), 0, &placeholder, 0) > 0, "Could not snapshot KV");
}

void native_request(llama_context * ctx, const llama_vocab * vocab, const Path & dir,
                    int context, int steps, const std::string & command) {
    const Input input(dir / "request.bin");
    const auto n = static_cast<int>(input.prompt.size());
    require(n + steps <= context, "Native request exceeds context");
    for (auto id : input.prompt) valid_token(vocab, id);
    auto mem = llama_get_memory(ctx);
    require(llama_memory_seq_pos_max(mem, 0) == -1, "llama.cpp native sequence was not cleared");
    constexpr int prefill_batch = 512;
    Batch batch(prefill_batch);
    const auto begin = Clock::now();
    for (int pos = 0; pos < n; pos += prefill_batch) {
        const int count = std::min(prefill_batch, n - pos);
        batch.eval(ctx, input.prompt.data() + pos, count, pos, pos + count == n);
    }
    const double prefill_ms = ms(begin);
    require(llama_memory_seq_pos_max(mem, 0) == n - 1, "Native prefill position mismatch");
    if (command == "NATIVE_KV") {
        snapshot_kv(ctx, dir);
        std::cout << "SNAPSHOT" << std::endl;
        return;
    }
    if (command == "NATIVE_DIAG") {
        // Start at exactly the same continuation position and forced token as the imported cache.
        snapshot_kv(ctx, dir);
        decode_request(ctx, vocab, nullptr, dir, context, steps - 1, 0, "NATIVE_DIAG_INTERNAL");
        std::cout << "DONE" << std::endl;
        return;
    }
    bool suppressed;
    std::vector<llama_token> tokens{greedy(vocab, logits_at_last(ctx), suppressed)};
    const double ttft = ms(begin);
    const auto decode_begin = Clock::now();
    std::cout << "FIRST " << tokens.front() << std::endl;
    for (int i = 1; i < steps; ++i) {
        batch.eval(ctx, &tokens.back(), 1, n + i - 1);
        tokens.push_back(greedy(vocab, logits_at_last(ctx), suppressed));
    }
    const double decode_ms = ms(decode_begin);
    const double total_ms = ms(begin);
    std::cout << "GENERATED" << std::endl;
    require(llama_memory_seq_pos_max(mem, 0) == n + steps - 2, "Native decode position mismatch");
    std::ofstream out(dir / "native_result.json");
    out << std::setprecision(9)
        << "{\"prefill_ms\":" << prefill_ms
        << ",\"engine_ttft_ms\":" << ttft << ",\"decode_ms\":" << decode_ms
        << ",\"engine_total_ms\":" << total_ms << ",\"output_tokens\":[";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i) out << ',';
        out << tokens[i];
    }
    out << "]}\n";
    out.close();
    require(out.good(), "Writing native llama.cpp results failed");
    std::cout << "DONE" << std::endl;
}
