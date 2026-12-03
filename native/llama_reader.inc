// Adapter for external device buffers. The normal state reader still chooses
// the slots and validates layout. Only the tensor byte source is replaced.
class llama_io_read_external : public llama_io_read_i {
public:
    using copy_fn = int (*)(void *, void *, size_t, size_t);

    llama_io_read_external(const uint8_t * metadata, size_t n_meta, size_t n_kv, copy_fn copy, void * user)
        : metadata(metadata), n_meta(n_meta), n_kv(n_kv), copy(copy), user(user) {}

    void read(void * dst, size_t size) override {
        if (size > n_meta - meta_read) {
            throw std::runtime_error("external KV metadata read out of bounds");
        }
        memcpy(dst, metadata + meta_read, size);
        meta_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const size_t capacity = ggml_nbytes(tensor);
        if (size == 0 || size > n_kv - kv_read || offset > capacity || size > capacity - offset ||
            !tensor->data || !tensor->buffer) {
            throw std::runtime_error("external KV tensor range is invalid");
        }
        pending.push_back({static_cast<uint8_t *>(tensor->data) + offset, kv_read, size});
        kv_read += size;
    }

    void apply() {
        if (meta_read != n_meta || kv_read != n_kv) {
            throw std::runtime_error("external KV layout has unconsumed bytes");
        }
        for (const auto & op : pending) {
            if (copy(user, op.dst, op.offset, op.size) != 0) {
                throw std::runtime_error("external KV device-to-device copy failed");
            }
        }
    }

    void discard() override { pending.clear(); }

    size_t n_bytes() override { return meta_read + kv_read; }

private:
    struct operation {
        void * dst;
        size_t offset;
        size_t size;
    };
    const uint8_t * metadata;
    size_t n_meta;
    size_t n_kv;
    copy_fn copy;
    void * user;
    size_t meta_read = 0;
    size_t kv_read = 0;
    std::vector<operation> pending;
};

bool llama_context::state_seq_external(
        llama_seq_id seq_id, const uint8_t * metadata, size_t n_meta, size_t n_kv,
        int (*copy)(void *, void *, size_t, size_t), void * user) {
    llama_io_read_external io(metadata, n_meta, n_kv, copy, user);
    try {
        state_seq_read_data(io, seq_id, 0);
        io.apply();
        return true;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, err.what());
        return false;
    }
}

extern "C" LLAMA_API bool llama_state_seq_external(
        llama_context *, llama_seq_id, const uint8_t *, size_t, size_t,
        int (*)(void *, void *, size_t, size_t), void *);

extern "C" LLAMA_API bool llama_state_seq_external(
        llama_context * ctx, llama_seq_id seq_id, const uint8_t * metadata, size_t n_meta, size_t n_kv,
        int (*copy)(void *, void *, size_t, size_t), void * user) {
    return ctx->state_seq_external(seq_id, metadata, n_meta, n_kv, copy, user);
}
