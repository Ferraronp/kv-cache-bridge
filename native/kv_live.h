// Included after Input. Only virtual addresses and lengths leave llama.cpp.
struct ReceivePlan {
    std::ofstream file;
    uint64_t written = 0;

    explicit ReceivePlan(const std::filesystem::path & path) : file(path, std::ios::binary | std::ios::trunc) {
        file.write("KVD1", 4);
    }

    static int export_slot(void * self, void * dst, size_t offset, size_t size) {
        auto & plan = *static_cast<ReceivePlan *>(self);
        if (!size || offset != plan.written) return 1;
        uint64_t logical = offset;
        uint64_t length = size;
        size_t allocation_offset = 0, allocation_size = 0;
        std::array<char, 64> handle{};
        if (kv_export_range(dst, size, handle.data(), &allocation_offset, &allocation_size)) {
            std::cerr << "Could not export llama.cpp KV allocation: " << kv_error() << '\n';
            return 1;
        }
        const std::array<uint64_t, 4> range{logical, length, allocation_offset, allocation_size};
        plan.file.write(reinterpret_cast<const char *>(range.data()), sizeof(range));
        plan.file.write(handle.data(), handle.size());
        plan.written += length;
        return plan.file.good() ? 0 : 1;
    }
};
