"""Use fixed KV pages with the patched VANILLA attention in the rc20 batch worker."""


def install_batch_geometry(cache_creator_type, scheduler_type, chunk_tokens):
    geometry = {}
    init_cache_creator = cache_creator_type.__init__
    init_scheduler = scheduler_type.__init__

    def init_batch_cache(self, *, tokens_per_block, **kwargs):
        # rc20's stock VANILLA assumes a dense, single-page cache and uses
        # max_num_tokens as the page size. Our SDPA bridge walks the V2 pages.
        # Override the block size before the creator sizes and allocates pools.
        init_cache_creator(self, tokens_per_block=chunk_tokens, **kwargs)
        geometry["original_kv_page_tokens"] = tokens_per_block

    def init_batch_scheduler(self, *, ctx_chunk_config, kv_cache_manager, max_num_tokens, max_batch_size, **kwargs):
        page_tokens = kv_cache_manager.tokens_per_block
        if (ctx_chunk_config is None or page_tokens != chunk_tokens
                or max_num_tokens is None or max_num_tokens < chunk_tokens):
            raise RuntimeError(
                f"Unexpected TRT V2 batch geometry: chunk_config={ctx_chunk_config}, page={page_tokens}, "
                f"batch={max_batch_size}, budget={max_num_tokens}, target_chunk={chunk_tokens}"
            )
        policy, original_chunk_unit = ctx_chunk_config
        init_scheduler(self, ctx_chunk_config=(policy, chunk_tokens), kv_cache_manager=kv_cache_manager,
                       max_num_tokens=max_num_tokens, max_batch_size=max_batch_size, **kwargs)
        # V2 gives the first request the remaining budget unless this per-request
        # cap is set. Both sizing and KV allocation now use the same geometry.
        self.max_context_length = chunk_tokens
        geometry.update(kv_page_tokens=page_tokens, max_num_tokens=max_num_tokens, max_batch_size=max_batch_size,
                        original_chunk_unit_tokens=original_chunk_unit, chunk_unit_tokens=self.chunk_unit_size,
                        max_context_tokens_per_request=self.max_context_length)

    cache_creator_type.__init__ = init_batch_cache
    scheduler_type.__init__ = init_batch_scheduler
    return geometry
