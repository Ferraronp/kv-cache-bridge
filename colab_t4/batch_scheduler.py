"""Use fixed KV pages with the patched VANILLA attention in the rc20 batch worker."""


def install_batch_geometry(cache_creator_type, scheduler_type, chunk_tokens, *, cache_ready=None):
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
        if cache_ready is not None:
            cache_ready(kv_cache_manager)

    cache_creator_type.__init__ = init_batch_cache
    scheduler_type.__init__ = init_batch_scheduler
    return geometry


def install_batch_cache_history(manager_type, scheduler_type, batch_active):
    resize_context = manager_type.resize_context
    schedule_request = scheduler_type.schedule_request

    def resize_batch_context(self, req, num_tokens, history_length=None):
        # rc20 does not call update_context_resources from the executor. The
        # request cursor marks the prefix already written by earlier forwards.
        # Retire its stale sliding-window pages before reserving the new chunk.
        if batch_active() and history_length is None and req.context_current_position > 0:
            if not self.trim_to_history(req, req.context_current_position):
                raise RuntimeError(f"TRT V2 failed to advance KV history for request {req.py_request_id} "
                                   f"to {req.context_current_position} tokens")
        return resize_context(self, req, num_tokens, history_length)

    def schedule_batch(self, active_requests, inflight_request_ids):
        result = schedule_request(self, active_requests, inflight_request_ids)
        if (batch_active() and not inflight_request_ids and not result.num_fitting_requests
                and not result.paused_requests):
            pending = [(r.context_current_position, r.prompt_len) for r in active_requests
                       if r.is_context_init_state and r.context_remaining_length > 0]
            if pending and len(pending) == len(active_requests):
                pool = self.kv_cache_manager.get_kv_cache_stats()
                raise RuntimeError(f"TRT V2 could not schedule another prefill chunk. "
                                   f"Context positions (processed, prompt): {pending}. "
                                   f"KV pages free/total: {pool.free_num_blocks}/{pool.max_num_blocks}, "
                                   f"free by attention window: {dict(pool.num_free_blocks_per_window_size)}")
        return result

    manager_type.resize_context = resize_batch_context
    scheduler_type.schedule_request = schedule_batch
