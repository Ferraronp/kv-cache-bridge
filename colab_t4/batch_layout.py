"""Track each TRT request through flattened context forwards and IPC slots."""

from .resident_layout import prompt_ids

BATCH_SIZES = (1, 2, 4, 8)
FIXED_LENGTHS = (1024, 2048, 4096)
MIXED_LENGTHS = (1024, 4096, 512, 2048)


def batch_prompts(lengths, variant=0):
    return [prompt_ids(length, variant + slot) for slot, length in enumerate(lengths)]


class BatchTracker:
    def __init__(self, prompts):
        self.prompts = prompts
        self.positions = [0] * len(prompts)
        self.request_slots = {}
        self.completions = {}
        self.forwards = []
        self.max_decode_batch = 0
        self.first_context_ms = 0.0
        self.queue_arrivals = None
        self.kv_pool = None

    def observe_context(self, request_ids, lengths, tokens, positions, elapsed_ms, ready_ms):
        if len(request_ids) != len(lengths) or len(tokens) != len(positions) or sum(lengths) != len(tokens):
            raise RuntimeError("TRT batch metadata does not match its flattened context tensors")
        offset = 0
        complete = []
        spans = []
        for request_id, count in zip(request_ids, lengths, strict=True):
            if count < 1:
                raise RuntimeError("Empty context chunk in TRT batch")
            chunk = tokens[offset:offset + count]
            if request_id not in self.request_slots:
                claimed = set(self.request_slots.values())
                matches = [slot for slot, expected in enumerate(self.prompts)
                           if slot not in claimed and expected[:count] == chunk]
                if len(matches) != 1:
                    raise RuntimeError("Cannot identify a TRT batch request from its first context chunk")
                self.request_slots[request_id] = matches[0]
            slot = self.request_slots[request_id]
            start = self.positions[slot]
            stop = start + count
            if (self.prompts[slot][start:stop] != chunk
                    or positions[offset:offset + count] != list(range(start, stop))):
                raise RuntimeError(f"TRT batch context or positions differ for slot {slot}")
            self.positions[slot] = stop
            spans.append([slot, start, stop])
            offset += count
            if stop == len(self.prompts[slot]):
                self.completions[slot] = ready_ms
                complete.append((slot, request_id))
        self.forwards.append({"context_requests": len(lengths), "chunk_tokens": lengths,
                              "request_spans": spans, "cuda_ms": elapsed_ms})
        return complete

    def report(self):
        if self.positions != [len(prompt) for prompt in self.prompts]:
            raise RuntimeError("Not all TRT batch prompts reached their last context token")
        last_context_ms = max(self.completions.values())
        return {
            "prefill_ms": last_context_ms - self.first_context_ms,
            "submit_to_prefill_done_ms": last_context_ms,
            "prefill_cuda_ms": sum(frame["cuda_ms"] for frame in self.forwards),
            "max_context_batch": max(frame["context_requests"] for frame in self.forwards),
            "first_context_batch": self.forwards[0]["context_requests"],
            "max_decode_batch": self.max_decode_batch,
            "queue_arrivals": self.queue_arrivals,
            "kv_pool": self.kv_pool,
            "context_ready_ms": [self.completions[slot] for slot in range(len(self.prompts))],
            "prefill_forwards": self.forwards,
        }
