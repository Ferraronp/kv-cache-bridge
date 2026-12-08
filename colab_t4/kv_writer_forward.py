"""Gemma4 rc20 forward paths that omit unused KV-shared work."""

from copy import copy
from itertools import accumulate


def tail_rows(lengths, final_context, contexts):
    if len(final_context) != contexts or not 0 < contexts <= len(lengths) or any(n < 1 for n in lengths):
        raise RuntimeError("Invalid Gemma4 context chunk metadata")
    slots = [i for i in range(len(lengths)) if i >= contexts or final_context[i]]
    ends = list(accumulate(lengths))
    return slots, [ends[i] - 1 for i in slots]


def _writer_hidden(model, writer_count, attn_metadata, input_ids, position_ids, ple_input_ids, kwargs):
    text_model = model.model
    hidden = text_model.embed_tokens(input_ids).to(text_model.dtype)
    ple_ids = input_ids if ple_input_ids is None else ple_input_ids
    # Keep the same PLE projection and writer operations as Gemma4TextModel.forward.
    per_layer = text_model._compute_per_layer_inputs(ple_ids, hidden)
    for index in range(writer_count):
        hidden = text_model.layers[index](
            position_ids=position_ids, hidden_states=hidden, attn_metadata=attn_metadata,
            attention_mask_data=None, per_layer_input=per_layer[:, index, :] if per_layer is not None else None,
            **kwargs,
        )
    return hidden, per_layer


def write_prompt_kv(model, writer_count, logits_dtype, attn_metadata, input_ids=None, position_ids=None,
                    inputs_embeds=None, return_context_logits=False,
                    mm_token_type_ids=None, ple_input_ids=None, **kwargs):
    if (input_ids is None or position_ids is None or inputs_embeds is not None
            or return_context_logits or mm_token_type_ids is not None
            or attn_metadata.num_generations or not attn_metadata.num_contexts):
        raise RuntimeError("Writer-only Gemma4 requires text prefill without requested logits")
    hidden, _ = _writer_hidden(model, writer_count, attn_metadata, input_ids, position_ids, ple_input_ids, kwargs)
    # The stock scheduler expects one sampled token to retire each request.
    # Zero logits satisfy that interface without running the norm or LM head.
    # The transport worker discards the resulting internal token.
    return hidden.new_zeros((attn_metadata.num_contexts, model.vocab_size_padded), dtype=logits_dtype)


def prune_shared_forward(model, writer_count, torch, slots, rows, attn_metadata, input_ids=None,
                         position_ids=None, inputs_embeds=None, return_context_logits=False,
                         mm_token_type_ids=None, ple_input_ids=None, **kwargs):
    if (input_ids is None or position_ids is None or inputs_embeds is not None
            or return_context_logits or mm_token_type_ids is not None or attn_metadata.num_contexts == 0):
        raise RuntimeError("Pruned Gemma4 requires causal text prefill with standard sampling")
    hidden, per_layer = _writer_hidden(model, writer_count, attn_metadata, input_ids, position_ids, ple_input_ids, kwargs)
    batch_size = len(attn_metadata.seq_lens)
    # rc20 expects a logit row per request. Intermediate chunks are ignored by the sampler.
    if not rows:
        return hidden.new_zeros((batch_size, model.vocab_size_padded), dtype=torch.float32)

    row_ids = torch.tensor(rows, device=hidden.device, dtype=torch.long)
    hidden = hidden.index_select(0, row_ids)
    positions = position_ids.index_select(-1, row_ids)
    if per_layer is not None:
        per_layer = per_layer.index_select(0, row_ids)
    tail_meta = copy(attn_metadata)
    tail_meta.kv_bridge_tail_slots = slots
    text_model = model.model
    for index in range(writer_count, len(text_model.layers)):
        hidden = text_model.layers[index](
            position_ids=positions, hidden_states=hidden, attn_metadata=tail_meta, attention_mask_data=None,
            per_layer_input=per_layer[:, index, :] if per_layer is not None else None, **kwargs,
        )
    logits = model.lm_head(text_model.norm(hidden.to(text_model.dtype))).float()
    if (cap := model.config.final_logit_softcapping) is not None:
        logits = torch.tanh(logits / cap) * cap
    if len(slots) == batch_size:
        return logits
    out = logits.new_zeros((batch_size, logits.shape[1]))
    return out.index_copy_(0, torch.tensor(slots, device=out.device, dtype=torch.long), logits)
