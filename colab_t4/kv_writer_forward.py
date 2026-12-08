"""Run the writer blocks of TRT-LLM rc20 Gemma4 for a text prefill request."""


def write_prompt_kv(model, writer_count, logits_dtype, attn_metadata, input_ids=None, position_ids=None,
                    inputs_embeds=None, return_context_logits=False,
                    mm_token_type_ids=None, ple_input_ids=None, **kwargs):
    if (input_ids is None or position_ids is None or inputs_embeds is not None
            or return_context_logits or mm_token_type_ids is not None
            or attn_metadata.num_generations or not attn_metadata.num_contexts):
        raise RuntimeError("Writer-only Gemma4 requires text prefill without requested logits")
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
    # The stock scheduler expects one sampled token to retire each request.
    # Zero logits satisfy that interface without running the norm or LM head.
    # The transport worker discards the resulting internal token.
    return hidden.new_zeros((attn_metadata.num_contexts, model.vocab_size_padded), dtype=logits_dtype)
