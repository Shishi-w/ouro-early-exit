"""Single-example, no-cache inference for the pinned Ouro-1.4B checkpoint."""

import torch
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask


@torch.inference_mode()
def predict(model, ids, *, fixed_steps=None, threshold=None):
    if (fixed_steps is None) == (threshold is None):
        raise ValueError("Choose one of fixed_steps and threshold")
    if ids.ndim != 2 or ids.size(0) != 1:
        raise ValueError("Expected one unpadded context")
    core = model.model
    limit = core.total_ut_steps if fixed_steps is None else fixed_steps
    if not 1 <= limit <= core.total_ut_steps:
        raise ValueError("Invalid fixed depth")
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")

    hidden = core.embed_tokens(ids)
    positions = torch.arange(ids.size(1), device=ids.device)
    pos_ids = positions.unsqueeze(0)
    mask_args = dict(config=core.config, input_embeds=hidden,
                     attention_mask=torch.ones_like(ids), cache_position=positions,
                     past_key_values=None, position_ids=pos_ids)
    masks = {"full_attention": create_causal_mask(**mask_args)}
    if core.has_sliding_layers:
        masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_args)
    rotary = core.rotary_emb(hidden, pos_ids)
    remaining = hidden.new_ones(())
    masses = []
    for loop in range(limit):
        for layer in core.layers:
            hidden = layer(hidden, attention_mask=masks[layer.attention_type],
                           position_ids=pos_ids, past_key_value=None, use_cache=False,
                           cache_position=positions, position_embeddings=rotary,
                           current_ut=loop)
        hidden = core.norm(hidden)
        if threshold is not None and loop + 1 < limit:
            # Match the reference projection shape and native-dtype PDF rounding.
            hazard = core.early_exit_gate(hidden)[0, -1, 0].sigmoid()
            masses.append(remaining * hazard)
            remaining = remaining * (1 - hazard)
            if torch.stack(masses).cumsum(0)[-1] >= threshold:
                break
    return model.lm_head(hidden[:, -1:, :])[0, 0].float(), loop + 1
