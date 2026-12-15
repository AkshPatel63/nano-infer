"""Text generation: repeatedly predict the next token and append it."""

import torch

from nanoinfer.kv_cache import KVCache
from nanoinfer.sampling import sample_next_token


def _pick_next_token(logits, temperature, top_k, top_p, generator):
    """(B, vocab) logits -> (B, 1) token ids. Greedy if temperature is 0."""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)  # greedy
    return sample_next_token(logits, temperature, top_k, top_p, generator)


@torch.no_grad()
def generate(
    model,
    idx,
    max_new_tokens,
    eos_id=None,
    temperature=0.0,
    top_k=None,
    top_p=None,
    seed=None,
    use_cache=True,
):
    """Generate tokens after idx (B, T). Returns (B, T + new tokens).

    temperature=0 means greedy (always the top token).
    temperature>0 means sampling, optionally narrowed with top_k and/or top_p.
    A seed makes sampling reproducible.
    use_cache=True: prefill the prompt once, then feed 1 new token per step.
    use_cache=False: naive, re-feed the whole text every step (for comparison).
    """
    context_length = model.cfg.context_length
    generator = torch.Generator().manual_seed(seed) if seed is not None else None

    if not use_cache:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -context_length:]  # crop to what the model can see
            next_logits = model(idx_cond)[:, -1, :]  # (B, vocab): last position only
            next_id = _pick_next_token(
                next_logits, temperature, top_k, top_p, generator
            )
            idx = torch.cat([idx, next_id], dim=1)
            if eos_id is not None and (next_id == eos_id).all():
                break
        return idx

    # Prefill: run the whole prompt once; this fills every layer's cache.
    cache = KVCache(model.cfg.n_layers, model.cfg.context_length)
    next_logits = model(idx[:, -context_length:], cache=cache)[:, -1, :]

    for step in range(max_new_tokens):
        next_id = _pick_next_token(next_logits, temperature, top_k, top_p, generator)
        idx = torch.cat([idx, next_id], dim=1)
        if eos_id is not None and (next_id == eos_id).all():
            break
        if step == max_new_tokens - 1:
            break  # last token picked: no need to predict another one

        if cache.length < context_length:
            # Decode: feed ONLY the new token; old tokens' k, v come from the cache.
            next_logits = model(next_id, cache=cache)[:, -1, :]
        else:
            # Cache full (no position left): start over on the last
            # context length tokens same result as naive.
            cache = KVCache(model.cfg.n_layers, model.cfg.context_length)
            next_logits = model(idx[:, -context_length:], cache=cache)[:, -1, :]
    return idx
