"""Text generation: repeatedly predict the next token and append it."""

import torch

from nanoinfer.kv_cache import KVCache, StaticKVCache
from nanoinfer.sampling import sample_next_token


def _pick_next_token(logits, temperature, top_k, top_p, generator):
    """(B, vocab) logits -> (B, 1) token ids. Greedy if temperature is 0."""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)  # greedy
    return sample_next_token(logits, temperature, top_k, top_p, generator)


def _generate_static(model, idx, max_new_tokens, pick, is_stop, graph=None):
    """The cached loop on a StaticKVCache: fixed buffers, positions passed as tensors.

    graph: a DecodeGraph. Its cache is used, and each decode step is one replay.
    """
    cfg = model.cfg
    B, T = idx.shape
    if T + max_new_tokens > cfg.context_length:
        raise ValueError("static cache: prompt + new tokens must fit the context")
    if graph is not None:
        if B != graph.batch or T + max_new_tokens > graph.max_len:
            raise ValueError("cuda_graph: batch or length doesn't fit the graph")
        cache = graph.cache  # the buffers the graph was captured on
    else:
        p = next(model.parameters())  # the cache matches the model's dtype and device
        cache = StaticKVCache(
            cfg.n_layers,
            B,
            cfg.n_kv_heads,
            T + max_new_tokens,
            cfg.head_dim,
            p.dtype,
            p.device,
        )

    # Prefill: the prompt fills slots 0 .. T-1 (eager: T changes per prompt).
    positions = torch.arange(T, device=idx.device)
    next_logits = model(idx, cache=cache, positions=positions, last_n=1)[:, -1, :]

    for step in range(max_new_tokens):
        next_id = pick(next_logits)
        idx = torch.cat([idx, next_id], dim=1)
        if is_stop(next_id) or step == max_new_tokens - 1:
            break
        # Decode: the token just picked sits in slot T + step.
        if graph is not None:
            next_logits = graph.step(next_id, T + step)  # one replay, same buffers
        else:
            positions = torch.tensor([T + step], device=idx.device)
            next_logits = model(next_id, cache=cache, positions=positions, last_n=1)
            next_logits = next_logits[:, -1, :]
    return idx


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
    static_cache=False,
    cuda_graph=None,
):
    """Generate tokens after idx (B, T). Returns (B, T + new tokens).

    eos_id: one stop token id, or a list of them; generation stops at any of them.
    temperature=0 means greedy (always the top token).
    temperature>0 means sampling, optionally narrowed with top_k and/or top_p.
    A seed makes sampling reproducible.
    use_cache=True: prefill the prompt once, then feed 1 new token per step.
    use_cache=False: naive, re-feed the whole text every step (for comparison).
    static_cache=True: fixed-size cache, needed for CUDA graphs (Qwen3 only).
    """
    context_length = model.cfg.context_length
    generator = torch.Generator().manual_seed(seed) if seed is not None else None

    # eos_id may be one id (GPT-2) or several (Qwen3: <|im_end|>, <|endoftext|>)
    if eos_id is None:
        stop_ids = None
    else:
        ids = [eos_id] if isinstance(eos_id, int) else list(eos_id)
        stop_ids = torch.tensor(ids, device=idx.device)

    def is_stop(next_id):
        return stop_ids is not None and bool(torch.isin(next_id, stop_ids).all())

    if not use_cache:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -context_length:]  # crop to what the model can see
            next_logits = model(idx_cond)[:, -1, :]  # (B, vocab): last position only
            next_id = _pick_next_token(
                next_logits, temperature, top_k, top_p, generator
            )
            idx = torch.cat([idx, next_id], dim=1)
            if is_stop(next_id):
                break
        return idx

    if static_cache or cuda_graph is not None:

        def pick(logits):
            return _pick_next_token(logits, temperature, top_k, top_p, generator)

        return _generate_static(
            model, idx, max_new_tokens, pick, is_stop, graph=cuda_graph
        )

    # Prefill: run the whole prompt once; this fills every layer's cache.
    # Only as many slots as this call can fill: Qwen3's full 40,960 would be GBs.
    max_len = min(context_length, idx.shape[1] + max_new_tokens)
    cache = KVCache(model.cfg.n_layers, max_len)
    next_logits = model(idx[:, -context_length:], cache=cache)[:, -1, :]

    for step in range(max_new_tokens):
        next_id = _pick_next_token(next_logits, temperature, top_k, top_p, generator)
        idx = torch.cat([idx, next_id], dim=1)
        if is_stop(next_id):
            break
        if step == max_new_tokens - 1:
            break  # last token picked: no need to predict another one

        if cache.length < cache.max_len:
            # Decode: feed ONLY the new token; old tokens' k, v come from the cache.
            next_logits = model(next_id, cache=cache)[:, -1, :]
        else:
            # Cache full (no position left): start over on the last
            # context length tokens same result as naive.
            cache = KVCache(model.cfg.n_layers, model.cfg.context_length)
            next_logits = model(idx[:, -context_length:], cache=cache)[:, -1, :]
    return idx
