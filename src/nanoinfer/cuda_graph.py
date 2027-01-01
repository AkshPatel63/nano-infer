"""Capture one Qwen3 decode step as a CUDA graph and replay it per token."""

import torch

from nanoinfer.kv_cache import StaticKVCache


class DecodeGraph:
    """A decode step recorded once, replayed for every new token.

    Owns a StaticKVCache, so the buffers the graph points at never move.
    Reusable across requests with the same batch and T + new tokens <= max_len:
    prefill overwrites the prompt's slots, the mask hides every slot past the
    current position.
    """

    def __init__(self, model, batch, max_len, warmup=3):
        cfg = model.cfg
        p = next(model.parameters())
        self.model, self.batch, self.max_len = model, batch, max_len
        self.cache = StaticKVCache(
            cfg.n_layers,
            batch,
            cfg.n_kv_heads,
            max_len,
            cfg.head_dim,
            p.dtype,
            p.device,
        )
        # fixed input buffers: each step writes new values into the same memory
        self.next_id = torch.zeros(batch, 1, dtype=torch.long, device=p.device)
        # warm-up and capture write junk k, v into the last slot; the mask hides
        # it until a real token is written there
        self.positions = torch.full(
            (1,), max_len - 1, dtype=torch.long, device=p.device
        )

        with torch.no_grad():
            # warm up on a side stream so cuBLAS picks its kernels before capture
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(warmup):
                    self._decode()
            torch.cuda.current_stream().wait_stream(side)

            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.logits = self._decode()  # (B, vocab), same memory every replay

    def _decode(self):
        return self.model(
            self.next_id, cache=self.cache, positions=self.positions, last_n=1
        )[:, -1, :]

    def step(self, next_id, position):
        """One decode step: ids (B, 1) at slot `position` -> logits (B, vocab)."""
        self.next_id.copy_(next_id)
        self.positions.fill_(position)
        self.graph.replay()
        return self.logits
