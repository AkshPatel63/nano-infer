"""Key/value cache for autoregressive decoding."""

import torch


class KVCache:
    """Preallocated per-layer key/value storage.

    Each layer gets one k buffer and one v buffer shaped
    (B, n_heads, max_len, head_dim), allocated on the first update.
    New tokens are written into the next free slots; nothing old is copied.
    """

    def __init__(self, n_layers, max_len):
        self.max_len = max_len  # slots per layer (the model's context_length)
        self.k = [None] * n_layers  # buffers, created on first update
        self.v = [None] * n_layers
        self.lengths = [0] * n_layers  # filled slots per layer

    @property
    def length(self):
        """Number of tokens already cached: the position offset for new tokens."""
        return self.lengths[0]  # read once, before the block loop

    def update(self, layer_idx, k_new, v_new, positions=None):
        """Write this layer's new k, v into the buffer and return the filled part.

        k_new, v_new: (B, n_heads, T_new, head_dim)
        positions:    unused; new tokens always go into the next free slots
        returns:     (B, n_heads, T_cached + T_new, head_dim) each (views, no copy)
        """
        B, n_heads, T, head_dim = k_new.shape

        # Part 1: reserve the full buffer once, on this layer's first call
        if self.k[layer_idx] is None:
            self.k[layer_idx] = torch.zeros(
                B,
                n_heads,
                self.max_len,
                head_dim,
                dtype=k_new.dtype,
                device=k_new.device,
            )
            self.v[layer_idx] = torch.zeros_like(self.k[layer_idx])

        # Part 2: write into the next empty slots and move the counter
        start = self.lengths[layer_idx]  # first empty slot for this layer
        end = start + T
        if end > self.max_len:
            raise ValueError(f"KV cache full: {start} + {T} > {self.max_len}")

        self.k[layer_idx][:, :, start:end] = k_new
        self.v[layer_idx][:, :, start:end] = v_new
        self.lengths[layer_idx] = end

        # Part 3: return only the filled slots; empty zero slots would steal softmax weight
        return self.k[layer_idx][:, :, :end], self.v[layer_idx][:, :, :end]


class StaticKVCache:
    """Fixed-size key/value storage for CUDA graphs.

    Every buffer is allocated up front and never moves or changes shape:
    update() writes the new tokens at `positions` and returns the WHOLE buffer.
    Empty slots hold zeros; attention masks them (slot j visible only if j <= p).
    The cache keeps no Python counter: the caller owns the positions.
    """

    def __init__(self, n_layers, batch, n_kv_heads, max_len, head_dim, dtype, device):
        shape = (batch, n_kv_heads, max_len, head_dim)
        self.max_len = max_len
        self.k = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layers)
        ]
        self.v = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layers)
        ]

    def update(self, layer_idx, k_new, v_new, positions):
        """Write k_new, v_new into slots `positions` (in place), return the full buffers.

        k_new, v_new: (B, n_kv_heads, T_new, head_dim)
        positions:    (T_new,) long tensor, the absolute position of each new token
        returns:      (B, n_kv_heads, max_len, head_dim) each, the same tensors every call
        """

        self.k[layer_idx].index_copy_(2, positions, k_new)  # same address, new values
        self.v[layer_idx].index_copy_(2, positions, v_new)
        return self.k[layer_idx], self.v[layer_idx]
