"""Key/value cache for autoregressive decoding."""

import torch


class KVCache:
    """Stores every layer's keys and values so old tokens are never recomputed.

    One (k, v) pair per layer, each shaped (B, n_heads, T_cached, head_dim).
    Starts empty; each forward pass appends the new tokens' k and v.
    """

    def __init__(self, n_layers):
        self.k = [None] * n_layers  # one slot per layer, nothing cached yet
        self.v = [None] * n_layers

    @property
    def length(self):
        """Number of tokens already cached: the position offset for new tokens."""
        if self.k[0] is None:
            return 0
        return self.k[0].shape[2]  # dim 2 = the token dimension

    def update(self, layer_idx, k_new, v_new):
        """Append this layer's new k, v and return all its keys and values so far.

        k_new, v_new: (B, n_heads, T_new, head_dim)
        returns:      (B, n_heads, T_cached + T_new, head_dim) each
        """
        if self.k[layer_idx] is None:  # first call (prefill): just store
            self.k[layer_idx] = k_new
            self.v[layer_idx] = v_new
        else:  # later calls: add the new tokens at the end
            self.k[layer_idx] = torch.cat([self.k[layer_idx], k_new], dim=2)
            self.v[layer_idx] = torch.cat([self.v[layer_idx], v_new], dim=2)
        return self.k[layer_idx], self.v[layer_idx]
