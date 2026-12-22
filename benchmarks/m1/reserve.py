"""Per-batch HF KV storage for greedy, append-only decoding."""

from transformers.cache_utils import DynamicCache, DynamicLayer


class ReservedLayer(DynamicLayer):
    def update(self, key_states, value_states, *args, **kwargs):
        start = self.get_seq_length()
        end = start + key_states.shape[-2]
        if not self.is_initialized or end > self.storage.shape[-2]:
            shape = (*key_states.shape[:-2], end + 96, key_states.shape[-1])
            storage = key_states.new_empty((2, *shape))
            if start:
                storage[0, ..., :start, :].copy_(self.keys)
                storage[1, ..., :start, :].copy_(self.values)
            self.storage = storage
            self.device = key_states.device
            self.is_initialized = True
        self.storage[0, ..., start:end, :].copy_(key_states)
        self.storage[1, ..., start:end, :].copy_(value_states)
        self.keys = self.storage[0, ..., :end, :]
        self.values = self.storage[1, ..., :end, :]
        return self.keys, self.values


def reserved_cache(config):
    cache = DynamicCache(config=config)
    if not cache.layers or any(
        type(layer) is not DynamicLayer for layer in cache.layers
    ):
        raise ValueError("Expected full-attention dynamic layers")
    cache.layers = [ReservedLayer() for _ in cache.layers]
    return cache
