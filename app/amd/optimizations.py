"""ROCm adapters validated with Transformers 5.27.1 in M1."""

from types import MethodType
import torch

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


def varlen_windows(model):
    """Use PyTorch's packed flash operator directly on HF audio boundaries."""
    previous = None
    bounds = None

    def forward(self, hidden_states, cu_seqlens, max_seqlen=None, **kwargs):
        nonlocal previous, bounds
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Inference only")
        if previous is not cu_seqlens:
            offsets = cu_seqlens.to(dtype=torch.int32).contiguous()
            bounds = offsets, int(offsets.diff().max())
            previous = cu_seqlens
        offsets, longest = bounds
        q, k, v = (
            layer(hidden_states).view(len(hidden_states), self.num_heads, -1)
            for layer in (self.q_proj, self.k_proj, self.v_proj)
        )
        output = torch.ops.aten._flash_attention_forward.default(
            q,
            k,
            v,
            offsets,
            offsets,
            longest,
            longest,
            0.0,
            False,
            False,
            scale=self.scaling,
        )[0]
        return self.out_proj(output.reshape_as(hidden_states))

    for layer in model.model.audio_tower.layers:
        layer.self_attn.forward = MethodType(forward, layer.self_attn)


def split_encoder(model, size):
    """Bound the CNN working set independently of the decoder batch."""
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    original = model.model.get_audio_features

    def encode(input_features, input_features_mask, **kwargs):
        parts = []
        for features, mask in zip(
            input_features.split(size), input_features_mask.split(size), strict=True
        ):
            end = ((int(mask.sum(-1).max()) + 99) // 100) * 100
            parts.append(
                original(
                    features[:, :, :end].contiguous(),
                    mask[:, :end].contiguous(),
                    **kwargs,
                )
            )
        return BaseModelOutputWithPooling(
            last_hidden_state=torch.cat([x.last_hidden_state for x in parts]),
            pooler_output=torch.cat([x.pooler_output for x in parts]),
        )

    model.model.get_audio_features = encode
