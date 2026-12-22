"""Batch independent audio windows for HF Qwen3 ASR and ForcedAligner inference."""

from types import MethodType

import torch
from torch.nn.functional import scaled_dot_product_attention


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


def batch_windows(model):
    # cu_seqlens is shared by all encoder layers in one forward pass.
    previous = None
    layout = None

    def forward(self, hidden_states, cu_seqlens, max_seqlen=None, **kwargs):
        nonlocal previous, layout
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Inference only")
        n, width = hidden_states.shape
        if previous is not cu_seqlens:
            lengths = cu_seqlens.diff().long()
            longest = int(lengths.max())
            pos = torch.arange(longest, device=hidden_states.device)
            valid = pos[None, :] < lengths[:, None]
            gather = (cu_seqlens[:-1, None] + pos).clamp_max(n - 1).flatten().long()
            restore = valid.flatten().nonzero().flatten()
            layout = (len(lengths), longest, valid[:, None, None, :], gather, restore)
            previous = cu_seqlens
        count, length, mask, gather, restore = layout

        def project(layer):
            x = layer(hidden_states).index_select(0, gather)
            return x.view(count, length, self.num_heads, -1).transpose(1, 2)

        result = scaled_dot_product_attention(
            project(self.q_proj),
            project(self.k_proj),
            project(self.v_proj),
            attn_mask=mask,
            scale=self.scaling,
            dropout_p=0.0,
            is_causal=False,
        )
        packed = result.transpose(1, 2).reshape(-1, width).index_select(0, restore)
        return self.out_proj(packed)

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
