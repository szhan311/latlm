"""Reuse frontier activations when a scored cell is subsequently committed.

A cell's residual stream does not contain its own token. Its per-layer
normalised query state is therefore also the state needed to construct
its committed K/V, provided it is committed immediately after that score.
Save those states, project only the selected states plus token embeddings
to K/V, and run attention/FFNs on the new queries alone. No retraining or
approximation is involved (apart from ordinary GEMM rounding changes).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .graph_decode import StaticLatticeDecoder, _rotate


def _batched_rope(coords, head_dim, base):
    axis = head_dim // 2
    inv = base ** (-torch.arange(0, axis, 2, device=coords.device).float() / axis)
    angles = (coords.float()[..., None] * inv).flatten(-2)
    return angles.cos()[:, None], angles.sin()[:, None]


def reuse_forward(model, *, q_feats, q_coords, c_tokens, c_coords, c_slots,
                  c_source, keys, values, hidden, mask, dtype,
                  attention=F.scaled_dot_product_attention):
    """Static batched kernel. Inputs have a leading request dimension.

    c_source indexes each request's *previous* query slots. hidden holds
    their normalised states, and is overwritten with the current queries.
    Unused commits must target distinct, masked scratch slots. The caller
    controls validity and row-window masks, including the newly written K/V.
    """
    B, Q, _ = q_feats.shape
    C = c_tokens.shape[1]
    att = model.layers[0].attention
    H, D = att.n_heads, att.head_dim
    x = model.query_embedding.view(1, 1, -1) + model.feature_projection(
        q_feats.to(model.feature_projection.weight.dtype))
    bias = model.token_embedding(c_tokens)
    qc, qs = _batched_rope(q_coords, D, att.rope_base)
    cc, cs = _batched_rope(c_coords, D, att.rope_base)
    source = c_source[..., None].expand(B, C, H * D)
    slots = c_slots[:, None, :, None].expand(B, H, C, D)
    for i, layer in enumerate(model.layers):
        att = layer.attention
        d = H * D
        # Read the old states before overwriting them with this round's h.
        kv = F.linear(hidden[i].gather(1, source) + bias, att.qkv.weight[d:])
        k, v = kv.chunk(2, dim=-1)
        k = _rotate(k.reshape(B, C, H, D).transpose(1, 2), cc, cs)
        keys[i].scatter_(2, slots, k.to(dtype))
        values[i].scatter_(2, slots, v.reshape(B, C, H, D).transpose(1, 2).to(dtype))
        h = layer.attention_norm(x)
        hidden[i].copy_(h)
        q = F.linear(h, att.qkv.weight[:d])
        q = _rotate(q.reshape(B, Q, H, D).transpose(1, 2), qc, qs)
        a = attention(q.to(dtype), keys[i], values[i], attn_mask=mask)
        x = x + att.out(a.transpose(1, 2).reshape(B, Q, d))
        x = x + layer.ffn(layer.ffn_norm(x))
    return model.lm_head(model.final_norm(x)).float()


class ReuseLatticeDecoder(StaticLatticeDecoder):
    """Drop-in decoder for decode_free_fused, retaining the reference seeding.

    Both seeding and decoding have their own CUDA graph. Prefix cells have
    not previously been queried, so seeding uses the original fused pass.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        d = self.model.config.d_model
        self.hidden = [torch.zeros(1, self.width, d, device=self.device,
                                   dtype=next(self.model.parameters()).dtype)
                       for _ in self.layers]
        self.c_source = torch.zeros(self.width, dtype=torch.long, device=self.device)
        self.h["c_source"] = torch.zeros_like(self.c_source, device="cpu",
                                             pin_memory=self.device.type == "cuda")
        self.previous = {}
        self.seeding = False
        self.seed_graph = self.seed_out = None

    def _forward(self):
        if self.seeding:
            return super()._forward()
        self.valid.index_put_((self.c_slots,), self.c_real)
        self.slot_rows.index_put_((self.c_slots,), self.c_coords[:, 0])
        mask = self.valid[None].expand(self.width, self.slots)
        if self.model.row_window is not None:
            distance = self.q_coords[:, 0, None] - self.slot_rows[None, :]
            mask = mask & (((distance >= 0) & (distance < self.model.row_window))
                           | ~self.q_real[:, None])
        return reuse_forward(
            self.model, q_feats=self.q_feats, q_coords=self.q_coords[None],
            c_tokens=self.c_tokens[None], c_coords=self.c_coords[None],
            c_slots=self.c_slots[None], c_source=self.c_source[None],
            keys=self.K, values=self.V, hidden=self.hidden,
            mask=mask[None, None], dtype=self.dtype)[0]

    @torch.no_grad()
    def capture(self):
        self.seeding = True
        super().capture()
        self.seed_graph, self.seed_out = self.graph, self.out
        self.seeding = False
        super().capture()

    @torch.no_grad()
    def seed(self, state):
        graph, out = self.graph, self.out
        self.graph, self.out = self.seed_graph, self.seed_out
        self.seeding = True
        try:
            super().seed(state)
        finally:
            self.graph, self.out = graph, out
            self.seeding = False
            self.previous = {}

    @torch.no_grad()
    def round(self, frontier, pending):
        if self.copied is not None:
            self.copied.synchronize()
        src = self.h["c_source"]
        src.zero_()
        if not self.seeding and pending[0]:
            # A deferred cell must use its most recent score, never the state
            # from the round in which it first became legal.
            src[:len(pending[0])] = torch.tensor([self.previous[c] for c in pending[0]])
        logits = super().round(frontier, pending)
        self.previous = {c: i for i, c in enumerate(frontier)}
        return logits
