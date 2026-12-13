import math

import numpy as np

import chainermin
import chainermin.functions as F
import chainermin.links as L
from chainermin import initializers


class RoPE(chainermin.function.FunctionNode):
    """Rotary Position Embedding (RoPE)."""

    def __init__(self, cos, sin):
        self.cos = cos
        self.sin = sin

    def forward(self, inputs):
        (x,) = inputs
        xp = chainermin.backend.get_array_module(x)
        d = x.shape[-1] // 2
        x1, x2 = x[..., :d], x[..., d:]
        y1 = x1 * self.cos - x2 * self.sin
        y2 = x1 * self.sin + x2 * self.cos
        return (xp.concatenate([y1, y2], axis=-1),)

    def backward(self, inputs, grad_outputs):
        (gy,) = grad_outputs
        xp = chainermin.backend.get_array_module(gy)
        d = gy.shape[-1] // 2
        gy1, gy2 = gy[..., :d], gy[..., d:]
        gx1 = gy1 * self.cos + gy2 * self.sin
        gx2 = -gy1 * self.sin + gy2 * self.cos
        return (xp.concatenate([gx1, gx2], axis=-1),)


def rope(x, cos, sin):
    """Applies Rotary Position Embedding to the input tensor."""
    return RoPE(cos, sin)(x)


class MultiHeadAttention(chainermin.Chain):
    """Multi-head causal self-attention (single matmul formulation)."""

    def __init__(self, num_heads, embd_size, head_size, dropout_ratio=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.dropout_ratio = dropout_ratio
        # 各ヘッド分の重みを 1 つの Linear に統合
        init = initializers.Normal(0.02)
        self.key = L.Linear(embd_size, embd_size, nobias=True, initialW=init)
        self.query = L.Linear(embd_size, embd_size, nobias=True, initialW=init)
        self.value = L.Linear(embd_size, embd_size, nobias=True, initialW=init)
        self.proj = L.Linear(embd_size, embd_size, nobias=True, initialW=init)
        self._cache = None
        self._cache_key = None
        self._cache_len = 0

    def _get_cache(self, T, dtype):
        key = (dtype, self.xp)
        if self._cache_key != key or self._cache_len < T:
            # 逐次生成時の再構築を抑えるため 2 のべき乗で確保
            max_len = 1 << (T - 1).bit_length()
            half_d = self.head_size // 2
            inv_freq = self.xp.exp(
                -math.log(10000.0) * self.xp.arange(0, half_d, dtype=np.float32) / half_d
            )
            t = self.xp.arange(max_len, dtype=np.float32)
            freqs = self.xp.outer(t, inv_freq)[None, None, :, :]
            cos = self.xp.cos(freqs).astype(dtype, copy=False)
            sin = self.xp.sin(freqs).astype(dtype, copy=False)
            # causal_mask = self.xp.triu(
            #     self.xp.ones((1, 1, max_len, max_len), dtype=bool), k=1
            # )
            self._cache = (
                cos,
                sin,
                # causal_mask,
            )
            self._cache_key = key
            self._cache_len = max_len
        cos, sin = self._cache
        return (
            cos[:, :, :T, :],
            sin[:, :, :T, :],
            # causal_mask[:, :, :T, :T],
        )

    def __call__(self, x):
        dtype = x.data.dtype
        B, T, _ = x.shape
        H = self.num_heads
        d = self.head_size

        # (B, T, H*d) = (B, T, embd_size)
        q = self.query(x, n_batch_axes=2)
        k = self.key(x, n_batch_axes=2)
        v = self.value(x, n_batch_axes=2)

        # (B, T, H, d) -> (B, H, T, d)
        q = q.reshape(B, T, H, d).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, H, d).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, H, d).transpose(0, 2, 1, 3)

        # RoPE の適用
        cos, sin = self._get_cache(T, dtype)
        q = rope(q, cos, sin)
        k = rope(k, cos, sin)

        # # (B, H, T, d) @ (B, H, d, T) -> (B, H, T, T)
        # attn = F.batch_matmul(q, k.transpose(0, 1, 3, 2)) / np.sqrt(d, dtype=dtype)
        # attn = F.where(causal_mask, -np.inf, attn)
        # attn = F.softmax(attn, axis=-1)
        #
        # # (B, H, T, T) @ (B, H, T, d) -> (B, H, T, d)
        # out = F.batch_matmul(attn, v)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # (B, H, T, d) -> (B, T, H*d) = (B, T, embd_size)
        out = out.transpose(0, 2, 1, 3).reshape(B, T, -1)
        out = self.proj(out, n_batch_axes=2)
        out = F.dropout(out, ratio=self.dropout_ratio)
        return out


class FeedForward(chainermin.Chain):
    """SwiGLU feed-forward network."""

    def __init__(self, embd_size, dropout_ratio=0.1):
        super().__init__()
        hidden_size = int(4 * embd_size * 2 / 3)
        self.dropout_ratio = dropout_ratio
        init = initializers.Normal(0.02)
        self.w_gate = L.Linear(embd_size, hidden_size, nobias=True, initialW=init)
        self.w_up = L.Linear(embd_size, hidden_size, nobias=True, initialW=init)
        self.w_down = L.Linear(hidden_size, embd_size, nobias=True, initialW=init)

    def __call__(self, x):
        gate = F.silu(self.w_gate(x, n_batch_axes=2))
        up = self.w_up(x, n_batch_axes=2)
        x = self.w_down(gate * up, n_batch_axes=2)
        x = F.dropout(x, ratio=self.dropout_ratio)
        return x


class DecoderBlock(chainermin.Chain):
    """Decoder block: causal self-attention followed by feed-forward."""

    def __init__(self, num_heads, embd_size, dropout_ratio=0.1):
        super().__init__()
        head_size = embd_size // num_heads
        assert head_size * num_heads == embd_size, "embd_size must be divisible by num_heads"
        self.sa = MultiHeadAttention(num_heads, embd_size, head_size, dropout_ratio=dropout_ratio)
        self.ffwd = FeedForward(embd_size, dropout_ratio=dropout_ratio)
        self.ln1 = L.LayerNormalization(embd_size)
        self.ln2 = L.LayerNormalization(embd_size)

    def __call__(self, x):
        x = x + self.sa(self.ln1(x, n_batch_axes=2))
        x = x + self.ffwd(self.ln2(x, n_batch_axes=2))
        return x


class TransformerStack(chainermin.Chain):
    """Stack of causal Transformer blocks with final layer normalization."""

    def __init__(self, num_layers, num_heads, embd_size, dropout_ratio=0.1):
        super().__init__()
        self.num_layers = num_layers
        for idx in range(num_layers):
            setattr(self, f"block_{idx}", DecoderBlock(num_heads, embd_size, dropout_ratio))
        self.ln = L.LayerNormalization(embd_size)

    def __call__(self, x):
        for idx in range(self.num_layers):
            block = getattr(self, f"block_{idx}")
            x = block(x)
        return self.ln(x, n_batch_axes=2)
