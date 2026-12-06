import numpy

from chainermin import backend, function


class CosineDistance(function.FunctionNode):
    def __init__(self, eps=1e-8):
        self.eps = eps

    def forward(self, inputs):
        self.retain_inputs()
        a, b = inputs
        xp = backend.get_array_module(a, b)
        self._in_dtype = a.dtype

        # 数値安定性のため float32 でコサイン距離を計算
        a32 = a.astype(numpy.float32, copy=False)
        b32 = b.astype(numpy.float32, copy=False)
        dot = xp.sum(a32 * b32, axis=-1, keepdims=True)
        norm_a = xp.sqrt(xp.sum(a32 * a32, axis=-1, keepdims=True) + self.eps)
        norm_b = xp.sqrt(xp.sum(b32 * b32, axis=-1, keepdims=True) + self.eps)
        cos_sim = dot / (norm_a * norm_b)
        self._cache = (norm_a, norm_b, cos_sim)

        loss = xp.mean(1.0 - cos_sim).astype(self._in_dtype, copy=False)
        return (loss.reshape(()),)

    def backward(self, inputs, grad_outputs):
        a, b = inputs
        (gy,) = grad_outputs
        norm_a, norm_b, cos_sim = self._cache
        self._cache = None

        a32 = a.astype(numpy.float32, copy=False)
        b32 = b.astype(numpy.float32, copy=False)
        gy32 = gy.astype(numpy.float32, copy=False)
        n = cos_sim.size

        inv_ab = 1.0 / (norm_a * norm_b)
        ga = -(gy32 / n) * (b32 * inv_ab - a32 * (cos_sim / (norm_a * norm_a)))
        gb = -(gy32 / n) * (a32 * inv_ab - b32 * (cos_sim / (norm_b * norm_b)))
        return ga.astype(self._in_dtype, copy=False), gb.astype(self._in_dtype, copy=False)


def cosine_distance(a, b, eps=1e-8):
    """Computes mean cosine distance (1 - cosine_similarity) along the last axis."""
    return CosineDistance(eps=eps)(a, b)
