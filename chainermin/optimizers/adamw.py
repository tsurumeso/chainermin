import math

import numpy

from chainermin import backend, optimizer


class AdamW(optimizer.Optimizer):
    """AdamW optimization algorithm with decoupled weight decay."""

    def __init__(
        self,
        alpha=0.001,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.01,
        loss_scale=1.0,
        max_grad_norm=None,
    ):
        super().__init__(loss_scale=loss_scale, max_grad_norm=max_grad_norm)
        self.alpha = alpha
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay

    def init_state(self, param, state):
        xp = backend.get_array_module(param.data)
        state["m"] = xp.zeros(param.data.shape, dtype=numpy.float32)
        state["v"] = xp.zeros(param.data.shape, dtype=numpy.float32)
        state["weight_decay"] = self.weight_decay
        if param.data.dtype != numpy.float32:
            state["master_param"] = param.data.astype(numpy.float32)

    def update_one(self, param, state, grad_scale=None):
        xp = backend.get_array_module(param.data)
        m, v = state["m"], state["v"]
        grad = self._prepare_grad(param, grad_scale)

        target = state.get("master_param", param.data)

        # 1. 1次・2次モーメントの更新
        m += (1 - self.beta1) * (grad - m)
        v += (1 - self.beta2) * (grad * grad - v)

        # 2. Weight Decay の適用
        if state["weight_decay"] != 0:
            target -= self.alpha * state["weight_decay"] * target

        # 3. Adam の移動ステップ適用
        target -= self.lr * m / (xp.sqrt(v) + self.eps)

        if "master_param" in state:
            param.data = target.astype(param.data.dtype)

    @property
    def lr(self):
        fix1 = 1.0 - self.beta1**self.t
        fix2 = 1.0 - self.beta2**self.t
        return self.alpha * math.sqrt(fix2) / fix1
