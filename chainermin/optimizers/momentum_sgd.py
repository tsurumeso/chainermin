import numpy

from chainermin import backend, optimizer


class MomentumSGD(optimizer.Optimizer):
    """Stochastic gradient descent with momentum."""

    def __init__(self, lr=0.01, momentum=0.9, loss_scale=1.0, max_grad_norm=None):
        super().__init__(loss_scale=loss_scale, max_grad_norm=max_grad_norm)
        self.lr = lr
        self.momentum = momentum

    def init_state(self, param, state):
        xp = backend.get_array_module(param.data)
        state["v"] = xp.zeros(param.data.shape, dtype=numpy.float32)
        if param.data.dtype != numpy.float32:
            state["master_param"] = param.data.astype(numpy.float32)

    def update_one(self, param, state, grad_scale=None):
        v = state["v"]
        grad = self._prepare_grad(param, grad_scale)

        target = state.get("master_param", param.data)

        v *= self.momentum
        v -= self.lr * grad
        target += v

        if "master_param" in state:
            param.data = target.astype(param.data.dtype)
