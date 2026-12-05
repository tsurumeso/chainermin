import numpy

from chainermin import optimizer


class SGD(optimizer.Optimizer):
    """Stochastic gradient descent optimizer."""

    def __init__(self, lr=0.01, loss_scale=1.0, max_grad_norm=None):
        super().__init__(loss_scale=loss_scale, max_grad_norm=max_grad_norm)
        self.lr = lr

    def init_state(self, param, state):
        if param.data.dtype != numpy.float32:
            state["master_param"] = param.data.astype(numpy.float32)

    def update_one(self, param, state, grad_scale=None):
        grad = self._prepare_grad(param, grad_scale)

        target = state.get("master_param", param.data)
        target -= self.lr * grad

        if "master_param" in state:
            param.data = target.astype(param.data.dtype)
