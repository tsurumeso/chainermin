import math
import warnings

import numpy

from chainermin import backend


class Optimizer:
    """Base class for parameter optimizers."""

    def __init__(self, loss_scale=1.0, max_grad_norm=None):
        self.loss_scale = loss_scale
        self.max_grad_norm = max_grad_norm
        self.last_grad_norm = None
        self.skipped_steps = 0

    def setup(self, link):
        self.target = link
        self.t = 0
        self.states = {}
        self.prepare()

    def prepare(self):
        for name, param in self.target.namedparams():
            if name not in self.states:
                state = {}
                self.init_state(param, state)
                self.states[name] = state

    def init_state(self, param, state):
        pass

    def _compute_grad_norm(self):
        total_norm_sq = None
        for _, param in self.target.namedparams():
            if param.grad is None:
                continue
            xp = backend.get_array_module(param.data)
            grad = param.grad.astype(numpy.float32, copy=False).ravel()
            norm_sq = xp.vdot(grad, grad)
            total_norm_sq = norm_sq if total_norm_sq is None else (total_norm_sq + norm_sq)
        if total_norm_sq is None:
            return 0.0
        return math.sqrt(float(total_norm_sq)) / self.loss_scale

    def _prepare_grad(self, param, grad_scale=None):
        if grad_scale is None:
            grad_scale = 1.0 / self.loss_scale
        grad = param.grad.astype(numpy.float32, copy=False)
        if grad_scale != 1.0:
            grad = grad * grad_scale
        return grad

    def update(self):
        self.prepare()
        grad_norm = self._compute_grad_norm()
        self.last_grad_norm = grad_norm
        if not math.isfinite(grad_norm):
            self.skipped_steps += 1
            warnings.warn(
                f"Non-finite gradient detected (grad_norm={grad_norm}); "
                f"skipping optimizer step (skipped={self.skipped_steps}).",
                RuntimeWarning,
                stacklevel=2,
            )
            return False

        grad_scale = 1.0 / self.loss_scale
        if self.max_grad_norm is not None and grad_norm > self.max_grad_norm:
            grad_scale *= self.max_grad_norm / (grad_norm + 1e-6)

        self.t += 1
        for name, param in self.target.namedparams():
            if param.grad is None:
                continue
            self.update_one(param, self.states[name], grad_scale)
        return True

    def update_one(self, param, state, grad_scale=None):
        raise NotImplementedError()
