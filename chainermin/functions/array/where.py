from chainermin import backend, function


class Where(function.FunctionNode):
    def __init__(self, condition):
        self.condition = condition

    def forward(self, inputs):
        xp = backend.get_array_module(*inputs)
        x, y = inputs
        condition = self.condition
        return (xp.where(condition, x, y).astype(x.dtype, copy=False),)

    def backward(self, inputs, grad_outputs):
        xp = backend.get_array_module(*grad_outputs)
        gy0 = grad_outputs[0]
        gx = xp.where(self.condition, gy0, 0).astype(gy0.dtype, copy=False)
        gy = xp.where(self.condition, 0, gy0).astype(gy0.dtype, copy=False)
        return gx, gy


def where(condition, x, y):
    """Choose elements depending on condition."""
    return Where(condition)(x, y)
