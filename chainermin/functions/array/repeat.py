from chainermin import backend, function


class Repeat(function.FunctionNode):
    def __init__(self, repeats, axis=None):
        self.repeats = repeats
        self.axis = axis

    def forward(self, inputs):
        (x,) = inputs
        xp = backend.get_array_module(x)
        self._in_shape = x.shape
        return (xp.repeat(x, self.repeats, axis=self.axis),)

    def backward(self, inputs, grad_outputs):
        (gy,) = grad_outputs
        if not isinstance(self.repeats, int):
            raise NotImplementedError("Repeat backward currently supports integer repeats only.")
        if self.axis is None:
            gx = gy.reshape(-1, self.repeats).sum(axis=1).reshape(self._in_shape)
        else:
            axis = self.axis % len(self._in_shape)
            shape = self._in_shape[: axis + 1] + (self.repeats,) + self._in_shape[axis + 1 :]
            gx = gy.reshape(shape).sum(axis=axis + 1)
        return (gx,)


def repeat(x, repeats, axis=None):
    """Repeat elements of a variable along the given axis."""
    return Repeat(repeats, axis=axis)(x)
