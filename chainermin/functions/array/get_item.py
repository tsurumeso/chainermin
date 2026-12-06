from chainermin import backend, function


class GetItem(function.FunctionNode):
    def __init__(self, slices):
        self.slices = slices

    def forward(self, inputs):
        (x,) = inputs
        self._in_shape = x.shape
        return (x[self.slices],)

    def backward(self, inputs, grad_outputs):
        (gy,) = grad_outputs
        xp = backend.get_array_module(gy)
        gx = xp.zeros(self._in_shape, dtype=gy.dtype)
        gx[self.slices] = gy
        return (gx,)


def get_item(x, slices):
    """Extract elements from a variable using NumPy-style slicing."""
    return GetItem(slices)(x)
