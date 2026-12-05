from chainermin import backend, function


class Sigmoid(function.FunctionNode):
    def forward(self, x):
        xp = backend.get_array_module(*x)
        self.y = xp.tanh(x[0] * 0.5) * 0.5 + 0.5
        return (self.y,)

    def backward(self, x, gy):
        return (gy[0] * self.y * (1 - self.y),)


def sigmoid(x):
    """Element-wise logistic sigmoid function."""
    return Sigmoid()(x)
