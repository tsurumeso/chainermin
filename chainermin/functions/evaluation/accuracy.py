from chainermin import backend, function


class Accuracy(function.FunctionNode):
    def forward(self, inputs):
        xp = backend.get_array_module(*inputs)
        y, t = inputs
        pred = y.argmax(axis=1).reshape(t.shape)
        return (xp.asarray((pred == t).mean(), dtype=y.dtype),)


def accuracy(y, t):
    """Computes classification accuracy from logits and target labels."""
    return Accuracy()(y, t)
