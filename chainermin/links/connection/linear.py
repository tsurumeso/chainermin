from chainermin import initializers, link
from chainermin.functions.connection import linear


class Linear(link.Link):
    """Linear (fully-connected) layer."""

    def __init__(self, in_size, out_size, nobias=False, initialW=None, initial_bias=None):
        super().__init__()
        W_initializer = initializers.HeNormal() if initialW is None else initialW
        self.add_param("W", (out_size, in_size), initializer=W_initializer)
        if nobias:
            self.b = None
        else:
            bias_initializer = initializers.Constant(0) if initial_bias is None else initial_bias
            self.add_param("b", out_size, initializer=bias_initializer)

    def __call__(self, x, n_batch_axes=1):
        return linear.linear(x, self.W, self.b, n_batch_axes=n_batch_axes)
