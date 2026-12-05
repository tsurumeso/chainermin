import numpy
from ml_dtypes import bfloat16

from chainermin import backend, function


class EmbedIDFunction(function.FunctionNode):
    def forward(self, inputs):
        self.retain_inputs((0,))
        x, W = inputs
        self._w_shape = W.shape

        return (W[x],)

    def backward(self, inputs, grad_outputs):
        xp = backend.get_array_module(*grad_outputs)
        x = inputs[0]
        gy = grad_outputs[0]
        if xp is backend.cupy and gy.dtype == bfloat16:
            gW = xp.zeros(self._w_shape, dtype=numpy.float32)
            xp.add.at(gW, x, gy.astype(numpy.float32))
            return None, gW.astype(gy.dtype)
        gW = xp.zeros(self._w_shape, dtype=gy.dtype)
        xp.add.at(gW, x, gy)
        return None, gW


def embed_id(x, W):
    """Efficient linear function for one-hot input."""
    return EmbedIDFunction()(x, W)
