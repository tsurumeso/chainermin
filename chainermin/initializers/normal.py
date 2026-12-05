import numpy

from chainermin import initializer


class Normal(initializer.Initializer):
    """Initializes an array with a normal distribution."""

    def __init__(self, scale=1.0, dtype=None):
        self.scale = scale
        super().__init__(dtype)

    def __call__(self, array):
        array[...] = numpy.random.normal(0.0, self.scale, size=array.shape)
        return array


class HeNormal(initializer.Initializer):
    """Initializes an array with He normal scaling."""

    def __init__(self, scale=1.0, dtype=None):
        self.scale = scale
        super().__init__(dtype)

    def __call__(self, array):
        fan_in, _ = initializer.get_fans(array.shape)
        s = self.scale * numpy.sqrt(2.0 / fan_in)
        Normal(s, dtype=self.dtype)(array)
