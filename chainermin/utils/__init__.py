import numpy


def force_array(x):
    """Convert a scalar to a 0-D NumPy array; return arrays unchanged."""
    if numpy.isscalar(x):
        return numpy.array(x)
    else:
        return x
