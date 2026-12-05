import numpy

import chainermin
from chainermin import backend, function, utils, variable


class Add(function.FunctionNode):
    def forward(self, x):
        y = utils.force_array(x[0] + x[1])
        return (y,)

    def backward(self, x, gy):
        return gy[0], gy[0]


class AddConstant(function.FunctionNode):
    def __init__(self, value):
        self.value = value

    def forward(self, x):
        y = utils.force_array(x[0] + self.value)
        return (y,)

    def backward(self, x, gy):
        return (gy[0],)


def add(lhs, rhs):
    """Element-wise addition."""
    if isinstance(rhs, variable.Variable):
        return Add()(lhs, rhs)
    return AddConstant(rhs)(lhs)


class Div(function.FunctionNode):
    def forward(self, x):
        self.retain_inputs()
        y = utils.force_array(x[0] / x[1])
        return (y,)

    def backward(self, x, gy):
        gx0 = gy[0] / x[1]
        return gx0, -x[0] * gx0 / x[1]


def div(lhs, rhs):
    """Element-wise true division."""
    if isinstance(rhs, variable.Variable):
        return Div()(lhs, rhs)
    return MulConstant(1.0 / rhs)(lhs)


class DivFromConstant(function.FunctionNode):
    def __init__(self, value):
        self.value = value

    def forward(self, x):
        self.retain_inputs()
        y = utils.force_array(self.value / x[0])
        return (y,)

    def backward(self, x, gy):
        return (-self.value * gy[0] / (x[0] ** 2),)


def rdiv(lhs, rhs):
    """Reflected element-wise true division (rhs / lhs)."""
    if isinstance(rhs, variable.Variable):
        return Div()(rhs, lhs)
    return DivFromConstant(rhs)(lhs)


class Mul(function.FunctionNode):
    def forward(self, x):
        self.retain_inputs()
        y = utils.force_array(x[0] * x[1])
        return (y,)

    def backward(self, x, gy):
        return x[1] * gy[0], x[0] * gy[0]


class MulConstant(function.FunctionNode):
    def __init__(self, value):
        self.value = value

    def forward(self, x):
        y = utils.force_array(x[0] * self.value)
        return (y,)

    def backward(self, x, gy):
        return (self.value * gy[0],)


def mul(lhs, rhs):
    """Element-wise multiplication."""
    if isinstance(rhs, variable.Variable):
        return Mul()(lhs, rhs)
    return MulConstant(rhs)(lhs)


class PowVarVar(function.FunctionNode):
    def forward(self, x):
        self.retain_inputs()
        y = utils.force_array(x[0] ** x[1])
        return (y,)

    def backward(self, x, gy):
        xp = backend.get_array_module(*x)
        gx0 = gy[0] * x[1] * x[0] ** (x[1] - 1)
        gx1 = gy[0] * xp.log(x[0]) * x[0] ** x[1]
        return gx0, gx1


class PowVarConst(function.FunctionNode):
    def __init__(self, value):
        self.value = value

    def forward(self, x):
        self.retain_inputs()
        y = utils.force_array(x[0] ** self.value)
        return (y,)

    def backward(self, x, gy):
        gx0 = gy[0] * self.value * x[0] ** (self.value - 1)
        return (gx0,)


def pow(lhs, rhs):
    """Element-wise exponentiation."""
    if numpy.isscalar(rhs):
        return PowVarConst(rhs)(lhs)
    return PowVarVar()(lhs, rhs)


class PowConstVar(function.FunctionNode):
    def __init__(self, value):
        self.value = value

    def forward(self, x):
        self.retain_inputs()
        y = utils.force_array(self.value ** x[0])
        return (y,)

    def backward(self, x, gy):
        xp = backend.get_array_module(*x)
        gx0 = gy[0] * xp.log(self.value) * self.value ** x[0]
        return (gx0,)


def rpow(lhs, rhs):
    """Reflected element-wise exponentiation (rhs ** lhs)."""
    if numpy.isscalar(rhs):
        return PowConstVar(rhs)(lhs)
    return PowVarVar()(rhs, lhs)


class Sub(function.FunctionNode):
    def forward(self, x):
        y = utils.force_array(x[0] - x[1])
        return (y,)

    def backward(self, x, gy):
        return gy[0], -gy[0]


class SubConstant(function.FunctionNode):
    def __init__(self, value):
        self.value = value

    def forward(self, x):
        y = utils.force_array(x[0] - self.value)
        return (y,)

    def backward(self, x, gy):
        return (gy[0],)


def sub(lhs, rhs):
    """Element-wise subtraction."""
    if isinstance(rhs, variable.Variable):
        return Sub()(lhs, rhs)
    return SubConstant(rhs)(lhs)


class SubFromConstant(function.FunctionNode):
    def __init__(self, value):
        self.value = value

    def forward(self, x):
        y = utils.force_array(self.value - x[0])
        return (y,)

    def backward(self, x, gy):
        return (-gy[0],)


def rsub(lhs, rhs):
    """Reflected element-wise subtraction (rhs - lhs)."""
    if isinstance(rhs, variable.Variable):
        return Sub()(rhs, lhs)
    return SubFromConstant(rhs)(lhs)


def matmul(self, rhs):  # lhs @ rhs
    """Matrix multiplication operator (lhs @ rhs)."""
    return chainermin.functions.matmul(self, rhs)


def rmatmul(self, rhs):  # rhs @ lhs
    """Reflected matrix multiplication operator (rhs @ lhs)."""
    return chainermin.functions.matmul(rhs, self)


def install_variable_arithmetics():
    """Bind arithmetic operators onto Variable."""
    variable.Variable.__add__ = add
    variable.Variable.__radd__ = add
    variable.Variable.__div__ = div
    variable.Variable.__truediv__ = div
    variable.Variable.__rdiv__ = rdiv
    variable.Variable.__rtruediv__ = rdiv
    variable.Variable.__mul__ = mul
    variable.Variable.__rmul__ = mul
    variable.Variable.__pow__ = pow
    variable.Variable.__rpow__ = rpow
    variable.Variable.__sub__ = sub
    variable.Variable.__rsub__ = rsub
    variable.Variable.__matmul__ = matmul
    variable.Variable.__rmatmul__ = rmatmul
