import numpy
from ml_dtypes import bfloat16

from chainermin import backend, initializers, variable


class Link:
    """Base class for parameterized layers."""

    def __init__(self, **params):
        self._params = []
        self._xp = numpy
        for name, value in params.items():
            self.add_param(name, value.shape)

    @property
    def xp(self):
        return self._xp

    def add_param(self, name, shape, dtype=numpy.float32, initializer=None):
        if initializer is None:
            data = self._xp.full(shape, 0, dtype=dtype)
        else:
            data = initializers.generate_array(initializer, shape, dtype=dtype)
        grad = self._xp.zeros_like(data)
        var = variable.Variable(data, grad)
        self._params.append(name)
        self.__dict__[name] = var

    def params(self):
        for name in self._params:
            yield self.__dict__[name]

    def namedparams(self):
        for name in self._params:
            yield "/" + name, self.__dict__[name]

    def zerograds(self):
        for param in self.params():
            param.zerograd()

    def to_cpu(self):
        if self._xp is numpy:
            return
        for param in self.params():
            param.to_cpu()
        self._xp = numpy

    def to_gpu(self):
        if self._xp is backend.cupy:
            return
        for param in self.params():
            param.to_gpu()
        self._xp = backend.cupy

    def to_dtype(self, dtype):
        for param in self.params():
            param.to_dtype(dtype)


class Chain(Link):
    """Composable container of child Link objects."""

    def __init__(self, **links):
        super().__init__()
        self._children = []
        for name, link in links.items():
            self._children.append(name)
            self.__dict__[name] = link

    def __setattr__(self, name, value):
        if isinstance(value, Link):
            value.name = name
            self._children.append(name)
        super().__setattr__(name, value)

    def params(self):
        for name in self._children:
            yield from self.__dict__[name].params()

    def namedparams(self):
        for name in self._children:
            prefix = "/" + name
            for path, param in self.__dict__[name].namedparams():
                yield prefix + path, param

    def to_cpu(self):
        super().to_cpu()
        for name in self._children:
            self.__dict__[name].to_cpu()

    def to_gpu(self):
        super().to_gpu()
        for name in self._children:
            self.__dict__[name].to_gpu()

    def to_dtype(self, dtype):
        super().to_dtype(dtype)
        for name in self._children:
            self.__dict__[name].to_dtype(dtype)

    def save_npz(self, filename):
        params_dict = {}
        bf16_keys = []
        for path, param in self.namedparams():
            key = path.lstrip("/")
            data = param.data
            if hasattr(data, "get"):
                data = data.get()
            if data.dtype == bfloat16:
                data = data.view(numpy.uint16)
                bf16_keys.append(key)
            params_dict[key] = data

        if bf16_keys:
            params_dict["__bf16_keys__"] = numpy.array(bf16_keys)

        numpy.savez(filename, **params_dict)

    def load_npz(self, filename):
        with numpy.load(filename) as f:
            bf16_keys = set(f["__bf16_keys__"].tolist()) if "__bf16_keys__" in f else set()
            for path, param in self.namedparams():
                key = path.lstrip("/")
                if key in f:
                    loaded_data = f[key]
                    if key in bf16_keys:
                        loaded_data = loaded_data.view(bfloat16)
                    param.data = self._xp.array(loaded_data, dtype=param.data.dtype)
                else:
                    print(f"Warning: {key} not found in {filename}")
