import math

import numpy
from ml_dtypes import bfloat16

from chainermin import backend, function

_ALPHA_ONE = numpy.array(1.0, dtype=numpy.float32)
_BETA_ZERO = numpy.array(0.0, dtype=numpy.float32)


def _bf16_batched_matmul(a, b):
    """Workaround for CuPy 14 batched matmul not supporting ml_dtypes.bfloat16."""
    from cupy.cuda import runtime as rt
    from cupy_backends.cuda.libs import cublas

    cp = backend.cupy
    batch_shape = numpy.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    a = cp.ascontiguousarray(cp.broadcast_to(a, batch_shape + a.shape[-2:]))
    b = cp.ascontiguousarray(cp.broadcast_to(b, batch_shape + b.shape[-2:]))
    m, k, n = a.shape[-2], a.shape[-1], b.shape[-1]
    c = cp.empty(batch_shape + (m, n), dtype=bfloat16)
    cublas.gemmStridedBatchedEx(
        cp.cuda.device.get_cublas_handle(),
        cublas.CUBLAS_OP_N,
        cublas.CUBLAS_OP_N,
        n,
        m,
        k,
        _ALPHA_ONE.ctypes.data,
        b.data.ptr,
        rt.CUDA_R_16BF,
        n,
        k * n,
        a.data.ptr,
        rt.CUDA_R_16BF,
        k,
        m * k,
        _BETA_ZERO.ctypes.data,
        c.data.ptr,
        rt.CUDA_R_16BF,
        n,
        m * n,
        math.prod(batch_shape),
        cublas.CUBLAS_COMPUTE_32F,
        cublas.CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    )
    return c


def _batched_matmul(xp, a, b):
    if xp is backend.cupy and a.dtype == bfloat16 and b.dtype == bfloat16 and a.ndim >= 3:
        return _bf16_batched_matmul(a, b)
    return xp.matmul(a, b)


class MatMul(function.FunctionNode):
    def forward(self, x):
        self.retain_inputs()
        xp = backend.get_array_module(*x)
        a, b = x
        y = xp.matmul(a, b)
        return (y,)

    def backward(self, inputs, grad_outputs):
        xp = backend.get_array_module(*inputs, *grad_outputs)
        a, b = inputs
        (gy,) = grad_outputs

        # dL/dA = G @ B^T -> (M, P) @ (P, N) -> (M, N)
        ga = xp.matmul(gy, b.T)
        # dL/dB = A^T @ G -> (N, M) @ (M, P) -> (N, P)
        gb = xp.matmul(a.T, gy)

        return ga, gb


def matmul(a, b):
    """Computes the matrix multiplication of two arrays."""
    return MatMul()(a, b)


class BatchMatMul(function.FunctionNode):
    def forward(self, x):
        self.retain_inputs()
        xp = backend.get_array_module(*x)
        a, b = x
        # np.matmul はバッチ次元に対して行列積を実行
        # a: (B, M, N), b: (B, N, P) -> y: (B, M, P)
        y = _batched_matmul(xp, a, b)
        return (y,)

    def backward(self, inputs, grad_outputs):
        xp = backend.get_array_module(*inputs, *grad_outputs)
        a, b = inputs
        (gy,) = grad_outputs

        # dL/da = gy @ b^T -> (B, M, P) @ (B, P, N) -> (B, M, N)
        ga = _batched_matmul(xp, gy, xp.swapaxes(b, -1, -2))

        # dL/db = a^T @ gy -> (B, N, M) @ (B, M, P) -> (B, N, P)
        gb = _batched_matmul(xp, xp.swapaxes(a, -1, -2), gy)

        return ga, gb


def batch_matmul(a, b):
    """Computes the batch matrix multiplication of two arrays."""

    return BatchMatMul()(a, b)
