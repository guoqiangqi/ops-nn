"""
GemmSyrk golden spec for TTK (ops-test-kit).

GemmSyrk: C = alpha * (A @ A^T) + beta * C
  - a: (m, k) or (batch, m, k), fp16/bf16, ND
  - c: (m, m) or (batch, m, m), symmetric input, in-place input/output

The golden computes in float32 (matching the fp32 accumulator of the kernel)
and casts back to the input dtype.
"""
import numpy
import torch

__spec__ = {"gemm_syrk": "GemmSyrkTestSpec"}


def gemm_syrk_golden(a, c, alpha=1.0, beta=1.0, **kwargs):
    a_t = torch.from_numpy(numpy.ascontiguousarray(a)).float()
    c_t = torch.from_numpy(numpy.ascontiguousarray(c)).float()
    out = alpha * torch.matmul(a_t, a_t.transpose(-1, -2)) + beta * c_t
    return [out.to(torch.from_numpy(numpy.ascontiguousarray(a)).dtype).numpy()]


def gemm_syrk_customize_inputs(a, c, **kwargs):
    # The GemmSyrk contract requires c to be a symmetric matrix (the JI region
    # of the result is written as the transposed mirror of the IJ region).
    # Symmetrize the randomly generated c to satisfy it: c = (c + c^T) / 2.
    c_t = numpy.asarray(c)
    c_sym = (c_t + numpy.swapaxes(c_t, -1, -2)) / 2
    return (a, numpy.ascontiguousarray(c_sym))


class GemmSyrkTestSpec:
    golden = gemm_syrk_golden
    customize_inputs = gemm_syrk_customize_inputs
