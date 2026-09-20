"""Independent FastGeluV2 TestSpec for release-kernel validation."""

import numpy as np

__spec__ = {"fast_gelu_v2": "FastGeluV2TestSpec"}


def _compute_dtype(x):
    if x.dtype == np.float16 or x.dtype.name == "bfloat16":
        return np.float32
    return x.dtype


def fast_gelu_v2_golden(x, **kwargs):
    del kwargs
    output_dtype = x.dtype
    compute = x.astype(_compute_dtype(x))
    finite = np.isfinite(compute)
    result = np.empty_like(compute)

    finite_x = compute[finite]
    x_eps = finite_x + np.array(1.0e-12, dtype=compute.dtype)
    sign = x_eps / np.abs(x_eps)
    clipped = np.minimum(
        np.array(0.7071, dtype=compute.dtype) * np.abs(finite_x),
        np.array(1.769, dtype=compute.dtype),
    )
    inner = (
        np.array(-0.1444, dtype=compute.dtype)
        * np.square(clipped - np.array(1.769, dtype=compute.dtype))
        + np.array(0.5, dtype=compute.dtype)
    )
    result[finite] = finite_x * (sign * inner + np.array(0.5, dtype=compute.dtype))
    result[np.isposinf(compute)] = np.inf
    result[np.isneginf(compute) | np.isnan(compute)] = np.nan
    return [result.astype(output_dtype)]


def customize_inputs(x, **kwargs):
    del kwargs
    special = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, 1.0e-30, -1.0e-30], dtype=np.float32)
    x.reshape(-1)[: special.size] = special.astype(x.dtype)
    return (x,)


class FastGeluV2TestSpec:
    golden = fast_gelu_v2_golden
    customize_inputs = customize_inputs
    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
    }
