"""
Constraints for aclnnAdaptiveMaxPool2D operator.

Constraint relationships:
  C1: output.dtype == input.dtype
  C2: indices.dtype == indicesDtype.value
  C3: output.dimensions == input.dimensions
  C4: indices.dimensions == output.dimensions
  C5: output.shape = input batch/channel dims + (H_out, W_out)
  C6: indices.shape == output.shape
  C7: input.shape = f(dimensions, _N, _C, _H_in, _W_in)
  C8: outputSize.value = [H_out, W_out] (positive integers)
"""

import random
from solver import solves, Candidates, SKIP, NOT_APPLICABLE


# ---------------------------------------------------------------------------
# C7: input.shape from dimensions and intermediate factors
# ---------------------------------------------------------------------------

@solves('input.shape', sources=['input.dimensions', '_N.value', '_C.value', '_H_in.value', '_W_in.value'])
def solve_input_shape(dimensions, N, C, H_in, W_in):
    if dimensions == 3:
        result = [C, H_in, W_in]
    else:
        result = [N, C, H_in, W_in]
    assert len(result) == dimensions, \
        f"input.shape length {len(result)} != dimensions {dimensions}"
    assert all(d >= 1 for d in result), \
        f"input.shape contains non-positive dim: {result}"
    return result


# ---------------------------------------------------------------------------
# C8: outputSize.value - target output spatial size
# ---------------------------------------------------------------------------

@solves('outputSize.value', sources=['_H_in.value', '_W_in.value', 'outputSize.value_range_int64'])
def solve_outputSize_value(H_in, W_in, value_range):
    """Generate outputSize [H_out, W_out] covering multiple scenarios:
       - downsample (H_out < H_in, W_out < W_in)
       - identity (H_out == H_in, W_out == W_in)
       - upsample (H_out > H_in, W_out > W_in)
       - mixed (one larger, one smaller)
       - global pooling (1, 1)
       - minimal input corner case
    """
    lo, hi = value_range[0] if isinstance(value_range[0], (list, tuple)) else value_range

    def _safe_randint(a, b):
        """randint that handles a > b by swapping."""
        if a > b:
            a, b = b, a
        return random.randint(a, b)

    scenario = random.random()

    if scenario < 0.15:
        # Global pooling
        H_out, W_out = 1, 1
    elif scenario < 0.30:
        # Identity mapping
        H_out, W_out = H_in, W_in
    elif scenario < 0.50:
        # Downsample: output <= input spatial dims
        h_hi = max(1, min(H_in, hi))
        w_hi = max(1, min(W_in, hi))
        H_out = _safe_randint(1, h_hi)
        W_out = _safe_randint(1, w_hi)
    elif scenario < 0.70:
        # Upsample: output >= input spatial dims
        h_lo = max(H_in, 1)
        h_hi_up = min(max(H_in * 4, H_in), hi)
        w_lo = max(W_in, 1)
        w_hi_up = min(max(W_in * 4, W_in), hi)
        H_out = _safe_randint(h_lo, max(h_lo, h_hi_up))
        W_out = _safe_randint(w_lo, max(w_lo, w_hi_up))
    elif scenario < 0.85:
        # Mixed: H_out > H_in, W_out < W_in
        h_lo = max(H_in, 1)
        h_hi_up = min(max(H_in * 3, H_in), hi)
        w_hi_dn = max(1, min(W_in, hi))
        H_out = _safe_randint(h_lo, max(h_lo, h_hi_up))
        W_out = _safe_randint(1, w_hi_dn)
    else:
        # Mixed: H_out < H_in, W_out > W_in
        h_hi_dn = max(1, min(H_in, hi))
        w_lo = max(W_in, 1)
        w_hi_up = min(max(W_in * 3, W_in), hi)
        H_out = _safe_randint(1, h_hi_dn)
        W_out = _safe_randint(w_lo, max(w_lo, w_hi_up))

    # Clamp to valid range [1, hi]
    H_out = max(1, min(H_out, hi))
    W_out = max(1, min(W_out, hi))

    assert H_out >= 1, f"H_out={H_out} must be >= 1"
    assert W_out >= 1, f"W_out={W_out} must be >= 1"
    return [H_out, W_out]


# ---------------------------------------------------------------------------
# C1: output.dtype == input.dtype
# ---------------------------------------------------------------------------

@solves('output.dtype', sources=['input.dtype'])
def solve_output_dtype(input_dtype):
    result = input_dtype
    assert result == input_dtype, \
        f"output.dtype {result} != input.dtype {input_dtype}"
    return result


# ---------------------------------------------------------------------------
# C2: indices.dtype == indicesDtype.value
# ---------------------------------------------------------------------------

@solves('indices.dtype', sources=['indicesDtype.value'])
def solve_indices_dtype(indicesDtype_value):
    result = indicesDtype_value
    assert result in ('int32', 'int64'), \
        f"indices.dtype {result} not in (int32, int64)"
    return result


# ---------------------------------------------------------------------------
# C3: output.dimensions == input.dimensions
# ---------------------------------------------------------------------------

@solves('output.dimensions', sources=['input.dimensions'])
def solve_output_dimensions(input_dimensions):
    result = input_dimensions
    assert result in (3, 4), \
        f"output.dimensions {result} not in (3, 4)"
    return result


# ---------------------------------------------------------------------------
# C4: indices.dimensions == output.dimensions
# ---------------------------------------------------------------------------

@solves('indices.dimensions', sources=['output.dimensions'])
def solve_indices_dimensions(output_dimensions):
    result = output_dimensions
    assert result in (3, 4), \
        f"indices.dimensions {result} not in (3, 4)"
    return result


# ---------------------------------------------------------------------------
# C5: output.shape = input batch/channel + (H_out, W_out)
# ---------------------------------------------------------------------------

@solves('output.shape', sources=['input.shape', 'outputSize.value'])
def solve_output_shape(input_shape, outputSize_value):
    H_out, W_out = outputSize_value[0], outputSize_value[1]
    if len(input_shape) == 3:
        # 3D: (C, H_out, W_out)
        C = input_shape[0]
        result = [C, H_out, W_out]
    else:
        # 4D: (N, C, H_out, W_out)
        N, C = input_shape[0], input_shape[1]
        result = [N, C, H_out, W_out]
    assert len(result) == len(input_shape), \
        f"output.shape ndim {len(result)} != input.shape ndim {len(input_shape)}"
    assert all(d >= 1 for d in result), \
        f"output.shape contains non-positive dim: {result}"
    return result


# ---------------------------------------------------------------------------
# C6: indices.shape == output.shape
# ---------------------------------------------------------------------------

@solves('indices.shape', sources=['output.shape'])
def solve_indices_shape(output_shape):
    result = list(output_shape)
    assert len(result) == len(output_shape), \
        f"indices.shape ndim {len(result)} != output.shape ndim {len(output_shape)}"
    return result
