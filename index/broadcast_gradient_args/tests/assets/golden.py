"""BroadcastGradientArgs TestSpec — golden for Kernel/GEIR and ACLNN paths.

The operator computes broadcast gradient indices: given two shape arrays x1 and x2
(1D int32/int64), outputs y1/y2 containing indices of dimensions that need
broadcasting (where the dimension size is 1 or the dimension doesn't exist).

Algorithm:
  1. Right-align x1 and x2 (pad shorter with implicit 1 on the left)
  2. For each position i in range(max(len(x1), len(x2))):
       y1 gets i if i >= len(x1) or x1[i] == 1
       y2 gets i if i >= len(x2) or x2[i] == 1
  3. If x1 == x2 exactly, both outputs are empty (no reduction needed)
"""

__spec__ = {
    "broadcast_gradient_args": "BroadcastGradientArgsTestSpec",
    "aclnnBroadcastGradientArgs": "AclnnBroadcastGradientArgsTestSpec",
}

import os
import numpy
import torch


_CASE_DATA = {
    "int32_standard": ([2, 1, 4, 1, 6], [2, 3, 1, 5, 1]),
    "int64_standard": ([2, 1, 4, 1, 6], [2, 3, 1, 5, 1]),
    "int32_x1_shorter": ([4, 1, 6], [2, 3, 1, 5, 1]),
    "int32_x2_shorter": ([2, 3, 1, 5, 1], [4, 1, 6]),
    "int32_scalar_vs_long": ([1], [2, 3, 4, 5, 6, 7, 8]),
    "int32_long_vs_scalar": ([2, 3, 4, 5, 6, 7, 8], [1]),
    "int32_all_equal": ([2, 3, 4], [2, 3, 4]),
    "int32_x1_all_ones": ([1, 1, 1], [2, 3, 4]),
    "int32_x2_all_ones": ([2, 3, 4], [1, 1, 1]),
    "int32_alternating": ([1, 2, 1, 2], [2, 1, 2, 1]),
    "int32_one_broadcast_each": ([2, 1, 4], [2, 3, 1]),
    "int32_single_broadcast": ([1], [5]),
    "int32_single_reverse": ([5], [1]),
    "int32_single_both_1": ([1], [1]),
    "int32_single_both_same": ([5], [5]),
    "int32_large_rank_8": ([2, 1, 3, 1, 4, 1, 5, 1], [2, 9, 3, 9, 4, 9, 5, 9]),
    "int64_large_rank_8": ([2, 1, 3, 1, 4, 1, 5, 1], [2, 9, 3, 9, 4, 9, 5, 9]),
    "int32_empty_both": ([], []),
    "int32_x1_empty_x2_not": ([], [2, 3]),
    "int32_x2_empty_x1_not": ([2, 3], []),
    "int32_extreme_int32_max": ([2147483647, 1], [2147483647, 3]),
    "int32_extreme_zero_dim": ([0, 1], [0, 3]),
    "int32_extreme_neg_equal": ([-1, 1], [-1, 3]),
    "int64_extreme_int64_max": ([9223372036854775807, 1], [9223372036854775807, 3]),
    "int32_extreme_large_dims": ([1000000, 1, 2000000], [1000000, 500000, 1]),
    "int32_mixed_extreme": ([2147483647, 1, 0, 1], [2147483647, 5, 0, 1]),
    "int32_both_ones_same_pos": ([1, 2, 1], [1, 2, 1]),
    "int64_large_values": ([1000000000, 1, 2000000000, 1, 3000000000], [1000000000, 5000000, 1, 6000000, 1]),
    "int32_x1_longer": ([2, 3, 4, 2], [1, 2]),
}

# Merge auto-generated 100-case data
try:
    from case_data_100 import _CASE_DATA_100
except Exception:
    import importlib.util, os

    _p = os.path.join(os.path.dirname(__file__), "case_data_100.py")
    _spec = importlib.util.spec_from_file_location("case_data_100", _p)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    _CASE_DATA_100 = _mod._CASE_DATA_100
_CASE_DATA.update(_CASE_DATA_100)

# Merge auto-generated 200-case data
try:
    from case_data_200 import _CASE_DATA_200
except Exception:
    import importlib.util, os

    _p2 = os.path.join(os.path.dirname(__file__), "case_data_200.py")
    _spec2 = importlib.util.spec_from_file_location("case_data_200", _p2)
    _mod2 = importlib.util.module_from_spec(_spec2)
    _spec2.loader.exec_module(_mod2)
    _CASE_DATA_200 = _mod2._CASE_DATA_200
_CASE_DATA.update(_CASE_DATA_200)

# Merge auto-generated 500-case data
try:
    from case_data_500 import _CASE_DATA_500
except Exception:
    import importlib.util, os

    _p3 = os.path.join(os.path.dirname(__file__), "case_data_500.py")
    _spec3 = importlib.util.spec_from_file_location("case_data_500", _p3)
    _mod3 = importlib.util.module_from_spec(_spec3)
    _spec3.loader.exec_module(_mod3)
    _CASE_DATA_500 = _mod3._CASE_DATA_500
_CASE_DATA.update(_CASE_DATA_500)


def _lookup_case_data(testcase_name, prefix):
    key = testcase_name
    if key.startswith(prefix):
        key = key[len(prefix) :]
    return _CASE_DATA.get(key)


def _tf_broadcast_gradient_args(x1_list, x2_list, dtype_str):
    """Call TensorFlow as the reference implementation.

    Args:
        x1_list, x2_list: Python lists of integers.
        dtype_str: 'int32' or 'int64'.

    Returns:
        (y1_list, y2_list) as Python lists.
    """
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf

    tf_dtype = tf.int32 if "int32" in dtype_str else tf.int64
    t1 = tf.constant(x1_list, dtype=tf_dtype)
    t2 = tf.constant(x2_list, dtype=tf_dtype)
    r0, r1 = tf.raw_ops.BroadcastGradientArgs(s0=t1, s1=t2)
    return r0.numpy().tolist(), r1.numpy().tolist()


def _strip_padding(arr):
    """Remove left-padding 1s from a shape array.

    The framework pads shorter arrays to max_len with 1s on the left.
    Golden/customize_inputs need the original (unpadded) data.
    """
    vals = arr.tolist() if hasattr(arr, "tolist") else list(arr)
    while len(vals) > 1 and vals[0] == 1:
        # Only strip if the original was shorter — but we can't know that.
        # Actually we must NOT strip 1s that are real data.
        # The padding scheme: pad with 1 on the left. But 1 is also a valid value.
        # Solution: we DON'T strip in golden. TF handles padded 1s correctly
        # because broadcast rules treat 1 as "no constraint".
        break
    return vals


def _pad_to_max_len(arr_vals, target_len, pad_value=1):
    """Left-pad a list to target_len with pad_value."""
    vals = list(arr_vals)
    while len(vals) < target_len:
        vals.insert(0, pad_value)
    return vals


def _compute_broadcast_gradient_args(x1_list, x2_list, dtype_str="int32"):
    """Core algorithm — delegates to TensorFlow reference implementation.

    Args:
        x1_list, x2_list: Python lists of integers (shape arrays).
        dtype_str: 'int32' or 'int64'.

    Returns:
        (y1_indices, y2_indices) as Python lists.
    """
    return _tf_broadcast_gradient_args(x1_list, x2_list, dtype_str)


def _gen_valid_broadcast_pair(x1_len, x2_len, dtype, data_range, distribution="uniform"):
    """Generate a random (x1, x2) pair that satisfies broadcast rules.

    Both arrays are returned at their original lengths (unpadded).
    The kernel's CopyInputAndPad handles left-padding with 1s.

    Broadcast rule: right-aligned, each position must be equal or at least one is 1.

    Strategy:
      1. Generate x1 randomly at x1_len.
      2. For each position in x2 (right-aligned), randomly choose:
         - copy value from x1 (guarantees equality)
         - set to 1 (guarantees broadcast via 1)
      3. Return x1 at x1_len and x2 at x2_len (both unpadded).
    """
    from ttk.utilities.data import RandomData

    low, high = (data_range[0], data_range[1]) if data_range else (None, None)

    if x1_len == 0 and x2_len == 0:
        return [numpy.array([], dtype=dtype), numpy.array([], dtype=dtype)]

    max_len = max(x1_len, x2_len)

    # Generate x1 at its actual length (no padding)
    x1_shape = (x1_len,) if x1_len > 0 else (0,)
    rd1 = RandomData(dtype, x1_shape, (low, high))
    x1_raw = rd1.generate(distribution)

    if x2_len == 0:
        return [numpy.array(x1_raw.tolist(), dtype=dtype), numpy.array([], dtype=dtype)]

    x2_vals = []
    x1_offset = max_len - x1_len
    x2_offset = max_len - x2_len

    for i in range(x2_len):
        x1_pos = (x2_offset + i) - x1_offset
        if x1_pos < 0 or x1_pos >= x1_len:
            x1_val = 1
        else:
            x1_val = int(x1_raw[x1_pos])
        if x1_val == 1:
            rd2 = RandomData(dtype, (1,), (low, high))
            x2_vals.append(int(rd2.generate(distribution)[0]))
        else:
            choice = numpy.random.random()
            if choice < 0.4:
                x2_vals.append(1)
            else:
                x2_vals.append(x1_val)

    return [numpy.array(x1_raw.tolist(), dtype=dtype), numpy.array(x2_vals, dtype=dtype)]


class BroadcastGradientArgsTestSpec:
    """Kernel / GEIR path — golden receives numpy.ndarray, returns numpy.ndarray."""

    def golden(x1, x2, **kwargs):
        y1, y2 = _compute_broadcast_gradient_args(x1.tolist(), x2.tolist(), str(x1.dtype))
        dtype = x1.dtype
        return [numpy.array(y1, dtype=dtype), numpy.array(y2, dtype=dtype)]

    def gen_input(shapes, dtypes, data_ranges, distribution="uniform", **kwargs):
        testcase_name = kwargs.get("testcase_name", "")
        data = _lookup_case_data(testcase_name, "bga_kern_")
        if data is not None:
            x1_vals, x2_vals = data
            dtype = dtypes[0]
            target_len = shapes[0][0] if shapes[0] else 0
            x1_padded = _pad_to_max_len(x1_vals, target_len)
            x2_padded = _pad_to_max_len(x2_vals, target_len)
            return [numpy.array(x1_padded, dtype=dtype), numpy.array(x2_padded, dtype=dtype)]
        target_len = shapes[0][0] if shapes[0] else 0
        x2_len = shapes[1][0] if shapes[1] else 0
        return _gen_valid_broadcast_pair(target_len, x2_len, dtypes[0], data_ranges[0], distribution)

    def customize_inputs(x1, x2, **kwargs):
        testcase_name = kwargs.get("testcase_name", "")
        data = _lookup_case_data(testcase_name, "bga_kern_")
        if data is not None:
            x1_vals, x2_vals = data
            target_len = x1.shape[0]
            dtype = x1.dtype
            x1_padded = _pad_to_max_len(x1_vals, target_len)
            x2_padded = _pad_to_max_len(x2_vals, target_len)
            x1 = numpy.array(x1_padded, dtype=dtype)
            x2 = numpy.array(x2_padded, dtype=dtype)
        return (x1, x2)

    tolerance = {
        "int32": {"standard": "binary_equal"},
        "int64": {"standard": "binary_equal"},
        "uint64": {"standard": "binary_equal"},
    }


class AclnnBroadcastGradientArgsTestSpec:
    """ACLNN path — golden receives torch.Tensor, returns torch.Tensor."""

    def golden(x1, x2, y1=None, y2=None, **kwargs):
        y1_out, y2_out = _compute_broadcast_gradient_args(x1.tolist(), x2.tolist(), str(x1.dtype))
        dtype = x1.dtype
        return [torch.tensor(y1_out, dtype=dtype), torch.tensor(y2_out, dtype=dtype)]

    def gen_input(shapes, dtypes, data_ranges, distribution="uniform", **kwargs):
        testcase_name = kwargs.get("testcase_name", "")
        data = _lookup_case_data(testcase_name, "bga_aclnn_")
        if data is not None:
            x1_vals, x2_vals = data
            dtype = dtypes[0]
            target_len = shapes[0][0] if shapes[0] else 0
            x1_padded = _pad_to_max_len(x1_vals, target_len)
            x2_padded = _pad_to_max_len(x2_vals, target_len)
            return [numpy.array(x1_padded, dtype=dtype), numpy.array(x2_padded, dtype=dtype)]
        target_len = shapes[0][0] if shapes[0] else 0
        x2_len = shapes[1][0] if shapes[1] else 0
        return _gen_valid_broadcast_pair(target_len, x2_len, dtypes[0], data_ranges[0], distribution)

    def customize_inputs(x1, x2, y1=None, y2=None, **kwargs):
        testcase_name = kwargs.get("testcase_name", "")
        data = _lookup_case_data(testcase_name, "bga_aclnn_")
        if data is not None:
            x1_vals, x2_vals = data
            target_len = x1.shape[0]
            x1_padded = _pad_to_max_len(x1_vals, target_len)
            x2_padded = _pad_to_max_len(x2_vals, target_len)
            src1 = torch.tensor(x1_padded, dtype=x1.dtype)
            src2 = torch.tensor(x2_padded, dtype=x2.dtype)
            x1.copy_(src1)
            x2.copy_(src2)
        return (x1, x2, y1, y2)

    tolerance = {
        "int32": {"standard": "binary_equal"},
        "int64": {"standard": "binary_equal"},
        "uint64": {"standard": "binary_equal"},
    }
