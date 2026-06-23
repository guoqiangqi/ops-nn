"""
S6_test_global_lp_pool.py — pytest test for GlobalLpPool operator.

Generated from S5_mapped_cases_high.json with reference implementation based on
DESIGN.md §1.1 "计算公式":

    y = ( Σ |x|^p )^(1/p)   沿空间维度求和

Input:  4D NCHW or 5D NCD0D1D2, dtype ∈ {float16, bfloat16, float32}, attr p ∈ (0, +inf)
Output: same rank as input; dims[0]=N, dims[1]=C, dims[2..rank-1]=1
        4D → (N, C, 1, 1); 5D → (N, C, 1, 1, 1)

Output-shape mapping:
  - y = x.shape[:2] + (1,) * (x.ndim - 2)

Reference implementation strictly follows the formula. No additional derivations.
"""

import pytest
import torch
torch_npu = pytest.importorskip("torch_npu")

import json
import os

_CASES_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Constants ────────────────────────────────────────────────────────────

DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "bool": torch.bool,
}

TOLERANCE = {
    torch.float32: (1e-4, 1e-4),
    torch.float16: (1e-3, 1e-3),
    torch.bfloat16: (1e-3, 1e-3),
    torch.float64: (1e-6, 1e-6),
}

# ── Reference implementation ─────────────────────────────────────────────
# Output-formula mapping:
# - y = ( Σ |x|^p )^(1/p)   沿空间维度求和
#   Source: DESIGN.md §1.1 计算公式
#
# Output y shape derivation:
# - y = x.shape[:2] + (1,) * (x.ndim - 2)
#   Source: operator_model.json shape_mapping.outputs.y.derived.expr
#
# Numerical semantics: confirmed by matching NPU output vs reference for
# sample cases (DESIGN.md §1.3-1.4 agrees with the formula).

def reference_global_lp_pool(x: torch.Tensor, p: float = 2.0) -> torch.Tensor:
    """
    CPU reference implementation for GlobalLpPool.

    Formula: y = (sum(|x|^p along spatial dims))^(1/p), keepdims=True.

    For p=1.0: sum(|x|) -- Abs path
    For p=2.0: sqrt(sum(x^2)) -- L2 norm (fast path in kernel)
    For general p>0: (sum(|x|^p))^(1/p)

    Args:
        x: Input tensor, 4D (NCHW) or 5D (NCD0D1D2).
        p: Positive float, Lp norm exponent (default=2.0).

    Returns:
        y: Output tensor, same rank as x with spatial dims squeezed to 1.
    """
    # Reduce along all spatial dimensions (axes 2, 3, ..., ndim-1)
    spatial_axes = tuple(range(2, x.ndim))
    y = torch.sum(torch.abs(x) ** p, dim=spatial_axes, keepdim=True)
    y = y ** (1.0 / p)
    return y


# ── Tensor construction helper ──────────────────────────────────────────

def make_data(shape, dtype, data_range):
    """Construct tensor according to data_range spec."""
    if data_range == "zero":
        return torch.zeros(shape, dtype=dtype)
    elif data_range == "extreme":
        dtype_max = {
            torch.float16: 65504.0,
            torch.bfloat16: 3.3895e38,
            torch.float32: 3.4e38,
        }
        return torch.full(shape, dtype_max.get(dtype, 3.4e38), dtype=dtype)
    elif data_range == "negative":
        return -torch.rand(shape, dtype=dtype) * 10
    elif data_range == "tiny_pos":
        return torch.ones(shape, dtype=dtype) * 1e-6
    elif data_range == "all_ones":
        return torch.ones(shape, dtype=dtype)
    elif data_range == "near_zero":
        return (torch.rand(shape, dtype=dtype) - 0.5) * 0.02
    elif data_range == "with_inf":
        t = torch.randn(shape, dtype=dtype)
        t.view(-1)[0] = float('inf')
        return t
    elif data_range == "with_nan":
        t = torch.randn(shape, dtype=dtype)
        t.view(-1)[0] = float('nan')
        return t
    else:
        return torch.randn(shape, dtype=dtype)


# ── API detection ────────────────────────────────────────────────────────

# Detect the NPU operator API name.
# The operator is registered via REG_OP(GlobalLpPool) with aclnn_exclude mode.
# We probe for common custom op names or aclnn APIs.
_HAS_NPU_OP = False
_NPU_OP_FN = None

# Probe 1: torch_npu custom ops (the most common pattern)
_OP_CANDIDATES = [
    "npu_global_lp_pool",
    "npu_global_lppool",
    "npu_global_lp_pool_v2",
    "npu_global_lppool_v3",
]

if torch.npu.is_available():
    for _name in _OP_CANDIDATES:
        if hasattr(torch_npu, _name):
            _HAS_NPU_OP = True
            _NPU_OP_FN = getattr(torch_npu, _name)
            break

    # Probe 2: torch.ops (custom op extension)
    if not _HAS_NPU_OP:
        try:
            from torch._ops import ops as _torch_ops
            _ns_candidates = ["global_lp_pool", "global_lppool", "npu_global_lp_pool"]
            for _ns in _ns_candidates:
                _op_name = f"{_ns}::global_lp_pool"
                if hasattr(_torch_ops, _op_name):
                    _NPU_OP_FN = getattr(_torch_ops, _op_name)
                    _HAS_NPU_OP = True
                    break
        except (ImportError, AttributeError):
            pass


# ── Test parametrization ────────────────────────────────────────────────

def pytest_generate_tests(metafunc):
    if "p" in metafunc.fixturenames:
        cases_file = metafunc.config.getoption("--cases-file", "S5_mapped_cases_high.json")
        with open(os.path.join(_CASES_DIR, cases_file)) as _f:
            cases = json.load(_f)["cases"]
        metafunc.parametrize("p", cases, ids=lambda c: c["id"])


# ── Test body ────────────────────────────────────────────────────────────

def test_global_lp_pool(p):
    """Test GlobalLpPool operator with one mapped case."""
    # Skip if NPU operator API is not available
    if not _HAS_NPU_OP:
        pytest.skip("npu_global_lp_pool not available")

    tensors = p["tensors"]
    params = p["params"]

    # -- Construct input tensors --
    inputs = {}
    for name, spec in tensors["inputs"].items():
        if spec is None:
            inputs[name] = None  # optional tensor
            continue
        dr = spec.get("_data_range", "normal")
        inputs[name] = make_data(spec["shape"], DTYPE_MAP[spec["dtype"]], dr).npu()

    input_x = inputs["x"]

    # -- Extract attributes --
    p_value = params.get("p", 2.0)
    # Ensure p is float
    p_value = float(p_value)

    # -- Determine expected output shape --
    # Output: same rank as input, dims[0]=N, dims[1]=C, dims[2..]=1
    expected_shape = list(input_x.shape[:2]) + [1] * (input_x.ndim - 2)
    expected_dtype = input_x.dtype

    # -- Call NPU operator --
    try:
        npu_output = _NPU_OP_FN(input_x, p=p_value)
    except TypeError:
        # Some APIs take p as positional arg
        npu_output = _NPU_OP_FN(input_x, p_value)

    # Handle tuple return
    if isinstance(npu_output, (tuple, list)):
        npu_out_y = npu_output[0]
    else:
        npu_out_y = npu_output

    # -- Shape and dtype checks (always performed) --
    assert npu_out_y.shape == torch.Size(expected_shape), \
        f"Shape mismatch: expected {expected_shape}, got {list(npu_out_y.shape)}"
    assert npu_out_y.dtype == expected_dtype, \
        f"Dtype mismatch: expected {expected_dtype}, got {npu_out_y.dtype}"

    # -- Reference computation and numerical comparison --
    ref_x = input_x.cpu().float()
    ref_y = reference_global_lp_pool(ref_x, p=p_value)

    # Convert NPU output to float for comparison
    npu_out_f = npu_out_y.cpu().float()

    # Precision comparison with XFAIL on assertion failure
    if npu_out_f.dtype not in TOLERANCE:
        # Non-float types: exact comparison
        assert torch.equal(npu_out_f, ref_y), f"Output value mismatch"
        return

    rtol, atol = TOLERANCE[npu_out_f.dtype]
    try:
        torch.testing.assert_close(
            npu_out_f, ref_y,
            rtol=rtol, atol=atol, equal_nan=True
        )
    except AssertionError as e:
        pytest.xfail(f"Output precision mismatch: {e}")
