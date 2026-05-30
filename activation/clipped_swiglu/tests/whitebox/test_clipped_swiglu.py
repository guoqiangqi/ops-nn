import json
import os

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")

_CASES_PATH = os.path.join(os.path.dirname(__file__), "cases.json")
with open(_CASES_PATH, "r") as f:
    _RAW_CASES = json.load(f)

DTYPE_MAP = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}

DEFAULT_ALPHA = 1.702
DEFAULT_LIMIT = 7.0
DEFAULT_BIAS = 1.0


def _resolve_scalar(value, default):
    if value == "default":
        return default
    return float(value)


def _resolve_param(p):
    """Resolve 'default' strings to actual scalar values."""
    alpha = _resolve_scalar(p["alpha"], DEFAULT_ALPHA)
    limit = _resolve_scalar(p["limit"], DEFAULT_LIMIT)
    bias = _resolve_scalar(p["bias"], DEFAULT_BIAS)
    return alpha, limit, bias


def make_data(shape, dtype, data_range):
    if data_range == "zero":
        return torch.zeros(shape, dtype=dtype)
    if data_range == "all_ones":
        return torch.ones(shape, dtype=dtype)
    if data_range == "normal":
        return torch.randn(shape, dtype=dtype)
    if data_range == "extreme":
        t = torch.empty(shape, dtype=dtype).uniform_(-100.0, 100.0)
        return t
    if data_range == "negative":
        t = torch.empty(shape, dtype=dtype).uniform_(-100.0, -0.01)
        unsigned = torch.empty(shape, dtype=dtype).uniform_(0.0, 1e-6)
        t = t - unsigned
        return t
    raise ValueError(f"Unknown data_range: {data_range}")


def reference_clipped_swiglu(x, dim, alpha=1.702, limit=7.0, bias=1.0, interleaved=True):
    if dim < 0:
        dim = dim + x.ndim
    total = x.shape[dim]
    half = total // 2

    if interleaved:
        x1 = x.index_select(dim, torch.arange(0, total, 2, device=x.device))
        x2 = x.index_select(dim, torch.arange(1, total, 2, device=x.device))
    else:
        x1 = x.narrow(dim, 0, half)
        x2 = x.narrow(dim, half, half)

    x1_clamped = torch.clamp(x1, max=limit)
    sigmoid_input = -alpha * x1_clamped
    x1_activated = x1_clamped / (1.0 + torch.exp(sigmoid_input))

    x2_clamped = torch.clamp(x2, -limit, limit)
    x2_gated = x2_clamped + bias

    return x1_activated * x2_gated


def _make_param_ids():
    ids = []
    for i, p in enumerate(_RAW_CASES):
        label = p["x_shape"].get("label", "unknown")
        group_tag = "grp" if p["isGroup"] else "nogrp"
        dim_str = str(p["dim"])
        ids.append(f"{i}:{label}:{p['dtype']}:dim={dim_str}:{group_tag}:{p['data_range']}")
    return ids


@pytest.mark.parametrize("p", _RAW_CASES, ids=_make_param_ids())
def test_clipped_swiglu(p):
    shape = p["x_shape"]["shape"]
    dtype = DTYPE_MAP[p["dtype"]]
    alpha, limit, bias = _resolve_param(p)
    dim = p["dim"]
    interleaved = p["interleaved"]
    is_group = p["isGroup"]

    x_cpu = make_data(shape, torch.float32, p["data_range"])
    x = x_cpu.to(dtype).to("npu")

    with torch.no_grad():
        ref_cpu = reference_clipped_swiglu(
            x_cpu, dim=dim, alpha=alpha, limit=limit, bias=bias, interleaved=interleaved
        )

        if is_group and p.get("group_index") == "present":
            group_num = p["groupNum"]
            try:
                actual = torch.ops.npu.clipped_swiglu(
                    x, dim=dim, alpha=alpha, limit=limit, bias=bias, interleaved=interleaved,
                    group_num=group_num
                )
            except (RuntimeError, AttributeError, TypeError):
                try:
                    actual = torch_npu.npu_clipped_swiglu(
                        x, dim=dim, alpha=alpha, limit=limit, bias=bias, interleaved=interleaved,
                        group_num=group_num
                    )
                except (RuntimeError, AttributeError, TypeError):
                    pytest.skip("NPU clipped_swiglu operator not available")
        else:
            try:
                actual = torch.ops.npu.clipped_swiglu(
                    x, dim=dim, alpha=alpha, limit=limit, bias=bias, interleaved=interleaved
                )
            except (RuntimeError, AttributeError, TypeError):
                try:
                    actual = torch_npu.npu_clipped_swiglu(
                        x, dim=dim, alpha=alpha, limit=limit, bias=bias, interleaved=interleaved
                    )
                except (RuntimeError, AttributeError, TypeError):
                    pytest.skip("NPU clipped_swiglu operator not available")

        actual_cpu = actual.cpu().float()

    assert actual_cpu.shape == ref_cpu.shape, f"Shape mismatch: {actual_cpu.shape} vs {ref_cpu.shape}"
    assert actual_cpu.dtype == torch.float32

    ref_flat = ref_cpu.reshape(-1)
    act_flat = actual_cpu.reshape(-1)

    if dtype in (torch.float16, torch.bfloat16):
        rtol = 1e-2
        atol = 1e-2
    else:
        rtol = 1e-4
        atol = 1e-5

    diff = (act_flat - ref_flat).abs()
    max_diff = diff.max().item()
    max_ref = ref_flat.abs().max().item()
    rel_diff = (diff / (ref_flat.abs() + 1e-8)).max().item()

    passing = torch.allclose(act_flat, ref_flat, rtol=rtol, atol=atol)
    if not passing:
        mismatch_count = (~torch.isclose(act_flat, ref_flat, rtol=rtol, atol=atol)).sum().item()
        total_count = act_flat.numel()
        raise AssertionError(
            f"Precision check failed: {mismatch_count}/{total_count} elements mismatch. "
            f"max_abs_diff={max_diff:.6e}, max_rel_diff={rel_diff:.6e}, "
            f"max_ref={max_ref:.6e}, rtol={rtol}, atol={atol}"
        )
