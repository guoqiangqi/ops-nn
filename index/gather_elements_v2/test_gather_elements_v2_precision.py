#!/usr/bin/env python3
"""
Precision evaluation for gather_elements_v2 operator on ascend950.
Uses torch.gather interface (底层走 aclnnGather → l0op::GatherElements RegBase 内核).

算子功能: gather(X, index, dim) - 按索引从输入张量的指定维度上聚集元素
公式: y[i_0,...,i_d,...] = x[i_0,...,index[i_0,...,i_d,...],...,i_{n-1}]
aclnn 接口: aclnnGatherGetWorkspaceSize(self, dim, index, out, ...)
950 调度路径: torch.gather → aclnnGather → l0op::GatherElements (RegBase)
  注意: 950 不走 GatherElementsV2（仅 910B/910_93 支持），950 走 GatherElements RegBase 内核
Python 调用: torch.gather(x, dim, index)  — torch_npu 自动分发到 NPU
"""

import torch
import torch_npu
import pytest
import numpy as np

SUPPORTED_DTYPES = [torch.float32, torch.float16, torch.bfloat16, torch.int32]

THRESHOLD = {
    torch.float32:  2**-13,
    torch.float16:  2**-10,
    torch.bfloat16: 2**-7,
    torch.int32:    0,
}

QUANT_DTYPE = True

TEST_SHAPES = [
    ("1D", "128 elements dim=0", (128,)),
    ("1D", "4096 elements dim=0", (4096,)),
    ("2D", "8x16 dim=0", (8, 16)),
    ("2D", "8x16 dim=1", (8, 16)),
    ("2D", "32x64 dim=0", (32, 64)),
    ("2D", "32x64 dim=1", (32, 64)),
    ("3D", "4x8x16 dim=0", (4, 8, 16)),
    ("3D", "4x8x16 dim=1", (4, 8, 16)),
    ("3D", "4x8x16 dim=2", (4, 8, 16)),
    ("4D", "2x4x8x4 dim=0", (2, 4, 8, 4)),
    ("4D", "2x4x8x4 dim=2", (2, 4, 8, 4)),
    ("4D", "2x4x8x4 dim=-1", (2, 4, 8, 4)),
]

BOUNDARY_VALUES = [
    ("index=0 (first element)", 0),
    ("index=1", 1),
    ("index=mid", 2),
    ("all same index", 1),
    ("index=max-1", 3),
]

BOUNDARY_SHAPE = (8, 16)


def is_npu_available():
    try:
        return torch.npu.is_available()
    except Exception:
        return False


@pytest.fixture(scope="module")
def device():
    if not is_npu_available():
        pytest.skip("NPU not available")
    return torch.device("npu:0")


def _make_x_data(shape, dtype, device):
    x = torch.arange(1, int(np.prod(shape)) + 1, dtype=torch.float32).reshape(shape)
    return x.to(dtype=dtype, device=device)


def _make_index(shape, x_shape, dim, device):
    dim_size = x_shape[dim]
    idx = torch.randint(0, dim_size, shape, dtype=torch.int64)
    return idx.to(device=device)


def _make_boundary_index(shape, x_shape, dim, value, device):
    dim_size = x_shape[dim]
    clamped = min(value, dim_size - 1)
    idx = torch.full(shape, clamped, dtype=torch.int64)
    return idx.to(device=device)


def _npu_call(x, index, dim):
    return torch.gather(x, dim, index)


def _cpu_reference(x, index, dim):
    x_f = x.cpu().float()
    idx_cpu = index.cpu().long()
    result = torch.gather(x_f, dim, idx_cpu)
    if x.dtype == torch.int32:
        return result.to(torch.int32)
    return result.to(x.dtype)


def _compute_metrics(npu_out, cpu_ref, dtype):
    npu_f = npu_out.cpu().float()
    ref_f = cpu_ref.float()
    abs_err = (npu_f - ref_f).abs()
    max_abs = abs_err.max().item()
    mean_abs = abs_err.mean().item()
    if dtype == torch.int32:
        return max_abs, mean_abs, 0.0, 0.0, 1.0
    rel_err = abs_err / (ref_f.abs() + 1e-7)
    mare = rel_err.max().item()
    mere = rel_err.mean().item()
    cos = torch.nn.functional.cosine_similarity(
        npu_f.flatten().unsqueeze(0), ref_f.flatten().unsqueeze(0)
    ).item()
    return max_abs, mean_abs, mare, mere, cos


class TestRegularShapes:

    @pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
    @pytest.mark.parametrize(
        "cat,desc,shape", TEST_SHAPES, ids=[f"{c}-{d}" for c, d, _ in TEST_SHAPES]
    )
    def test_shape(self, device, cat, desc, shape, dtype):
        thresh = THRESHOLD.get(dtype, 2**-10)
        dim_idx = desc.find("dim=")
        dim_val = int(desc[dim_idx + 4:].strip()) if dim_idx >= 0 else 0
        x = _make_x_data(shape, dtype, device)
        index = _make_index(shape, shape, dim_val, device)
        npu_result = _npu_call(x, index, dim_val)
        cpu_ref = _cpu_reference(x, index, dim_val)
        max_abs, mean_abs, mare, mere, cos = _compute_metrics(npu_result, cpu_ref, dtype)
        if dtype == torch.int32:
            assert max_abs == 0, \
                f"[{cat}] {desc} dtype={dtype} MaxAbsErr={max_abs:.2e} (int32: expect exact match)"
        else:
            assert mere < thresh and mare < 10 * thresh, \
                f"[{cat}] {desc} dtype={dtype} MERE={mere:.2e}(thr={thresh:.2e}) MARE={mare:.2e}(thr={10*thresh:.2e}) CosSim={cos:.10f}"


class TestBoundaryValues:

    @pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
    @pytest.mark.parametrize(
        "desc,value", BOUNDARY_VALUES, ids=[d for d, _ in BOUNDARY_VALUES]
    )
    def test_boundary(self, device, desc, value, dtype):
        thresh = THRESHOLD.get(dtype, 2**-10)
        x_shape = BOUNDARY_SHAPE
        dim = 0
        x = _make_x_data(x_shape, dtype, device)
        index = _make_boundary_index(x_shape, x_shape, dim, value, device)
        npu_result = _npu_call(x, index, dim)
        cpu_ref = _cpu_reference(x, index, dim)
        max_abs, mean_abs, mare, mere, cos = _compute_metrics(npu_result, cpu_ref, dtype)
        if dtype == torch.int32:
            assert max_abs == 0, \
                f"[Boundary] {desc} dtype={dtype} MaxAbsErr={max_abs:.2e} (int32: expect exact match)"
        else:
            assert mere < thresh and mare < 10 * thresh, \
                f"[Boundary] {desc} dtype={dtype} MERE={mere:.2e}(thr={thresh:.2e}) MARE={mare:.2e}(thr={10*thresh:.2e}) CosSim={cos:.10f}"


class TestDeterminism:

    @pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
    def test_determinism(self, device, dtype):
        shape = (8, 16)
        dim = 1
        x = _make_x_data(shape, dtype, device)
        index = _make_index(shape, shape, dim, device)
        results = []
        for _ in range(3):
            r = _npu_call(x, index, dim)
            results.append(r.clone())
        for i in range(1, len(results)):
            assert torch.equal(results[0], results[i]), \
                f"Determinism check failed: run 0 != run {i} for dtype={dtype}"


class TestNegativeDim:

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("dim", [-1, -2])
    def test_negative_dim(self, device, dtype, dim):
        thresh = THRESHOLD.get(dtype, 2**-10)
        shape = (4, 8, 16)
        x = _make_x_data(shape, dtype, device)
        index = _make_index(shape, shape, dim, device)
        npu_result = _npu_call(x, index, dim)
        cpu_ref = _cpu_reference(x, index, dim)
        max_abs, mean_abs, mare, mere, cos = _compute_metrics(npu_result, cpu_ref, dtype)
        assert mere < thresh and mare < 10 * thresh, \
            f"Negative dim={dim} dtype={dtype} MERE={mere:.2e} MARE={mare:.2e}"


class TestIndexSmallerThanX:

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_index_smaller_shape(self, device, dtype):
        thresh = THRESHOLD.get(dtype, 2**-10)
        x_shape = (8, 16)
        idx_shape = (4, 8)
        dim = 1
        x = _make_x_data(x_shape, dtype, device)
        index = _make_index(idx_shape, x_shape, dim, device)
        npu_result = _npu_call(x, index, dim)
        cpu_ref = _cpu_reference(x, index, dim)
        max_abs, mean_abs, mare, mere, cos = _compute_metrics(npu_result, cpu_ref, dtype)
        assert mere < thresh and mare < 10 * thresh, \
            f"Index smaller shape dtype={dtype} MERE={mere:.2e} MARE={mare:.2e}"
