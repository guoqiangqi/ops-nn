#!/usr/bin/env python3
"""
Precision evaluation for group_norm_silu_quant operator on ascend950.
Uses torch.ops.custom_ops.group_norm_silu_quant interface (via PyTorch binding .so).

算子功能: GroupNorm + Silu + Quant 融合算子
公式:
  GroupNorm: y = ((x - E[x]) / sqrt(Var[x] + eps)) * gamma + beta
  Silu: f(x) = x * sigmoid(x)
  Quant: out = round(x / quantScale)
aclnn 接口: aclnnGroupNormSiluQuantGetWorkspaceSize(...)
Python 调用: torch.ops.custom_ops.group_norm_silu_quant(x, gamma, beta, quant_scale, num_groups, eps, activate_silu)
"""

import os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
os.environ.setdefault('ASCEND_CUSTOM_OPP_PATH',
                      os.path.join(_PROJECT_ROOT, 'build_out', 'install', 'packages', 'vendors'))

import torch
import torch_npu
import pytest
import numpy as np

LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "pytorch", "build", "libcustom_ops_gnsq.so")
torch.ops.load_library(LIB_PATH)

SUPPORTED_DTYPES = [torch.float16, torch.bfloat16]

THRESHOLD = {
    torch.float32:  2**-13,
    torch.float16:  2**-10,
    torch.bfloat16: 2**-7,
}

QUANT_DTYPE = True

TEST_SHAPES = [
    ("3D", "2x32x64", (2, 32, 64)),
    ("3D", "4x16x128", (4, 16, 128)),
    ("4D", "2x32x8x8", (2, 32, 8, 8)),
    ("4D", "4x64x4x4", (4, 64, 4, 4)),
    ("4D", "1x16x16x16", (1, 16, 16, 16)),
    ("4D", "2x8x32x32", (2, 8, 32, 32)),
    ("4D", "2x32x16x16", (2, 32, 16, 16)),
    ("4D", "4x32x4x4", (4, 32, 4, 4)),
    ("5D", "2x16x4x4x4", (2, 16, 4, 4, 4)),
]

BOUNDARY_VALUES = [
    ("near_zero", 0.01),
    ("small_pos", 0.1),
    ("one", 1.0),
    ("large_pos", 10.0),
    ("negative", -1.0),
    ("large_neg", -10.0),
]

BOUNDARY_SHAPE = (2, 32, 8, 8)

NUM_GROUPS_LIST = [1, 2, 4, 8, 16, 32]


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


def _make_random(shape, dtype, device, low=-2.0, high=2.0):
    x = torch.rand(shape, dtype=torch.float32) * (high - low) + low
    return x.to(dtype=dtype, device=device)


def _make_constant(shape, value, dtype, device):
    x = torch.full(shape, float(value), dtype=torch.float32)
    return x.to(dtype=dtype, device=device)


def cpu_group_norm_silu_quant(x, gamma, beta, quant_scale, num_groups, eps, activate_silu):
    x_f = x.float()
    N, C = x_f.shape[0], x_f.shape[1]
    orig_shape = x_f.shape
    spatial_dims = orig_shape[2:]
    D = max(1, x_f.numel() // (N * C))

    x_flat = x_f.reshape(N, num_groups, C // num_groups, D)

    mean = x_flat.mean(dim=(2, 3), keepdim=True)
    var = x_flat.var(dim=(2, 3), unbiased=False, keepdim=True)
    rstd = 1.0 / torch.sqrt(var + eps)

    x_norm = (x_flat - mean) * rstd
    x_norm = x_norm.reshape(orig_shape)

    if gamma is not None:
        gamma_f = gamma.float().reshape(1, C, *([1] * len(spatial_dims)))
        x_norm = x_norm * gamma_f
    if beta is not None:
        beta_f = beta.float().reshape(1, C, *([1] * len(spatial_dims)))
        x_norm = x_norm + beta_f

    if activate_silu:
        x_norm = x_norm * torch.sigmoid(x_norm)

    if quant_scale is not None:
        qs = quant_scale.float()
        if qs.numel() == 1:
            out = torch.round(x_norm / qs.item())
        else:
            qs_expanded = qs.reshape(1, C, *([1] * len(spatial_dims)))
            out = torch.round(x_norm / qs_expanded)
        out = out.clamp(-128, 127).to(torch.int8)
    else:
        out = x_norm

    mean_out = mean.reshape(N, num_groups)
    rstd_out = rstd.reshape(N, num_groups)

    return out, mean_out, rstd_out


def npu_call(x, gamma, beta, quant_scale, num_groups, eps, activate_silu):
    return torch.ops.custom_ops.group_norm_silu_quant(
        x, gamma, beta, quant_scale, num_groups, eps, activate_silu)


def cpu_ref(x, gamma, beta, quant_scale, num_groups, eps, activate_silu, dtype):
    gamma_cpu = gamma.cpu() if gamma is not None else None
    beta_cpu = beta.cpu() if beta is not None else None
    qs_cpu = quant_scale.cpu() if quant_scale is not None else None
    out, mean_out, rstd_out = cpu_group_norm_silu_quant(
        x.cpu(), gamma_cpu, beta_cpu, qs_cpu, num_groups, eps, activate_silu)
    return out, mean_out.to(dtype), rstd_out.to(dtype)


def _compute_metrics(npu_out, cpu_ref_out, dtype):
    if npu_out.dtype == torch.int8:
        match = torch.equal(npu_out.cpu(), cpu_ref_out)
        max_abs = 0 if match else (npu_out.cpu().float() - cpu_ref_out.float()).abs().max().item()
        mean_abs = 0.0 if match else (npu_out.cpu().float() - cpu_ref_out.float()).abs().mean().item()
        mare = 0.0 if match else 1.0
        mere = 0.0 if match else 1.0
        cos = 1.0 if match else 0.0
        return max_abs, mean_abs, mare, mere, cos
    npu_f = npu_out.cpu().float()
    ref_f = cpu_ref_out.float()
    abs_err = (npu_f - ref_f).abs()
    max_abs = abs_err.max().item()
    mean_abs = abs_err.mean().item()
    rel_err = abs_err / (ref_f.abs() + 1e-7)
    mare = rel_err.max().item()
    mere = rel_err.mean().item()
    cos = torch.nn.functional.cosine_similarity(
        npu_f.flatten().unsqueeze(0), ref_f.flatten().unsqueeze(0)
    ).item()
    return max_abs, mean_abs, mare, mere, cos


class TestRegularShapes:

    @pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
    @pytest.mark.parametrize("cat,desc,shape", TEST_SHAPES,
                             ids=[f"{c}-{d}" for c, d, _ in TEST_SHAPES])
    def test_shape(self, device, cat, desc, shape, dtype):
        C = shape[1]
        num_groups = min(8, C)
        if C % num_groups != 0:
            num_groups = 1

        x = _make_random(shape, dtype, device)
        gamma = torch.ones(C, dtype=dtype, device=device)
        beta = torch.zeros(C, dtype=dtype, device=device)
        quant_scale = torch.tensor([0.01], dtype=torch.float32, device=device)

        npu_out, npu_mean, npu_rstd = npu_call(x, gamma, beta, quant_scale, num_groups, 1e-5, True)
        cpu_out, cpu_mean, cpu_rstd = cpu_ref(x, gamma, beta, quant_scale, num_groups, 1e-5, True, dtype)

        max_abs, mean_abs, mare, mere, cos = _compute_metrics(npu_out, cpu_out, dtype)
        assert max_abs <= 1, \
            f"[{cat}] {desc} dtype={dtype} MaxAbsErr={max_abs:.2e} (quantized int8: expect MaxAbsErr <= 1)"

        thresh = THRESHOLD.get(dtype, 2**-10)
        _, _, mare_m, mere_m, cos_m = _compute_metrics(npu_mean, cpu_mean, dtype)
        assert mere_m < thresh and mare_m < 10 * thresh, \
            f"[{cat}] {desc} mean dtype={dtype} MERE={mere_m:.2e} MARE={mare_m:.2e}"

        _, _, mare_r, mere_r, cos_r = _compute_metrics(npu_rstd, cpu_rstd, dtype)
        assert mere_r < thresh and mare_r < 10 * thresh, \
            f"[{cat}] {desc} rstd dtype={dtype} MERE={mere_r:.2e} MARE={mare_r:.2e}"


class TestBoundaryValues:

    @pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
    @pytest.mark.parametrize("desc,value", BOUNDARY_VALUES,
                             ids=[d for d, _ in BOUNDARY_VALUES])
    def test_boundary(self, device, desc, value, dtype):
        shape = BOUNDARY_SHAPE
        C = shape[1]
        num_groups = 8

        x = _make_constant(shape, value, dtype, device)
        gamma = torch.ones(C, dtype=dtype, device=device)
        beta = torch.zeros(C, dtype=dtype, device=device)
        quant_scale = torch.tensor([0.01], dtype=torch.float32, device=device)

        npu_out, npu_mean, npu_rstd = npu_call(x, gamma, beta, quant_scale, num_groups, 1e-5, True)
        cpu_out, cpu_mean, cpu_rstd = cpu_ref(x, gamma, beta, quant_scale, num_groups, 1e-5, True, dtype)

        max_abs, mean_abs, mare, mere, cos = _compute_metrics(npu_out, cpu_out, dtype)
        assert max_abs <= 1, \
            f"[Boundary] {desc} dtype={dtype} MaxAbsErr={max_abs:.2e} (quantized int8: expect exact match)"


class TestNumGroups:

    @pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
    @pytest.mark.parametrize("num_groups", NUM_GROUPS_LIST,
                             ids=[f"g={g}" for g in NUM_GROUPS_LIST])
    def test_num_groups(self, device, dtype, num_groups):
        C = 32
        shape = (2, C, 8, 8)

        x = _make_random(shape, dtype, device)
        gamma = torch.ones(C, dtype=dtype, device=device)
        beta = torch.zeros(C, dtype=dtype, device=device)
        quant_scale = torch.tensor([0.01], dtype=torch.float32, device=device)

        npu_out, npu_mean, npu_rstd = npu_call(x, gamma, beta, quant_scale, num_groups, 1e-5, True)
        cpu_out, cpu_mean, cpu_rstd = cpu_ref(x, gamma, beta, quant_scale, num_groups, 1e-5, True, dtype)

        max_abs, _, _, _, _ = _compute_metrics(npu_out, cpu_out, dtype)
        assert max_abs <= 1, \
            f"[NumGroups] g={num_groups} dtype={dtype} MaxAbsErr={max_abs:.2e}"


class TestPerChannelQuantScale:

    @pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
    def test_per_channel_quant_scale(self, device, dtype):
        shape = (2, 32, 8, 8)
        C = 32
        num_groups = 8

        x = _make_random(shape, dtype, device)
        gamma = torch.ones(C, dtype=dtype, device=device)
        beta = torch.zeros(C, dtype=dtype, device=device)
        quant_scale = (torch.rand(C, dtype=torch.float32) * 1.0 + 0.001).to(device)

        npu_out, npu_mean, npu_rstd = npu_call(x, gamma, beta, quant_scale, num_groups, 1e-5, True)
        cpu_out, cpu_mean, cpu_rstd = cpu_ref(x, gamma, beta, quant_scale, num_groups, 1e-5, True, dtype)

        max_abs, _, _, _, _ = _compute_metrics(npu_out, cpu_out, dtype)
        assert max_abs <= 1, \
            f"[PerChannel] dtype={dtype} MaxAbsErr={max_abs:.2e}"


class TestNoGammaBeta:

    @pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
    def test_no_gamma_beta(self, device, dtype):
        shape = (2, 32, 8, 8)
        num_groups = 8

        x = _make_random(shape, dtype, device)
        quant_scale = torch.tensor([0.01], dtype=torch.float32, device=device)

        npu_out, npu_mean, npu_rstd = npu_call(x, None, None, quant_scale, num_groups, 1e-5, True)
        cpu_out, cpu_mean, cpu_rstd = cpu_ref(x, None, None, quant_scale, num_groups, 1e-5, True, dtype)

        max_abs, _, _, _, _ = _compute_metrics(npu_out, cpu_out, dtype)
        assert max_abs <= 1, \
            f"[NoGammaBeta] dtype={dtype} MaxAbsErr={max_abs:.2e}"


class TestDeterminism:

    @pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
    def test_determinism(self, device, dtype):
        shape = (2, 32, 8, 8)
        num_groups = 8

        x = _make_random(shape, dtype, device)
        gamma = torch.ones(32, dtype=dtype, device=device)
        beta = torch.zeros(32, dtype=dtype, device=device)
        quant_scale = torch.tensor([0.01], dtype=torch.float32, device=device)

        results = []
        for _ in range(3):
            out, mean_out, rstd_out = npu_call(x, gamma, beta, quant_scale, num_groups, 1e-5, True)
            results.append((out.clone(), mean_out.clone(), rstd_out.clone()))

        for i in range(1, len(results)):
            assert torch.equal(results[0][0], results[i][0]), \
                f"Determinism check failed: out run 0 != run {i} for dtype={dtype}"
            assert torch.equal(results[0][1], results[i][1]), \
                f"Determinism check failed: mean run 0 != run {i} for dtype={dtype}"
