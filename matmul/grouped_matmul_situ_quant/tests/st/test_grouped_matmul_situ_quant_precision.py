#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.openhuawei.com
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and limitations under the License.
# ----------------------------------------------------------------------------

"""Precision verification of grouped_matmul_situ_quant (torch_extension style).

Fusion under test (single launch, ascend950 / arch35):
    stage-1  MoE W4A8 grouped matmul (Blaze fixpipe-quant + perTokenScale, BF16 out)
    stage-2  Situ activation + per-row dynamic INT8 quant
             (port of vllm-ascend csrc/moe/dequant_situ_quant K3 BF16 dynamic mode)

GOLDEN = the two upstream operators' goldens chained:

  1. GMM part (baseline: ops-transformer gmm/grouped_matmul_swiglu_quant_v2 arch35,
     A8W4 WeightNZ; numerics identical to ops-tensor Blaze fixpipe-quant stack):
         acc[m, n]   = sum_k x[m, k] * w8[e, k, n]                (int32, exact)
         fix[m, n]   = fp16(acc_f32 * deqScaleF32[e, n])          (FixPipe M1, half)
         gmmOut[m,n] = bf16(fp32(fix) * perTokenScale[m])         (epilogue CAST_RINT)

  2. Situ + dynamic quant part (VERBATIM reference of vllm-ascend
     tests/e2e/nightly/single_node/ops/singlecard_ops/test_dequant_situ_quant.py,
     _kimi_k3_predequantized_reference):
         gate, up = gmmOut.float().chunk(2, dim=-1)               (activate_left=True)
         gate = beta * tanh(gate / beta) * sigmoid(gate)
         up   = linear_beta * tanh(up / linear_beta)              (skipped when <= 0)
         situ = gate * up
         scale = absmax(situ, dim=-1) / 127   (0 -> 1)
         y    = round(situ / scale).clamp(-128, 127).to(int8)

PRECISION STANDARD (STRICTLY matches dequant_situ_quant, see the vllm-ascend test):
         y      : torch.testing.assert_close(actual, expected, rtol=0,   atol=1)
         yScale : torch.testing.assert_close(actual, expected, rtol=5e-3, atol=1e-5)

Prerequisites:
  - CANN toolkit sourced (source <cann_path>/set_env.sh)
  - Operator built and installed:
        cd <ops-nn repo root>
        bash build.sh -R matmul/grouped_matmul_situ_quant -cu ascend950
  - Optional (wheel mode, preferred when available):
        cd torch_extension
        TORCH_EXTENSION_OPS=grouped_matmul_situ_quant python setup.py bdist_wheel
        pip install --force-reinstall dist/cann_ops_nn_*.whl

Business/performance shapes covered by the MX path (all E=14 / K=3584 / N=6144):
    totalM = 1 / 128 / 512 (default small-M sweep)
    totalM = 1024   (default matrix)
    totalM = 21504  (--large / GMSQ_RUN_LARGE=1)
    totalM = 25600  (--large / GMSQ_RUN_LARGE=1)
    totalM = 516096 (--full  / GMSQ_RUN_FULL=1, ~6 GB host RAM + ~6.4 GB NPU workspace)
    totalM = 512000 (--full  / GMSQ_RUN_FULL=1)

Usage:
        pytest -sv matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py
        # large business shapes (21504 / 25600):
        GMSQ_RUN_LARGE=1 pytest -sv <this file>
        # every business shape incl. 516096 / 512000:
        GMSQ_RUN_FULL=1 pytest -sv <this file>
        # standalone:
        python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py [--large|--full] [--only CASE]
        # compare the compatibility and low-latency paths (packing is outside timing):
        python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
            --benchmark --only business_decode_1024 --weight-path both
"""

import argparse
import os
import sys

import numpy as np
import torch

try:
    import pytest
except ImportError:  # standalone mode without pytest
    class _NoPytest:
        class mark:
            @staticmethod
            def parametrize(*args, **kwargs):
                def decorator(func):
                    return func
                return decorator

        @staticmethod
        def skip(reason):  # pragma: no cover - only reachable under pytest
            raise RuntimeError(reason)

    pytest = _NoPytest()

# ---------------------------------------------------------------------------
# Operator loading: wheel (cann_ops_nn.ops.matmul...) or local JIT fallback.
# ---------------------------------------------------------------------------

_OP_CALL = None


def _vendor_include_and_lib_dirs(cann_path):
    """Collect <vendor>/op_api/{include,lib} of every installed custom-op package."""
    include_dirs = []
    lib_dirs = []
    candidates = []
    env_paths = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
    for path in env_paths.split(os.pathsep):
        path = path.strip()
        if path and os.path.isdir(path):
            candidates.append(path)
    vendors_dir = os.path.join(cann_path, "opp", "vendors")
    if os.path.isdir(vendors_dir):
        for vendor in sorted(os.listdir(vendors_dir)):
            vendor_dir = os.path.join(vendors_dir, vendor)
            if os.path.isdir(vendor_dir):
                candidates.append(vendor_dir)
    for vendor_dir in candidates:
        inc = os.path.join(vendor_dir, "op_api", "include")
        if os.path.isdir(inc):
            include_dirs.append(inc)
        lib = os.path.join(vendor_dir, "op_api", "lib")
        if os.path.isdir(lib):
            lib_dirs.append(lib)
    return include_dirs, lib_dirs


def _jit_load_op_module():
    """JIT-compile the operator csrc (same flags as cann_ops_nn.op_builder.builder)."""
    import torch_npu  # noqa: F401  (also ensures the NPU runtime is initialized)

    from torch.utils.cpp_extension import load

    torch_npu_path = os.path.dirname(os.path.abspath(torch_npu.__file__))
    cann_path = os.environ.get("ASCEND_HOME_PATH", "")
    if not cann_path or not os.path.isdir(cann_path):
        cann_path = os.path.dirname(os.path.dirname(torch_npu_path))

    here = os.path.abspath(__file__)
    op_dir = os.path.dirname(os.path.dirname(os.path.dirname(here)))  # matmul/grouped_matmul_situ_quant
    repo_root = os.path.dirname(os.path.dirname(op_dir))              # ops-nn
    src = os.path.join(op_dir, "torch_extension", "csrc", "grouped_matmul_situ_quant.cpp")
    common_dir = os.path.join(repo_root, "torch_extension", "cann_ops_nn", "common")
    if not os.path.isfile(src):
        raise FileNotFoundError(f"operator csrc not found: {src}")

    vendor_inc, vendor_lib = _vendor_include_and_lib_dirs(cann_path)
    include_paths = vendor_inc + [
        os.path.join(cann_path, "include"),
        os.path.join(cann_path, "include", "aclnnop"),
        os.path.join(torch_npu_path, "include"),
        os.path.join(torch_npu_path, "include", "third_party", "hccl", "inc"),
        os.path.join(torch_npu_path, "include", "third_party", "acl", "inc"),
        os.path.join(torch_npu_path, "include", "third_party", "op-plugin"),
        common_dir,
    ]
    ldflags = [f"-L{lib}" for lib in vendor_lib] + [
        f"-L{os.path.join(cann_path, 'lib64')}",
        "-lascendcl",
        f"-L{os.path.join(torch_npu_path, 'lib')}",
        "-ltorch_npu",
    ]
    cflags = ["-O3", "-w", "-fPIC", "-std=c++17"]
    cflags.append("-D_GLIBCXX_USE_CXX11_ABI=" + ("1" if torch._C._GLIBCXX_USE_CXX11_ABI else "0"))

    return load(
        name="grouped_matmul_situ_quant",
        sources=[src],
        extra_include_paths=include_paths,
        extra_cflags=cflags,
        extra_ldflags=ldflags,
        verbose=False,
    )


def load_op():
    """Return callable(x, weight_carrier, deq_scale, per_token_scale, group_list,
    beta, linear_beta, activate_left, group_list_type, weight_dims) -> (y, y_scale)."""
    global _OP_CALL
    if _OP_CALL is not None:
        return _OP_CALL

    # 1) wheel mode: the packaged torch op (cann_ops_nn.ops.matmul.grouped_matmul_situ_quant)
    try:
        from cann_ops_nn.ops.matmul.grouped_matmul_situ_quant import grouped_matmul_situ_quant as wheel_op

        def wheel_call(x, weight_carrier, deq_scale, per_token_scale, group_list, beta, linear_beta,
                       activate_left, group_list_type, weight_dims):
            return wheel_op(x, weight_carrier, deq_scale, per_token_scale, group_list,
                            beta=beta, linear_beta=linear_beta, activate_left=activate_left,
                            group_list_type=group_list_type,
                            weight_dims=list(weight_dims) if weight_dims is not None else None)

        _OP_CALL = wheel_call
        return _OP_CALL
    except Exception:
        pass

    # 2) fallback: JIT compile the csrc against the local source tree
    module = _jit_load_op_module()

    def jit_call(x, weight_carrier, deq_scale, per_token_scale, group_list, beta, linear_beta,
                 activate_left, group_list_type, weight_dims):
        return module.grouped_matmul_situ_quant(x, weight_carrier, deq_scale, per_token_scale, group_list,
                                                beta, linear_beta, activate_left, group_list_type,
                                                weight_dims)

    _OP_CALL = jit_call
    return _OP_CALL


# ---------------------------------------------------------------------------
# Business-side input packing helpers (mirror of examples/arch35 C++ example).
# ---------------------------------------------------------------------------

def pack_int4_nz_carrier(w8: np.ndarray) -> torch.Tensor:
    """Pack logical int8 weights (E, K, N) into the legacy C0=64 KN-NZ int4 carrier.

    The carrier is the torch int32 5D tensor (E, n1, k2, 16, 8) with
    n1 = ceil(N/64), k2 = ceil(K/16). Slot layout (matching the kernel's
    ConvertNzTile read order and the C++ example):
        carrier[g, nb, kb, r, i]  <->  kk = kb*16 + r, nn = nb*64 + 8*i + j
    where nibble j of uint32 word i holds the int4 nibble of nn (low nibble for
    even j-byte position, i.e. byte b of word i covers nn = 8*i + 2*b and
    nn + 1). Values outside [K x N] are zero padded.
    """
    e, k, n = w8.shape
    n1 = (n + 63) // 64
    k2 = (k + 15) // 16
    padded = np.zeros((e, k2 * 16, n1 * 64), dtype=np.int8)
    padded[:, :k, :n] = w8
    # (E, K, N) -> (E, n1, k2, 16, 64): [g, kb, r, nb, c] -> [g, nb, kb, r, c]
    tiles = padded.reshape(e, k2, 16, n1, 64).transpose(0, 3, 1, 2, 4)
    tiles = np.ascontiguousarray(tiles.astype(np.uint8))
    lo = tiles[..., 0::2] & 0xF
    hi = tiles[..., 1::2] & 0xF
    nibbles = (lo | (hi << 4)).astype(np.uint8)  # (E, n1, k2, 16, 32) bytes
    carrier = nibbles.reshape(e, n1, k2, 16, 8, 4).view(np.uint32).reshape(e, n1, k2, 16, 8)
    return torch.from_numpy(carrier.astype(np.int32).copy())


def pack_int8_nz_carrier(w8: np.ndarray) -> torch.Tensor:
    """Pre-expand logical int4-range values into standard INT8 C0=32 KN-NZ.

    This is intended for model initialization/offline conversion. Keeping this
    carrier resident on NPU lets the fused inference kernel skip stage-0.
    """
    e, k, n = w8.shape
    n1 = (n + 31) // 32
    k2 = (k + 15) // 16
    padded = np.zeros((e, k2 * 16, n1 * 32), dtype=np.int8)
    padded[:, :k, :n] = w8
    tiles = padded.reshape(e, k2, 16, n1, 32).transpose(0, 3, 1, 2, 4)
    return torch.from_numpy(np.ascontiguousarray(tiles))


def encode_fixpipe_scale(scale_f32: np.ndarray) -> torch.Tensor:
    """Encode fp32 dequant scales into the 950 FixPipe uint64 convention.

    Low 32 bits hold the fp32 scale, bit 46 (0x4000 << 32) selects the M1
    quantization mode (FIXPIPE_SCALE_ONE = 0x000040003F800000ULL, ops-tensor UT
    test_gmm_fixpipe_quant). Returned as an int64 tensor of shape (E, 1, N).
    """
    bits = np.ascontiguousarray(scale_f32, dtype=np.float32).view(np.uint32).astype(np.uint64)
    encoded = (np.uint64(0x4000) << np.uint64(32)) | bits
    e, n = scale_f32.shape
    return torch.from_numpy(encoded.reshape(e, 1, n).astype(np.int64).copy())


def pack_mxfp4_zn_carrier(codes: np.ndarray) -> torch.Tensor:
    """Pack E2M1 nibble codes using the ops-tensor MX grouped-GMM ZN order."""
    e, k, n = codes.shape
    if k % 32 or n % 16:
        raise ValueError("MXFP4 ZN packing requires K%32==0 and N%16==0")
    # [E,K,N] -> [E,K/32,N/16,N0=16,K0=32], then pack adjacent K0 nibbles.
    zn = codes.reshape(e, k // 32, 32, n // 16, 16).transpose(0, 1, 3, 4, 2)
    lo = zn[..., 0::2] & np.uint8(0xF)
    hi = (zn[..., 1::2] & np.uint8(0xF)) << np.uint8(4)
    return torch.from_numpy(np.ascontiguousarray(lo | hi))


MX_FP8_E4M3_CODES = np.asarray([0x30, 0x38, 0xB8, 0x40], dtype=np.uint8)
MX_FP8_E4M3_VALUES = np.asarray([0.5, 1.0, -1.0, 2.0], dtype=np.float32)
MX_FP4_E2M1_VALUES = np.asarray(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def make_mxfp4_zn_carrier(e: int, k: int, n: int) -> torch.Tensor:
    """Generate deterministic component-native packed weights without retaining E*K*N codes."""
    packed = np.empty((e, k // 32, n // 16, 16, 16), dtype=np.uint8)
    kk = np.arange(k, dtype=np.uint16)[:, None]
    nn = np.arange(n, dtype=np.uint16)[None, :]
    for expert in range(e):
        codes = ((kk + nn + expert) & 0xF).astype(np.uint8)[None, ...]
        packed[expert] = pack_mxfp4_zn_carrier(codes).numpy()[0]
    return torch.from_numpy(packed)


def unpack_mxfp4_zn_expert(packed_expert: torch.Tensor, k: int, n: int) -> np.ndarray:
    """Inverse of pack_mxfp4_zn_carrier for one expert; returns logical nibble codes [K,N]."""
    raw = packed_expert.numpy()
    zn = np.empty((k // 32, n // 16, 16, 32), dtype=np.uint8)
    zn[..., 0::2] = raw & np.uint8(0xF)
    zn[..., 1::2] = raw >> np.uint8(4)
    return np.ascontiguousarray(zn.transpose(0, 3, 1, 2).reshape(k, n))


# ---------------------------------------------------------------------------
# Golden reference.
# ---------------------------------------------------------------------------

def gmm_stage_golden_block(x_blk, w8_expert_f32, scale_row, pts_blk):
    """One row-block of the stage-1 golden (see module docstring).

    x_blk: (B, K) int8 numpy; w8_expert_f32: (K, N) float32 (exact int values);
    scale_row: (N,) float32; pts_blk: (B,) float32. Returns (B, N) float32.
    """
    k = x_blk.shape[1]
    if k * 128 * 8 < 2.0 ** 24:
        # Every partial sum is an integer bounded by K * |x| * |w| < 2**24, so the
        # fp32 SGEMM (any summation order) reproduces the exact int32 accumulator.
        acc = x_blk.astype(np.float32) @ w8_expert_f32
    else:
        acc = x_blk.astype(np.float64) @ w8_expert_f32.astype(np.float64)
    acc = np.round(acc)
    if not np.all(np.abs(acc) < 2.0 ** 24):
        raise AssertionError("GMM accumulator exceeds the fp32-exact integer range; shrink the test data")
    fix = (acc.astype(np.float32) * scale_row[None, :]).astype(np.float16)  # FixPipe M1 -> half
    if not np.all(np.isfinite(fix)):
        # The hardware FixPipe saturates on fp16 overflow while numpy yields inf;
        # keep test data inside the exact-overlap regime instead.
        raise AssertionError("FixPipe fp16 overflow in golden; shrink deq_scale or the test data")
    return fix.astype(np.float32) * pts_blk[:, None].astype(np.float32)


def situ_quant_reference(x_bf16, beta, linear_beta, activate_left):
    """dequant_situ_quant golden (K3 BF16 dynamic mode), copied VERBATIM from
    vllm-ascend tests/.../test_dequant_situ_quant.py::_kimi_k3_predequantized_reference,
    extended with the activate_left / linear_beta<=0 switches the aclnn exposes."""
    gate, up = x_bf16.float().chunk(2, dim=-1)
    if not activate_left:
        gate, up = up, gate
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    if linear_beta > 0:
        up = linear_beta * torch.tanh(up / linear_beta)
    situ = gate * up
    scale = situ.abs().amax(dim=-1) / 127.0
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    y = torch.round(situ / scale.unsqueeze(-1)).clamp(-128, 127).to(torch.int8)
    return y, scale


def fused_golden(x, w8, scale_f32, per_token_scale, group_list, beta, linear_beta, activate_left,
                 row_block=4096):
    """Chain the two upstream goldens: GMM stage -> Situ dynamic-quant stage."""
    m, k = x.shape
    e = w8.shape[0]
    n = w8.shape[2]
    offsets = np.concatenate([[0], np.cumsum(group_list)]).astype(np.int64)
    if offsets[-1] != m:
        raise ValueError(f"group_list sum {offsets[-1]} != totalM {m}")

    y_golden = np.empty((m, n // 2), dtype=np.int8)
    scale_golden = np.empty(m, dtype=np.float32)
    for expert in range(e):
        r0, r1 = int(offsets[expert]), int(offsets[expert + 1])
        if r1 <= r0:
            continue
        w8_f32 = w8[expert].astype(np.float32)  # exact integers in fp32
        scale_row = scale_f32[expert]
        for b0 in range(r0, r1, row_block):
            b1 = min(b0 + row_block, r1)
            gmm = gmm_stage_golden_block(x[b0:b1], w8_f32, scale_row, per_token_scale[b0:b1])
            gmm_bf16 = torch.from_numpy(gmm).to(torch.bfloat16)  # epilogue CAST_RINT
            y_blk, scale_blk = situ_quant_reference(gmm_bf16, beta, linear_beta, activate_left)
            y_golden[b0:b1] = y_blk.numpy()
            scale_golden[b0:b1] = scale_blk.numpy()
    return torch.from_numpy(y_golden), torch.from_numpy(scale_golden)


# ---------------------------------------------------------------------------
# Test matrix.
# ---------------------------------------------------------------------------

BETA = 4.0
LINEAR_BETA = 25.0
K3_LOCAL_EXPERTS = 14
BUSINESS_K = 3584
BUSINESS_N = 6144


def _business_group_list(m, e=K3_LOCAL_EXPERTS):
    base = m // e
    rem = m - base * e
    return [base + 1 if i < rem else base for i in range(e)]


# (name, E, M, K, N, groups, beta, linear_beta, activate_left, data_style)
STANDARD_CASES = [
    ("example_small", 2, 8, 256, 64, [4, 4], BETA, LINEAR_BETA, True, "cpp_example"),
    ("single_expert", 1, 16, 256, 64, [16], BETA, LINEAR_BETA, True, "random"),
    ("single_row", 1, 1, 256, 64, [1], BETA, LINEAR_BETA, True, "random"),
    ("empty_experts", 4, 16, 256, 64, [0, 8, 0, 8], BETA, LINEAR_BETA, True, "random"),
    ("uneven_groups", 3, 37, 512, 128, [3, 30, 4], BETA, LINEAR_BETA, True, "random"),
    ("m_tail_baseM", 2, 300, 512, 256, [256, 44], BETA, LINEAR_BETA, True, "random"),
    ("linear_beta_off", 2, 32, 256, 64, [16, 16], BETA, 0.0, True, "random"),
    ("activate_right", 2, 32, 256, 64, [16, 16], BETA, LINEAR_BETA, False, "random"),
    ("wide_n_3072", 4, 64, 1792, 3072, [16, 16, 16, 16], BETA, LINEAR_BETA, True, "random"),
    # ---- business shapes (single-op spec: Grouped_matmul 1024/3584;14,3584,6144 ...
    #      -> DequantSituQuant 1024,6144 -> y 1024,3072 + scale 1024) ----
    ("business_decode_1024", K3_LOCAL_EXPERTS, 1024, BUSINESS_K, BUSINESS_N,
     _business_group_list(1024), BETA, LINEAR_BETA, True, "random"),
]

# Business prefill shapes: 21504 = 14x1536 (even), 25600 = 14x(1829x8 + 1828x6).
LARGE_CASES = [
    ("business_prefill_21504", K3_LOCAL_EXPERTS, 21504, BUSINESS_K, BUSINESS_N,
     _business_group_list(21504), BETA, LINEAR_BETA, True, "random"),
    ("business_prefill_25600", K3_LOCAL_EXPERTS, 25600, BUSINESS_K, BUSINESS_N,
     _business_group_list(25600), BETA, LINEAR_BETA, True, "random"),
]

# Extreme prefill shapes: golden needs ~6 GB host RAM and a few minutes per case,
# the NPU side needs a ~6.4 GB workspace. Opt-in only.
FULL_CASES = [
    ("business_prefill_516096", K3_LOCAL_EXPERTS, 516096, BUSINESS_K, BUSINESS_N,
     _business_group_list(516096), BETA, LINEAR_BETA, True, "random"),
    ("business_prefill_512000", K3_LOCAL_EXPERTS, 512000, BUSINESS_K, BUSINESS_N,
     _business_group_list(512000), BETA, LINEAR_BETA, True, "random"),
]

# Small-M points from the performance sweep. They retain the complete business
# E/K/N instead of using a reduced precision matrix, so the MX path also sees
# the real weight/scale strides and many empty or tiny experts.
MX_SMALL_BUSINESS_CASES = [
    ("business_decode_1", K3_LOCAL_EXPERTS, 1, BUSINESS_K, BUSINESS_N,
     _business_group_list(1), BETA, LINEAR_BETA, True, "mx_exact"),
    ("business_decode_128", K3_LOCAL_EXPERTS, 128, BUSINESS_K, BUSINESS_N,
     _business_group_list(128), BETA, LINEAR_BETA, True, "mx_exact"),
    ("business_decode_512", K3_LOCAL_EXPERTS, 512, BUSINESS_K, BUSINESS_N,
     _business_group_list(512), BETA, LINEAR_BETA, True, "mx_exact"),
]


def _make_case_data(name, e, m, k, n, style, seed=2026):
    """Deterministic inputs: x int8, w8 int4-range int8, small positive scales."""
    if style == "cpp_example":
        # Mirrors examples/arch35/test_aclnn_grouped_matmul_situ_quant.cpp.
        x = (np.arange(m * k, dtype=np.int64) % 13 - 6).astype(np.int8).reshape(m, k)
        w8 = (np.arange(e * k * n, dtype=np.int64) % 7 - 3).astype(np.int8).reshape(e, k, n)
        scale = (0.005 + 0.001 * (np.arange(e * n, dtype=np.int64) % 5)).astype(np.float32).reshape(e, n)
        pts = (0.5 + 0.1 * np.arange(m, dtype=np.float32)).astype(np.float32)
        return x, w8, scale, pts

    # stable per-case seed (Python's hash() is randomized across processes)
    case_seed = seed + sum(ord(ch) for ch in name) * 131
    rng = np.random.default_rng(case_seed)
    # dtype=int8/int4-range generation avoids multi-GB int64 intermediates on the
    # extreme prefill shapes (516096 x 3584).
    x = rng.integers(-127, 128, size=(m, k), dtype=np.int8)
    w8 = rng.integers(-8, 8, size=(e, k, n), dtype=np.int8)
    scale = (0.0005 + 0.0015 * rng.random((e, n))).astype(np.float32)
    pts = (0.5 + rng.random(m)).astype(np.float32)
    return x, w8, scale, pts


def _is_ascend950():
    try:
        return torch.npu.is_available() and torch.npu.get_device_name().startswith("Ascend950")
    except Exception:
        return False


def _require_npu():
    try:
        import torch_npu  # noqa: F401
        return torch.npu.is_available()
    except Exception:
        return False


def _y_stats_chunked(actual, expected, row_chunk=16384):
    """Chunked y comparison for the extreme shapes: avoids multi-GB int32 diff
    intermediates (516096 x 3072 int8 -> int32 diff would be ~6.3 GB at once).
    Semantics identical to assert_close(rtol=0, atol=1)."""
    n = actual.shape[0]
    max_diff = 0
    n_bad = 0
    bad_rows = torch.zeros(n, dtype=torch.bool)
    for r0 in range(0, n, row_chunk):
        d = (actual[r0:r0 + row_chunk].int() - expected[r0:r0 + row_chunk].int()).abs()
        if d.numel() == 0:
            continue
        max_diff = max(max_diff, int(d.max()))
        bad = d > 1
        n_bad += int(bad.sum())
        bad_rows[r0:r0 + row_chunk] = bad.any(dim=1)
    return max_diff, n_bad, bad_rows


def _dump_mismatch(name, actual_y, expected_y, actual_scale, expected_scale, groups,
                   y_stats=None, max_dump=10):
    """Structured failure diagnostics.

    Reading guide:
      - bad rows concentrated in whole expert segments / contiguous bands
        -> stage-1 block coverage or the weight/scale expert offsets;
      - bad rows spread uniformly with small element diffs
        -> numeric path (fixpipe/activation) differences;
      - scale-only failures with y intact
        -> absmax element or the dynamic-quant scale rounding.
    """
    if y_stats is None:
        y_diff = (actual_y.int() - expected_y.int()).abs()
        bad = y_diff > 1
        max_diff = int(y_diff.max()) if y_diff.numel() else 0
        n_bad = int(bad.sum())
        bad_rows = bad.any(dim=1)
    else:
        max_diff, n_bad, bad_rows = y_stats
        bad = None
    print(f"[FAIL-DETAIL] {name}: y mismatch {n_bad}/{actual_y.numel()} elements "
          f"(max|diff|={max_diff})")
    offsets = np.concatenate([[0], np.cumsum(groups)]).astype(np.int64)
    for expert in range(len(groups)):
        r0, r1 = int(offsets[expert]), int(offsets[expert + 1])
        seg_bad = int(bad_rows[r0:r1].sum())
        if seg_bad:
            print(f"    expert {expert} rows[{r0}:{r1}]: {seg_bad} bad rows")
    if int(bad_rows.sum()):
        bad_row_indices = torch.nonzero(bad_rows).flatten()
        first_bad_row = int(bad_row_indices[0])
        last_bad_row = int(bad_row_indices[-1])
        print(f"    bad rows: {int(bad_rows.sum())}/{bad_rows.shape[0]} "
              f"(first={first_bad_row}, last={last_bad_row})")
        if bad_row_indices.numel() <= 64:
            print(f"    bad row indices: {bad_row_indices.tolist()}")
        # Element dump: the first bad row only (chunk-safe for the extreme shapes).
        row = actual_y[first_bad_row].int() - expected_y[first_bad_row].int()
        cols = torch.nonzero(row.abs() > 1)[:max_dump].flatten().tolist()
        for c in cols:
            print(f"    y[{first_bad_row},{c}] actual={int(actual_y[first_bad_row, c])} "
                  f"expected={int(expected_y[first_bad_row, c])} | "
                  f"scale actual={float(actual_scale[first_bad_row]):.6e} "
                  f"expected={float(expected_scale[first_bad_row]):.6e}")
    scale_tol = 5e-3 * expected_scale.abs() + 1e-5
    scale_bad = (actual_scale - expected_scale).abs() > scale_tol
    n_scale_bad = int(scale_bad.sum())
    print(f"[FAIL-DETAIL] {name}: scale mismatch {n_scale_bad}/{expected_scale.numel()}")
    if n_scale_bad:
        for r in torch.nonzero(scale_bad)[:max_dump].flatten().tolist():
            print(f"    scale[{r}] actual={float(actual_scale[r]):.6e} expected={float(expected_scale[r]):.6e} "
                  f"(rel err={(float(actual_scale[r]) - float(expected_scale[r])) / max(abs(float(expected_scale[r])), 1e-30):.3e})")


def run_case(case, preexpanded_weight=False):
    """Run one (name, E, M, K, N, groups, beta, linear_beta, activate_left, style) case."""
    name, e, m, k, n, groups, beta, linear_beta, activate_left, style = case
    weight_path = "pre-expanded-int8" if preexpanded_weight else "packed-int4"
    diagnostic_name = f"{name}:{weight_path}"
    assert sum(groups) == m and len(groups) == e and all(g >= 0 for g in groups), \
        f"{name}: invalid group list {groups}"
    assert n % 2 == 0, f"{name}: N must be even"

    x, w8, scale, pts = _make_case_data(name, e, m, k, n, style)
    weight_carrier = pack_int8_nz_carrier(w8) if preexpanded_weight else pack_int4_nz_carrier(w8)
    deq_scale = encode_fixpipe_scale(scale)
    group_list = torch.tensor(groups, dtype=torch.int64)

    op_call = load_op()
    y_npu, scale_npu = op_call(
        torch.from_numpy(x).npu(),
        weight_carrier.npu(),
        deq_scale.npu(),
        torch.from_numpy(pts).npu(),
        group_list.npu(),
        beta,
        linear_beta,
        activate_left,
        1,  # group_list_type: length
        (e, k, n),
    )
    actual_y = y_npu.cpu()
    actual_scale = scale_npu.cpu()

    assert tuple(actual_y.shape) == (m, n // 2), f"{name}: y shape {tuple(actual_y.shape)}"
    assert tuple(actual_scale.shape) == (m,), f"{name}: y_scale shape {tuple(actual_scale.shape)}"
    assert actual_y.dtype == torch.int8 and actual_scale.dtype == torch.float32

    expected_y, expected_scale = fused_golden(x, w8, scale, pts, groups, beta, linear_beta, activate_left)

    # ---- dequant_situ_quant precision standard (STRICT match) ----
    #   y: |actual - expected| <= 1 element-wise (rtol=0, atol=1)
    #   scale: rtol=5e-3, atol=1e-5
    scale_ok = not bool((((actual_scale - expected_scale).abs()) >
                         (5e-3 * expected_scale.abs() + 1e-5)).any())
    scale_rel_max = float(
        ((actual_scale - expected_scale).abs() / expected_scale.abs().clamp_min(1e-30)).max())

    if m <= 200_000:
        y_diff = (actual_y.int() - expected_y.int()).abs()
        y_max_diff = int(y_diff.max()) if y_diff.numel() else 0
        y_bad = int((y_diff > 1).sum())
        del y_diff
        if y_bad or not scale_ok:
            _dump_mismatch(diagnostic_name, actual_y, expected_y, actual_scale, expected_scale, groups)
        torch.testing.assert_close(actual_y, expected_y, rtol=0, atol=1)
    else:
        # Chunked path: assert_close's integer upcast would materialize a ~6.3 GB
        # int32 diff at once for 516096 x 3072. Same verdict, chunk-wise.
        y_max_diff, y_bad, bad_rows = _y_stats_chunked(actual_y, expected_y)
        if y_bad or not scale_ok:
            _dump_mismatch(diagnostic_name, actual_y, expected_y, actual_scale, expected_scale, groups,
                           y_stats=(y_max_diff, y_bad, bad_rows))
        if y_bad:
            raise AssertionError(
                f"{name}: y mismatch: {y_bad} elements exceed atol=1 (max|diff|={y_max_diff}); "
                f"dequant_situ_quant standard rtol=0/atol=1")
    torch.testing.assert_close(actual_scale, expected_scale, rtol=5e-3, atol=1e-5)

    print(f"[PASS] {name} ({weight_path}): E={e} M={m} K={k} N={n} | "
          f"y max|diff|={y_max_diff} (>1 count={y_bad}/{actual_y.numel()}) | "
          f"scale max rel err={scale_rel_max:.3e}")


def run_mx_case(case, row_chunk=4096):
    """Run MXFP8 x MXFP4 using raw FP8/E8M0 code carriers.

    The deterministic input repeats every four K values and every tested K is
    divisible by 64. Therefore every activation row is identical. Golden GMM
    is computed once per expert, while outputs are checked in row chunks so
    the 512k business cases do not create another multi-GB expected tensor.
    """
    name, e, m, k, n, groups, beta, linear_beta, activate_left, _ = case
    assert k % 64 == 0 and n % 64 == 0
    assert sum(groups) == m and len(groups) == e and all(g >= 0 for g in groups)

    x_codes = torch.from_numpy(np.resize(MX_FP8_E4M3_CODES, (m, k)).copy())
    weight_cpu = make_mxfp4_zn_carrier(e, k, n)
    scale_a = torch.full((m, k // 64, 2), 127, dtype=torch.uint8)
    scale_b = torch.full((e, n, k // 32), 127, dtype=torch.uint8)
    group_list = torch.tensor(groups, dtype=torch.int64)

    y_npu, scale_npu = load_op()(
        x_codes.npu(), weight_cpu.npu(), scale_b.npu(), scale_a.npu(), group_list.npu(),
        beta, linear_beta, activate_left, 1, (e, k, n),
    )
    assert tuple(y_npu.shape) == (m, n // 2)
    assert tuple(scale_npu.shape) == (m,)

    x_row = np.resize(MX_FP8_E4M3_VALUES, (1, k)).copy()
    offsets = np.concatenate(([0], np.cumsum(groups))).astype(np.int64)
    max_y_diff = 0
    max_scale_rel = 0.0
    for expert in range(e):
        r0, r1 = int(offsets[expert]), int(offsets[expert + 1])
        if r1 <= r0:
            continue
        weight_codes = unpack_mxfp4_zn_expert(weight_cpu[expert], k, n)
        weight_values = MX_FP4_E2M1_VALUES[weight_codes]
        gmm_row = torch.from_numpy(x_row @ weight_values).to(torch.bfloat16)
        y_ref, scale_ref = situ_quant_reference(gmm_row, beta, linear_beta, activate_left)
        del weight_codes, weight_values, gmm_row

        for begin in range(r0, r1, row_chunk):
            end = min(begin + row_chunk, r1)
            rows = end - begin
            actual_y = y_npu[begin:end].cpu()
            actual_scale = scale_npu[begin:end].cpu()
            expected_y = y_ref.expand(rows, -1)
            expected_scale = scale_ref.expand(rows)
            y_diff = (actual_y.int() - expected_y.int()).abs()
            max_y_diff = max(max_y_diff, int(y_diff.max()) if y_diff.numel() else 0)
            scale_rel = ((actual_scale - expected_scale).abs() /
                         expected_scale.abs().clamp_min(1e-30))
            max_scale_rel = max(max_scale_rel, float(scale_rel.max()) if scale_rel.numel() else 0.0)
            y_bad_mask = y_diff > 1
            scale_bad_mask = ((actual_scale - expected_scale).abs() >
                              (5e-3 * expected_scale.abs() + 1e-5))
            y_bad = int(y_bad_mask.sum())
            scale_bad = int(scale_bad_mask.sum())
            if y_bad or scale_bad:
                first_y = torch.nonzero(y_bad_mask.any(dim=1)).flatten()
                first_scale = torch.nonzero(scale_bad_mask).flatten()
                print(
                    f"[FAIL-DETAIL] {name}:MX expert={expert} rows=[{begin}:{end}) "
                    f"y_bad={y_bad}/{y_diff.numel()} max|diff|="
                    f"{int(y_diff.max()) if y_diff.numel() else 0} "
                    f"scale_bad={scale_bad}/{rows}"
                )
                if first_y.numel():
                    local_row = int(first_y[0])
                    bad_cols = torch.nonzero(y_bad_mask[local_row])[:10].flatten().tolist()
                    print(f"    first bad row={begin + local_row}, cols={bad_cols}")
                if first_scale.numel():
                    local_row = int(first_scale[0])
                    print(
                        f"    first bad scale row={begin + local_row}: "
                        f"actual={float(actual_scale[local_row]):.6e}, "
                        f"expected={float(expected_scale[local_row]):.6e}"
                    )
            torch.testing.assert_close(actual_y, expected_y, rtol=0, atol=1)
            torch.testing.assert_close(actual_scale, expected_scale, rtol=5e-3, atol=1e-5)

    print(f"[PASS] {name}:MXFP8xMXFP4 E={e} M={m} K={k} N={n} | "
          f"y max|diff|={max_y_diff} | scale max rel err={max_scale_rel:.3e}")


def benchmark_case(case, weight_paths, warmup=10, repeats=50):
    """Time steady-state launches with NPU events.

    Weight conversion and H2D copies intentionally happen before the event pair.
    This measures the inference call, and makes it explicit whether the measured
    carrier enters the packed-INT4 compatibility path or the pre-expanded-INT8
    low-latency path.
    """
    name, e, m, k, n, groups, beta, linear_beta, activate_left, style = case
    assert sum(groups) == m and len(groups) == e and all(g >= 0 for g in groups), \
        f"{name}: invalid group list {groups}"
    if warmup < 0 or repeats <= 0:
        raise ValueError(f"warmup must be >= 0 and repeats must be > 0, got {warmup}/{repeats}")

    x, w8, scale, pts = _make_case_data(name, e, m, k, n, style)
    x_npu = torch.from_numpy(x).npu()
    deq_scale_npu = encode_fixpipe_scale(scale).npu()
    pts_npu = torch.from_numpy(pts).npu()
    group_list_npu = torch.tensor(groups, dtype=torch.int64).npu()
    op_call = load_op()

    print(f"[BENCH] {name}: E={e} M={m} K={k} N={n}, warmup={warmup}, repeats={repeats}")
    for weight_path in weight_paths:
        preexpanded_weight = weight_path == "preexpanded-int8"
        weight_cpu = pack_int8_nz_carrier(w8) if preexpanded_weight else pack_int4_nz_carrier(w8)
        weight_npu = weight_cpu.npu()
        weight_mib = weight_cpu.numel() * weight_cpu.element_size() / (1024.0 * 1024.0)
        del weight_cpu

        def invoke():
            return op_call(
                x_npu,
                weight_npu,
                deq_scale_npu,
                pts_npu,
                group_list_npu,
                beta,
                linear_beta,
                activate_left,
                1,  # group_list_type: length
                (e, k, n),
            )

        result = None
        for _ in range(warmup):
            result = invoke()
        torch.npu.synchronize()
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            result = invoke()
        end.record()
        torch.npu.synchronize()
        latency_us = start.elapsed_time(end) * 1e3 / repeats
        # Keep the last outputs live until after synchronization.
        if result is None:
            raise AssertionError("benchmark produced no output")
        print(
            f"    {weight_path:>17}: {latency_us:9.3f} us | "
            f"dtype={weight_npu.dtype} shape={tuple(weight_npu.shape)} resident={weight_mib:.1f} MiB"
        )


# ---------------------------------------------------------------------------
# pytest entry points.
# ---------------------------------------------------------------------------

def _pytest_cases():
    cases = list(STANDARD_CASES)
    if os.environ.get("GMSQ_RUN_FULL", "0") == "1":
        return cases + LARGE_CASES + FULL_CASES
    if os.environ.get("GMSQ_RUN_LARGE", "0") == "1":
        cases += LARGE_CASES
    return cases


def _skip_reason():
    if not _require_npu():
        return "requires an NPU device with torch_npu"
    if not _is_ascend950():
        return "grouped_matmul_situ_quant ships arch35 kernels only (Ascend 950)"
    return None


@pytest.mark.parametrize("case", _pytest_cases(), ids=lambda c: c[0])
def test_grouped_matmul_situ_quant_precision(case):
    reason = _skip_reason()
    if reason is not None:
        pytest.skip(reason)
    run_case(case)


_PREEXPANDED_REGRESSION_NAMES = {
    "empty_experts",
    "m_tail_baseM",
    "linear_beta_off",
    "business_decode_1024",
}
_PREEXPANDED_REGRESSION_CASES = [
    case for case in STANDARD_CASES if case[0] in _PREEXPANDED_REGRESSION_NAMES
]


@pytest.mark.parametrize("case", _PREEXPANDED_REGRESSION_CASES, ids=lambda c: c[0])
def test_grouped_matmul_situ_quant_preexpanded_weight(case):
    """Precision regressions for the INT8 low-latency path.

    Cover the business decode shape plus the empty-expert, single-original-tile
    tail-split, M-tail, and linear_beta=0 boundaries that previously exposed
    precision problems in the shared GMM/Situ stages.
    """
    reason = _skip_reason()
    if reason is not None:
        pytest.skip(reason)
    run_case(case, preexpanded_weight=True)


_MX_REGRESSION_NAMES = {
    "empty_experts",
    "m_tail_baseM",
    "linear_beta_off",
    "business_decode_1024",
}


def _mx_cases():
    """MX regression cases plus every enabled business shape.

    21k/25k cases follow GMSQ_RUN_LARGE; 516k/512k follow GMSQ_RUN_FULL,
    matching the existing memory-safety policy of this test module.
    """
    cases = list(MX_SMALL_BUSINESS_CASES)
    cases += [case for case in STANDARD_CASES if case[0] in _MX_REGRESSION_NAMES]
    if os.environ.get("GMSQ_RUN_FULL", "0") == "1":
        return cases + LARGE_CASES + FULL_CASES
    if os.environ.get("GMSQ_RUN_LARGE", "0") == "1":
        cases += LARGE_CASES
    return cases


@pytest.mark.parametrize("case", _mx_cases(), ids=lambda c: f"mx_{c[0]}")
def test_grouped_matmul_situ_quant_mxfp8_mxfp4(case):
    """MX precision regressions and all configured business shapes."""
    reason = _skip_reason()
    if reason is not None:
        pytest.skip(reason)
    run_mx_case(case)


# ---------------------------------------------------------------------------
# Standalone entry.
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="grouped_matmul_situ_quant precision verification")
    parser.add_argument("--large", action="store_true",
                        help="also run the large business shapes (21504 / 25600 rows)")
    parser.add_argument("--full", action="store_true",
                        help="run every business shape incl. 516096 / 512000 rows "
                             "(golden needs ~6 GB host RAM, NPU needs a ~6.4 GB workspace)")
    parser.add_argument("--only", default=None, help="run only the case with this name")
    parser.add_argument(
        "--weight-path",
        choices=("packed-int4", "preexpanded-int8", "both"),
        default="packed-int4",
        help="weight carrier path to verify/benchmark; use 'both' for a direct latency comparison",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="measure steady-state NPU-event latency instead of constructing the CPU golden; "
             "defaults to business_decode_1024 when --only is omitted",
    )
    parser.add_argument("--warmup", type=int, default=10, help="benchmark warm-up launches (default: 10)")
    parser.add_argument("--repeats", type=int, default=50, help="benchmark timed launches (default: 50)")
    args = parser.parse_args()

    if not _require_npu():
        raise SystemExit("ERROR: NPU device not available (torch_npu).")
    if not _is_ascend950():
        raise SystemExit("ERROR: grouped_matmul_situ_quant requires Ascend 950 (arch35).")

    cases = list(STANDARD_CASES)
    if args.full:
        cases += LARGE_CASES + FULL_CASES
    elif args.large:
        cases += LARGE_CASES
    if args.only:
        cases = [c for c in cases if c[0] == args.only]
        if not cases:
            raise SystemExit(f"ERROR: case '{args.only}' not found")

    if args.weight_path == "both":
        weight_paths = ("packed-int4", "preexpanded-int8")
    else:
        weight_paths = (args.weight_path,)

    if args.benchmark:
        if not args.only:
            cases = [next(c for c in STANDARD_CASES if c[0] == "business_decode_1024")]
        for case in cases:
            benchmark_case(case, weight_paths, warmup=args.warmup, repeats=args.repeats)
        return 0

    failed = []
    for case in cases:
        for weight_path in weight_paths:
            try:
                run_case(case, preexpanded_weight=weight_path == "preexpanded-int8")
            except Exception as exc:  # noqa: BLE001 - report and continue
                failed.append(f"{case[0]}:{weight_path}")
                print(f"[FAIL] {case[0]} ({weight_path}): {exc}")
    if failed:
        print(f"\n{len(failed)} case(s) FAILED: {failed}")
        return 1
    print(f"\nAll {len(cases)} case(s) PASSED (dequant_situ_quant standard: "
          f"y rtol=0/atol=1, scale rtol=5e-3/atol=1e-5).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
