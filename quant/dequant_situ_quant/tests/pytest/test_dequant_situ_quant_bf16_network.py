#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------

"""
DequantSituQuant BF16 网络用例测试。

依据 pr_desc.md 中 A3 routed experts 的 BF16 pre-dequantized 路径：
  x: BF16 [M, 6144]，所有可选输入 None
  y: INT8 [M, 3072]，scale: FP32 [M]
  beta=4.0, linear_beta=25.0, activate_left=True, quant_type="dynamic"

代表性 M 值：
  1    — 单行 decode
  16   — 1 token × top-k 16 decode
  1040 — 65 tokens × top-k 16 prefill
  0    — 空本地路由
  1664 — 服务级 max_model_len smoke
"""

import sys
import os
import torch
import torch_npu
import cann_ops_nn.ops  # noqa: F401

torch.npu.set_device(4)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dequant_situ_quant_golden import dequant_situ_quant_torch

BETA = 4.0
LINEAR_BETA = 25.0
WIDTH = 6144
OUT_WIDTH = 3072

# pr_desc.md 代表性行数
K3_REPRESENTATIVE_M = [1, 16, 1040, 0]

# 扩展 M 值：覆盖 decode/prefill 各种 token × top-k 组合
EXTENDED_M = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1040, 1664]


def _run_bf16_case(m, *, activate_left=True, check_precision=True):
    """运行单个 BF16 用例并返回 (y_diff, scale_match, y, y_cpu, y_scale, scale_cpu)。"""
    x = torch.randn(m, WIDTH, dtype=torch.bfloat16)

    y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
        x.npu(),
        beta=BETA, linear_beta=LINEAR_BETA,
        activate_left=activate_left, quant_type="dynamic",
    )
    torch.npu.synchronize()

    y_cpu, scale_cpu = dequant_situ_quant_torch(
        x, beta=BETA, linear_beta=LINEAR_BETA,
        activate_left=activate_left, quant_type="dynamic",
    )

    if m == 0:
        return 0, True, y, y_cpu, y_scale, scale_cpu

    y_diff = (y.cpu().to(torch.int16) - y_cpu.to(torch.int16)).abs().max().item()
    scale_match = torch.allclose(y_scale.cpu(), scale_cpu, rtol=5e-3)
    return y_diff, scale_match, y, y_cpu, y_scale, scale_cpu


def test_bf16_representative_m():
    """pr_desc.md 代表性 M 值：1/16/1040/0。"""
    n_pass = 0
    for m in K3_REPRESENTATIVE_M:
        y_diff, scale_match, y, y_cpu, y_scale, scale_cpu = _run_bf16_case(m)

        # shape/dtype 校验
        assert y.shape == (m, OUT_WIDTH), f"M={m}: y shape {tuple(y.shape)}"
        assert y.dtype == torch.int8, f"M={m}: y dtype {y.dtype}"
        assert y_scale.shape == (m,), f"M={m}: scale shape {tuple(y_scale.shape)}"
        assert y_scale.dtype == torch.float32, f"M={m}: scale dtype {y_scale.dtype}"

        if m == 0:
            ok = True
        else:
            ok = y_diff <= 1 and scale_match
        if ok:
            n_pass += 1
            print(f"  M={m:>5d}: y_diff={y_diff}, scale_match={scale_match} "
                  f"y={tuple(y.shape)} scale={tuple(y_scale.shape)}")
        else:
            print(f"  FAIL: M={m:>5d}: y_diff={y_diff}, scale_match={scale_match}")
    print(f"BF16 representative M: {n_pass}/{len(K3_REPRESENTATIVE_M)} passed")
    assert n_pass == len(K3_REPRESENTATIVE_M)


def test_bf16_extended_m():
    """扩展 M 值：1~1664，覆盖 decode/prefill 多种 token × top-k 组合。"""
    n_pass = 0
    n_total = 0
    for m in EXTENDED_M:
        y_diff, scale_match, y, *_ = _run_bf16_case(m)
        n_total += 1
        ok = y_diff <= 1 and scale_match
        if ok:
            n_pass += 1
            print(f"  M={m:>5d}: y_diff={y_diff}, scale_match={scale_match}")
        else:
            print(f"  FAIL: M={m:>5d}: y_diff={y_diff}, scale_match={scale_match}")
    print(f"BF16 extended M: {n_pass}/{n_total} passed")
    assert n_pass == n_total


def test_bf16_activate_left_false():
    """activate_left=False 路径（gate/up 互换）。"""
    n_pass = 0
    n_total = 0
    for m in [1, 16, 1040]:
        y_diff, scale_match, *_ = _run_bf16_case(m, activate_left=False)
        n_total += 1
        ok = y_diff <= 1 and scale_match
        if ok:
            n_pass += 1
            print(f"  M={m:>5d} act_left=False: y_diff={y_diff}, scale_match={scale_match}")
        else:
            print(f"  FAIL: M={m:>5d} act_left=False: y_diff={y_diff}, scale_match={scale_match}")
    print(f"BF16 activate_left=False: {n_pass}/{n_total} passed")
    assert n_pass == n_total


def test_bf16_all_zero_row():
    """全零行：scale 应为 1.0（pr_desc.md 规定）。

    注意：golden 对全零行返回 scale=0.0（absmax=0 → scale_val=0），
    而 kernel 按 pr_desc.md spec 返回 scale=1.0。此处直接验证 NPU 输出。
    """
    x = torch.zeros(4, WIDTH, dtype=torch.bfloat16)
    y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
        x.npu(),
        beta=BETA, linear_beta=LINEAR_BETA,
        activate_left=True, quant_type="dynamic",
    )
    torch.npu.synchronize()

    assert y.shape == (4, OUT_WIDTH)
    assert y.dtype == torch.int8
    assert y_scale.shape == (4,)
    assert y_scale.dtype == torch.float32
    # pr_desc.md: "An all-zero row uses scale 1.0"
    assert torch.all(y_scale.cpu() == 1.0), f"scale should be all 1.0, got {y_scale.cpu().tolist()}"
    assert torch.all(y.cpu() == 0), "y should be all 0 for zero input"
    print(f"  all-zero: scale={y_scale.cpu().tolist()}, y_all_zero={torch.all(y.cpu() == 0).item()}")
    print("  BF16 all-zero row: PASSED")


def test_bf16_large_values():
    """大值输入：验证 BF16 数值范围下的 SiTU 饱和行为。"""
    m = 16
    x = torch.randn(m, WIDTH, dtype=torch.bfloat16) * 1000
    y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
        x.npu(),
        beta=BETA, linear_beta=LINEAR_BETA,
        activate_left=True, quant_type="dynamic",
    )
    torch.npu.synchronize()

    y_cpu, scale_cpu = dequant_situ_quant_torch(
        x, beta=BETA, linear_beta=LINEAR_BETA,
        activate_left=True, quant_type="dynamic",
    )

    y_diff = (y.cpu().to(torch.int16) - y_cpu.to(torch.int16)).abs().max().item()
    scale_match = torch.allclose(y_scale.cpu(), scale_cpu, rtol=5e-3)
    print(f"  large-val: y_diff={y_diff}, scale_match={scale_match}")
    assert y_diff <= 1
    assert scale_match


def test_bf16_output_dtype_shape():
    """严格校验输出 dtype 和 shape（所有 M 值）。"""
    for m in K3_REPRESENTATIVE_M:
        x = torch.randn(m, WIDTH, dtype=torch.bfloat16) if m > 0 else torch.zeros(0, WIDTH, dtype=torch.bfloat16)
        y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
            x.npu(),
            beta=BETA, linear_beta=LINEAR_BETA,
            activate_left=True, quant_type="dynamic",
        )
        torch.npu.synchronize()

        assert y.shape == (m, OUT_WIDTH), f"M={m}: y shape {tuple(y.shape)}"
        assert y.dtype == torch.int8, f"M={m}: y dtype {y.dtype}"
        assert y_scale.shape == (m,), f"M={m}: scale shape {tuple(y_scale.shape)}"
        assert y_scale.dtype == torch.float32, f"M={m}: scale dtype {y_scale.dtype}"
        print(f"  M={m:>5d}: y={tuple(y.shape)}({y.dtype}) scale={tuple(y_scale.shape)}({y_scale.dtype})")
    print(f"BF16 output dtype/shape: {len(K3_REPRESENTATIVE_M)} cases all passed")


def test_bf16_smoke_1664():
    """服务级 smoke：max_model_len=1664, FULL_DECODE_ONLY。"""
    m = 1664
    y_diff, scale_match, y, *_ = _run_bf16_case(m)
    print(f"  M=1664: y_diff={y_diff}, scale_match={scale_match}, y={tuple(y.shape)}")
    assert y_diff <= 1
    assert scale_match


if __name__ == "__main__":
    print("=" * 60)
    print("BF16 Routed Experts (A3) — Kimi K3 Network Shapes")
    print("=" * 60)

    print("\n--- Representative M values ---")
    test_bf16_representative_m()

    print("\n--- Extended M values ---")
    test_bf16_extended_m()

    print("\n--- activate_left=False ---")
    test_bf16_activate_left_false()

    print("\n--- All-zero row ---")
    test_bf16_all_zero_row()

    print("\n--- Large values ---")
    test_bf16_large_values()

    print("\n--- Output dtype/shape ---")
    test_bf16_output_dtype_shape()

    print("\n--- Service smoke M=1664 ---")
    test_bf16_smoke_1664()

    print("\n" + "=" * 60)
    print("All BF16 network tests PASSED!")
    print("=" * 60)
