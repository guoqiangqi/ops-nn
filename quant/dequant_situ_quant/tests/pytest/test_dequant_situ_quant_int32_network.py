#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------

"""
DequantSituQuant INT32 网络用例测试。

重点测试 x 尾轴为 12288 / 6144 / 3072 / 1536 / 768 的场景，
覆盖 shared expert (无 group_index) 和 MoE routed (有 group_index) 两条路径，
分别在有/无 bias、activate_left True/False 下验证精度。
"""

import sys
import os
import numpy as np
import torch
import torch_npu
import cann_ops_nn.ops  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dequant_situ_quant_golden import dequant_situ_quant_torch

TAIL_DIMS = [12288, 6144, 3072, 1536, 768]

BETA = 4.0
LINEAR_BETA = 25.0

# width=12288 带 bias 时 UB 需求 203808 > 196352（ascend910b UB 上限），硬件限制
UB_LIMITED_WIDTH = 12288


def _run_int32_case(width, rows, *, use_group_index, use_bias, activate_left):
    """运行单个 INT32 测试用例并比对 NPU 与 CPU golden。"""
    x_f32 = torch.randn(rows, width, dtype=torch.float32) * 100
    x_int32 = x_f32.view(torch.int32)
    act_s = torch.rand(rows, dtype=torch.float32) * 0.1 + 0.01

    if use_group_index:
        n_experts = 4
        # 构造 group_counts，总数等于 rows，包含一个零计数 expert
        base = rows // n_experts
        rem = rows - base * n_experts
        group_counts = [base] * n_experts
        group_counts[0] += rem
        if n_experts >= 2 and group_counts[1] > 0:
            group_counts[1] = 0
            group_counts[2] += base
        ws = torch.rand(n_experts, width, dtype=torch.float32) * 0.01
        bias = torch.rand(n_experts, width, dtype=torch.float32) * 0.001 if use_bias else None
        gi = torch.tensor(group_counts, dtype=torch.int64)
    else:
        ws = torch.rand(width, dtype=torch.float32) * 0.01
        bias = torch.rand(width, dtype=torch.float32) * 0.001 if use_bias else None
        gi = None

    x_npu = x_int32.npu()
    ws_npu = ws.npu()
    act_npu = act_s.npu()
    bias_npu = bias.npu() if bias is not None else None
    gi_npu = gi.npu() if gi is not None else None

    y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
        x_npu, weight_scale=ws_npu, activation_scale=act_npu,
        bias=bias_npu, group_index=gi_npu,
        beta=BETA, linear_beta=LINEAR_BETA,
        activate_left=activate_left, quant_type="dynamic",
    )
    torch.npu.synchronize()

    y_cpu, scale_cpu = dequant_situ_quant_torch(
        x_int32, weight_scale=ws, activation_scale=act_s,
        bias=bias, group_index=gi,
        beta=BETA, linear_beta=LINEAR_BETA,
        activate_left=activate_left, quant_type="dynamic",
    )

    y_diff = (y.cpu().to(torch.int16) - y_cpu.to(torch.int16)).abs().max().item()
    scale_match = torch.allclose(y_scale.cpu(), scale_cpu, rtol=5e-3)

    return y_diff, scale_match, y, y_cpu, y_scale, scale_cpu


def test_int32_shared_expert_all_dims():
    """INT32 shared expert (无 group_index) — 覆盖所有尾轴维度。"""
    n_pass = 0
    n_total = 0
    for width in TAIL_DIMS:
        for rows in [1, 4, 8, 16, 32, 64]:
            for use_bias in [False, True]:
                if use_bias and width == UB_LIMITED_WIDTH:
                    continue
                for activate_left in [True, False]:
                    y_diff, scale_match, *_ = _run_int32_case(
                        width, rows, use_group_index=False,
                        use_bias=use_bias, activate_left=activate_left,
                    )
                    n_total += 1
                    ok = (y_diff <= 1) and scale_match
                    if ok:
                        n_pass += 1
                    else:
                        print(f"  FAIL: shared width={width} rows={rows} "
                              f"bias={use_bias} act_left={activate_left} "
                              f"y_diff={y_diff} scale_match={scale_match}")
    print(f"INT32 shared expert: {n_pass}/{n_total} passed")
    assert n_pass == n_total, f"{n_total - n_pass} cases failed"


def test_int32_moe_routed_all_dims():
    """INT32 MoE routed (有 group_index) — 覆盖所有尾轴维度。"""
    n_pass = 0
    n_total = 0
    for width in TAIL_DIMS:
        for rows in [4, 8, 16, 32, 64]:
            for use_bias in [False, True]:
                if use_bias and width == UB_LIMITED_WIDTH:
                    continue
                for activate_left in [True, False]:
                    y_diff, scale_match, *_ = _run_int32_case(
                        width, rows, use_group_index=True,
                        use_bias=use_bias, activate_left=activate_left,
                    )
                    n_total += 1
                    ok = (y_diff <= 1) and scale_match
                    if ok:
                        n_pass += 1
                    else:
                        print(f"  FAIL: moe width={width} rows={rows} "
                              f"bias={use_bias} act_left={activate_left} "
                              f"y_diff={y_diff} scale_match={scale_match}")
    print(f"INT32 MoE routed: {n_pass}/{n_total} passed")
    assert n_pass == n_total, f"{n_total - n_pass} cases failed"


def test_int32_output_shapes_all_dims():
    """验证所有尾轴维度下输出 shape 和 dtype 正确。"""
    for width in TAIL_DIMS:
        rows = 8
        x_f32 = torch.randn(rows, width, dtype=torch.float32) * 100
        x_int32 = x_f32.view(torch.int32)
        ws = torch.rand(width, dtype=torch.float32) * 0.01
        act_s = torch.rand(rows, dtype=torch.float32) * 0.1 + 0.01

        y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
            x_int32.npu(), weight_scale=ws.npu(), activation_scale=act_s.npu(),
            beta=BETA, linear_beta=LINEAR_BETA,
            activate_left=True, quant_type="dynamic",
        )
        torch.npu.synchronize()

        assert y.shape == (rows, width // 2), \
            f"width={width}: y shape {tuple(y.shape)} != ({rows}, {width // 2})"
        assert y.dtype == torch.int8
        assert y_scale.shape == (rows,), \
            f"width={width}: scale shape {tuple(y_scale.shape)} != ({rows},)"
        assert y_scale.dtype == torch.float32
    print(f"INT32 output shapes: {len(TAIL_DIMS)} dims all passed")


def test_int32_large_rows():
    """测试较大 rows 数（多核 tiling 场景）。"""
    for width in TAIL_DIMS:
        for rows in [128, 256]:
            use_bias = width != UB_LIMITED_WIDTH
            y_diff, scale_match, *_ = _run_int32_case(
                width, rows, use_group_index=False,
                use_bias=use_bias, activate_left=True,
            )
            assert y_diff <= 1, f"width={width} rows={rows}: y_diff={y_diff}"
            assert scale_match, f"width={width} rows={rows}: scale mismatch"
    print(f"INT32 large rows: {len(TAIL_DIMS) * 2} cases all passed")


if __name__ == "__main__":
    test_int32_output_shapes_all_dims()
    test_int32_shared_expert_all_dims()
    test_int32_moe_routed_all_dims()
    test_int32_large_rows()
    print("\nAll INT32 network tests PASSED!")
