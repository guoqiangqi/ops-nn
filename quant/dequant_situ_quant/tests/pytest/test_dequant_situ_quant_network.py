#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------

import numpy as np
import torch
import torch_npu
import cann_ops_nn.ops  # noqa: F401

from dequant_situ_quant_golden import dequant_situ_quant_torch

TAIL_DIMS = [384, 768, 1536, 4224, 6144, 8448, 16896]


def _to_npu(t):
    return None if t is None else t.npu()


def _to_torch(t):
    return None if t is None else t.to("cpu")


def make_int8_inputs(row_len, in_dimy, scenario):
    """Create INT8 test inputs for various scenarios."""
    out_dimy = in_dimy // 2
    x = torch.randint(-127, 127, (row_len, in_dimy), dtype=torch.int8)
    ws = torch.full((in_dimy,), 0.1, dtype=torch.float32)
    db = None
    qs = None
    qo = None

    if scenario == "static_vec":
        qs = torch.ones(out_dimy, dtype=torch.float32)
    elif scenario == "static_scalar":
        qs = torch.tensor([1.0], dtype=torch.float32)
    elif scenario == "dynamic_smooth":
        qs = torch.ones(out_dimy, dtype=torch.float32)
    elif scenario == "dynamic_bias":
        db = torch.full((in_dimy,), 0.5, dtype=torch.float32)

    return dict(weight_scale=ws, bias=db, quant_scale=qs, quant_offset=qo)


def test_int8_dynamic():
    """INT8 dynamic quant — 200 random cases."""
    np.random.seed(42)
    n_pass = 0
    n_total = 0
    for _ in range(200):
        tail = np.random.choice(TAIL_DIMS)
        rows = np.random.randint(1, 65)
        x = torch.randint(-127, 127, (rows, tail * 2), dtype=torch.int8)
        ws = torch.rand(tail * 2, dtype=torch.float32) * 0.2 + 0.01

        x_npu = x.npu()
        ws_npu = ws.npu()

        y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
            x_npu, weight_scale=ws_npu, quant_type="dynamic",
            beta=4.0, linear_beta=25.0, activate_left=True,
        )
        torch.npu.synchronize()

        y_cpu, scale_cpu = dequant_situ_quant_torch(
            x, weight_scale=ws, quant_type="dynamic",
            beta=4.0, linear_beta=25.0, activate_left=True,
        )

        n_total += 1
        y_match = (y.cpu().to(torch.int16) - y_cpu.to(torch.int16)).abs().max().item() <= 1
        scale_match = torch.allclose(y_scale.cpu(), scale_cpu, rtol=1e-3)
        if y_match and scale_match:
            n_pass += 1

    print(f"INT8 dynamic: {n_pass}/{n_total} passed")
    assert n_pass >= n_total * 0.95


def test_int32_shared_expert():
    """INT32 shared expert path (no group_index)."""
    rows = 32
    width = 6144
    x_f32 = torch.randn(rows, width, dtype=torch.float32) * 100
    x_int32 = x_f32.view(torch.int32)
    ws = torch.rand(width, dtype=torch.float32) * 0.01
    act_s = torch.rand(rows, dtype=torch.float32) * 0.1 + 0.01

    x_npu = x_int32.npu()
    ws_npu = ws.npu()
    act_npu = act_s.npu()

    y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
        x_npu, weight_scale=ws_npu, activation_scale=act_npu,
        beta=4.0, linear_beta=25.0, activate_left=True, quant_type="dynamic",
    )
    torch.npu.synchronize()

    y_cpu, scale_cpu = dequant_situ_quant_torch(
        x_int32, weight_scale=ws, activation_scale=act_s,
        beta=4.0, linear_beta=25.0, activate_left=True, quant_type="dynamic",
    )

    y_match = (y.cpu().to(torch.int16) - y_cpu.to(torch.int16)).abs().max().item() <= 1
    scale_match = torch.allclose(y_scale.cpu(), scale_cpu, rtol=5e-3)
    print(f"INT32 shared: y_max_diff={(y.cpu().to(torch.int16) - y_cpu.to(torch.int16)).abs().max().item()}, scale_pass={scale_match}")
    assert y_match, "y mismatch"
    assert scale_match, "scale mismatch"


def test_int32_moe_routed():
    """INT32 MoE routed path with group_index."""
    rows = 16
    width = 6144
    n_experts = 4
    group_counts = [4, 3, 0, 9]  # includes a zero-count expert

    x_f32 = torch.randn(rows, width, dtype=torch.float32) * 100
    x_int32 = x_f32.view(torch.int32)
    ws = torch.rand(n_experts, width, dtype=torch.float32) * 0.01
    act_s = torch.rand(rows, dtype=torch.float32) * 0.1 + 0.01
    bias = torch.rand(n_experts, width, dtype=torch.float32) * 0.001
    gi = torch.tensor(group_counts, dtype=torch.int64)

    x_npu = x_int32.npu()
    ws_npu = ws.npu()
    act_npu = act_s.npu()
    bias_npu = bias.npu()
    gi_npu = gi.npu()

    y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
        x_npu, weight_scale=ws_npu, activation_scale=act_npu,
        bias=bias_npu, group_index=gi_npu,
        beta=4.0, linear_beta=25.0, activate_left=True, quant_type="dynamic",
    )
    torch.npu.synchronize()

    y_cpu, scale_cpu = dequant_situ_quant_torch(
        x_int32, weight_scale=ws, activation_scale=act_s,
        bias=bias, group_index=gi,
        beta=4.0, linear_beta=25.0, activate_left=True, quant_type="dynamic",
    )

    y_match = (y.cpu().to(torch.int16) - y_cpu.to(torch.int16)).abs().max().item() <= 1
    scale_match = torch.allclose(y_scale.cpu(), scale_cpu, rtol=5e-3)
    print(f"INT32 MoE: y_max_diff={(y.cpu().to(torch.int16) - y_cpu.to(torch.int16)).abs().max().item()}, scale_pass={scale_match}")
    assert y_match, "y mismatch"
    assert scale_match, "scale mismatch"


def test_bf16_predequantized():
    """BF16 pre-dequantized path."""
    rows = 16
    width = 6144
    x_bf16 = torch.randn(rows, width, dtype=torch.bfloat16)

    x_npu = x_bf16.npu()

    y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
        x_npu,
        beta=4.0, linear_beta=25.0, activate_left=True, quant_type="dynamic",
    )
    torch.npu.synchronize()

    y_cpu, scale_cpu = dequant_situ_quant_torch(
        x_bf16,
        beta=4.0, linear_beta=25.0, activate_left=True, quant_type="dynamic",
    )

    y_match = (y.cpu().to(torch.int16) - y_cpu.to(torch.int16)).abs().max().item() <= 1
    scale_match = torch.allclose(y_scale.cpu(), scale_cpu, rtol=5e-3)
    print(f"BF16: y_max_diff={(y.cpu().to(torch.int16) - y_cpu.to(torch.int16)).abs().max().item()}, scale_pass={scale_match}")
    assert y_match, "y mismatch"
    assert scale_match, "scale mismatch"


if __name__ == "__main__":
    test_int8_dynamic()
    test_int32_shared_expert()
    test_int32_moe_routed()
    test_bf16_predequantized()
    print("\nAll tests passed!")
