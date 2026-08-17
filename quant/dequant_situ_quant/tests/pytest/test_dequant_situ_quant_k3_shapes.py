#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------

"""
DequantSituQuant Kimi K3 模型 shape 测试。

依据 pr_desc.md 中描述的 Kimi K3 实际使用场景构造用例：
  1. A3 routed experts — BF16 pre-dequantized, x=[M, 6144], M=1/16/1040/0
  2. A3 shared experts — INT32 accumulator, x=[M, W], W 随 TP=1/2/4/8/16
     变化为 12288/6144/3072/1536/768
     覆盖 weight_scale [W] 和 [1,W]、activation_scale [M] 和 [M,1]、
     bias [W]/[1,W]/None 的 shape 变体
  3. M=0 空输入场景
"""

import sys
import os
import torch
import torch_npu
import cann_ops_nn.ops  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dequant_situ_quant_golden import dequant_situ_quant_torch

BETA = 4.0
LINEAR_BETA = 25.0

# ascend910b UB 上限 196352 字节; width=12288 带 bias 需 203808 字节
UB_LIMITED_WIDTH = 12288


# ---------------------------------------------------------------------------
# A3 Routed experts — BF16 pre-dequantized
# ---------------------------------------------------------------------------

def test_bf16_routed_k3_shapes():
    """BF16 routed: x=[M, 6144], 所有可选输入 None, M=1/16/1040。"""
    width = 6144
    m_values = [1, 16, 1040]
    n_pass = 0
    for m in m_values:
        x = torch.randn(m, width, dtype=torch.bfloat16)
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

        assert y.shape == (m, 3072), f"BF16 M={m}: y shape {tuple(y.shape)}"
        assert y.dtype == torch.int8
        assert y_scale.shape == (m,), f"BF16 M={m}: scale shape {tuple(y_scale.shape)}"
        assert y_scale.dtype == torch.float32

        y_diff = (y.cpu().to(torch.int16) - y_cpu.to(torch.int16)).abs().max().item()
        scale_match = torch.allclose(y_scale.cpu(), scale_cpu, rtol=5e-3)
        ok = y_diff <= 1 and scale_match
        if ok:
            n_pass += 1
            print(f"  BF16 routed M={m}: y_diff={y_diff}, scale_match={scale_match}")
        else:
            print(f"  FAIL: BF16 routed M={m}: y_diff={y_diff}, scale_match={scale_match}")
    print(f"BF16 routed K3 shapes: {n_pass}/{len(m_values)} passed")
    assert n_pass == len(m_values)


def test_bf16_routed_empty():
    """BF16 routed M=0: 空输入应返回空输出，不启动 kernel。"""
    x = torch.randn(0, 6144, dtype=torch.bfloat16)
    y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
        x.npu(),
        beta=BETA, linear_beta=LINEAR_BETA,
        activate_left=True, quant_type="dynamic",
    )
    torch.npu.synchronize()

    assert y.shape == (0, 3072), f"y shape {tuple(y.shape)}"
    assert y.dtype == torch.int8
    assert y_scale.shape == (0,), f"scale shape {tuple(y_scale.shape)}"
    assert y_scale.dtype == torch.float32
    print("BF16 routed M=0: PASSED")


# ---------------------------------------------------------------------------
# A3 Shared experts — INT32 accumulator
# ---------------------------------------------------------------------------

# TP -> width 映射 (pr_desc.md)
TP_WIDTHS = {
    1:  12288,
    2:  6144,
    4:  3072,
    8:  1536,
    16: 768,
}

# K3 代表性行数
K3_M_VALUES = [1, 16, 1040]


def _make_int32_inputs(m, width, ws_form, act_form, bias_form):
    """构造 INT32 shared expert 测试输入。

    ws_form:   '1d' -> [W], '2d' -> [1, W]
    act_form:  '1d' -> [M], '2d' -> [M, 1]
    bias_form: 'none' / '1d' -> [W] / '2d' -> [1, W]
    """
    x_f32 = torch.randn(m, width, dtype=torch.float32) * 100
    x_int32 = x_f32.view(torch.int32)

    ws = torch.rand(width, dtype=torch.float32) * 0.01
    if ws_form == "2d":
        ws = ws.unsqueeze(0)

    act_s = torch.rand(m, dtype=torch.float32) * 0.1 + 0.01
    if act_form == "2d":
        act_s = act_s.unsqueeze(1)

    if bias_form == "none":
        bias = None
    else:
        bias = torch.rand(width, dtype=torch.float32) * 0.001
        if bias_form == "2d":
            bias = bias.unsqueeze(0)

    return x_int32, ws, act_s, bias


def test_int32_shared_all_tp_shapes():
    """INT32 shared: 覆盖 TP=1/2/4/8/16 全部 width，M=1/16/1040，无 bias。"""
    n_pass = 0
    n_total = 0
    for tp, width in sorted(TP_WIDTHS.items()):
        for m in K3_M_VALUES:
            x, ws, act_s, bias = _make_int32_inputs(m, width, "1d", "1d", "none")

            y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
                x.npu(), weight_scale=ws.npu(), activation_scale=act_s.npu(),
                beta=BETA, linear_beta=LINEAR_BETA,
                activate_left=True, quant_type="dynamic",
            )
            torch.npu.synchronize()

            y_cpu, scale_cpu = dequant_situ_quant_torch(
                x, weight_scale=ws, activation_scale=act_s,
                beta=BETA, linear_beta=LINEAR_BETA,
                activate_left=True, quant_type="dynamic",
            )

            out_w = width // 2
            assert y.shape == (m, out_w), f"TP{tp} M={m}: y shape {tuple(y.shape)}"
            assert y.dtype == torch.int8
            assert y_scale.shape == (m,), f"TP{tp} M={m}: scale shape {tuple(y_scale.shape)}"
            assert y_scale.dtype == torch.float32

            y_diff = (y.cpu().to(torch.int16) - y_cpu.to(torch.int16)).abs().max().item()
            scale_match = torch.allclose(y_scale.cpu(), scale_cpu, rtol=5e-3)
            n_total += 1
            if y_diff <= 1 and scale_match:
                n_pass += 1
                print(f"  TP{tp} W={width} M={m}: y_diff={y_diff}, scale_match={scale_match}")
            else:
                print(f"  FAIL: TP{tp} W={width} M={m}: y_diff={y_diff}, scale_match={scale_match}")
    print(f"INT32 shared all TP shapes: {n_pass}/{n_total} passed")
    assert n_pass == n_total


def test_int32_shared_weight_scale_2d():
    """INT32 shared: weight_scale 使用 [1, W] 形状。"""
    n_pass = 0
    n_total = 0
    for tp, width in sorted(TP_WIDTHS.items()):
        m = 16
        x, ws, act_s, bias = _make_int32_inputs(m, width, "2d", "1d", "none")

        y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
            x.npu(), weight_scale=ws.npu(), activation_scale=act_s.npu(),
            beta=BETA, linear_beta=LINEAR_BETA,
            activate_left=True, quant_type="dynamic",
        )
        torch.npu.synchronize()

        y_cpu, scale_cpu = dequant_situ_quant_torch(
            x, weight_scale=ws, activation_scale=act_s,
            beta=BETA, linear_beta=LINEAR_BETA,
            activate_left=True, quant_type="dynamic",
        )

        y_diff = (y.cpu().to(torch.int16) - y_cpu.to(torch.int16)).abs().max().item()
        scale_match = torch.allclose(y_scale.cpu(), scale_cpu, rtol=5e-3)
        n_total += 1
        if y_diff <= 1 and scale_match:
            n_pass += 1
            print(f"  TP{tp} W={width} ws=[1,W]: y_diff={y_diff}, scale_match={scale_match}")
        else:
            print(f"  FAIL: TP{tp} W={width} ws=[1,W]: y_diff={y_diff}, scale_match={scale_match}")
    print(f"INT32 shared weight_scale [1,W]: {n_pass}/{n_total} passed")
    assert n_pass == n_total


def test_int32_shared_activation_scale_2d():
    """INT32 shared: activation_scale 使用 [M, 1] 形状。"""
    n_pass = 0
    n_total = 0
    for tp, width in sorted(TP_WIDTHS.items()):
        m = 32
        x, ws, act_s, bias = _make_int32_inputs(m, width, "1d", "2d", "none")

        y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
            x.npu(), weight_scale=ws.npu(), activation_scale=act_s.npu(),
            beta=BETA, linear_beta=LINEAR_BETA,
            activate_left=True, quant_type="dynamic",
        )
        torch.npu.synchronize()

        y_cpu, scale_cpu = dequant_situ_quant_torch(
            x, weight_scale=ws, activation_scale=act_s,
            beta=BETA, linear_beta=LINEAR_BETA,
            activate_left=True, quant_type="dynamic",
        )

        y_diff = (y.cpu().to(torch.int16) - y_cpu.to(torch.int16)).abs().max().item()
        scale_match = torch.allclose(y_scale.cpu(), scale_cpu, rtol=5e-3)
        n_total += 1
        if y_diff <= 1 and scale_match:
            n_pass += 1
            print(f"  TP{tp} W={width} act=[M,1]: y_diff={y_diff}, scale_match={scale_match}")
        else:
            print(f"  FAIL: TP{tp} W={width} act=[M,1]: y_diff={y_diff}, scale_match={scale_match}")
    print(f"INT32 shared activation_scale [M,1]: {n_pass}/{n_total} passed")
    assert n_pass == n_total


def test_int32_shared_with_bias():
    """INT32 shared: 带 bias，覆盖 [W] 和 [1, W] 形状。"""
    n_pass = 0
    n_total = 0
    for tp, width in sorted(TP_WIDTHS.items()):
        if width == UB_LIMITED_WIDTH:
            continue
        for m in [1, 16, 1040]:
            for bias_form in ["1d", "2d"]:
                x, ws, act_s, bias = _make_int32_inputs(m, width, "1d", "1d", bias_form)

                y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
                    x.npu(), weight_scale=ws.npu(), activation_scale=act_s.npu(),
                    bias=bias.npu(),
                    beta=BETA, linear_beta=LINEAR_BETA,
                    activate_left=True, quant_type="dynamic",
                )
                torch.npu.synchronize()

                y_cpu, scale_cpu = dequant_situ_quant_torch(
                    x, weight_scale=ws, activation_scale=act_s, bias=bias,
                    beta=BETA, linear_beta=LINEAR_BETA,
                    activate_left=True, quant_type="dynamic",
                )

                y_diff = (y.cpu().to(torch.int16) - y_cpu.to(torch.int16)).abs().max().item()
                scale_match = torch.allclose(y_scale.cpu(), scale_cpu, rtol=5e-3)
                n_total += 1
                if y_diff <= 1 and scale_match:
                    n_pass += 1
                    print(f"  TP{tp} W={width} M={m} bias={bias_form}: "
                          f"y_diff={y_diff}, scale_match={scale_match}")
                else:
                    print(f"  FAIL: TP{tp} W={width} M={m} bias={bias_form}: "
                          f"y_diff={y_diff}, scale_match={scale_match}")
    print(f"INT32 shared with bias: {n_pass}/{n_total} passed")
    assert n_pass == n_total


def test_int32_shared_empty():
    """INT32 shared M=0: 空输入应返回空输出。"""
    for tp, width in sorted(TP_WIDTHS.items()):
        x = torch.randn(0, width, dtype=torch.float32).view(torch.int32)
        ws = torch.rand(width, dtype=torch.float32) * 0.01
        act_s = torch.rand(0, dtype=torch.float32)

        y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
            x.npu(), weight_scale=ws.npu(), activation_scale=act_s.npu(),
            beta=BETA, linear_beta=LINEAR_BETA,
            activate_left=True, quant_type="dynamic",
        )
        torch.npu.synchronize()

        assert y.shape == (0, width // 2), f"TP{tp}: y shape {tuple(y.shape)}"
        assert y.dtype == torch.int8
        assert y_scale.shape == (0,), f"TP{tp}: scale shape {tuple(y_scale.shape)}"
        assert y_scale.dtype == torch.float32
        print(f"  TP{tp} W={width} M=0: PASSED")
    print(f"INT32 shared M=0: {len(TP_WIDTHS)} cases all passed")


# ---------------------------------------------------------------------------
# 组合: 2D weight_scale + 2D activation_scale + bias
# ---------------------------------------------------------------------------

def test_int32_shared_combined_2d_shapes():
    """INT32 shared: weight_scale=[1,W] + activation_scale=[M,1] + bias=[1,W] 组合。"""
    n_pass = 0
    n_total = 0
    for tp, width in sorted(TP_WIDTHS.items()):
        if width == UB_LIMITED_WIDTH:
            # 12288 不带 bias 测试 2D shape
            m = 16
            x, ws, act_s, bias = _make_int32_inputs(m, width, "2d", "2d", "none")
        else:
            m = 16
            x, ws, act_s, bias = _make_int32_inputs(m, width, "2d", "2d", "2d")

        kwargs = dict(
            beta=BETA, linear_beta=LINEAR_BETA,
            activate_left=True, quant_type="dynamic",
        )
        kwargs["weight_scale"] = ws.npu()
        kwargs["activation_scale"] = act_s.npu()
        if bias is not None:
            kwargs["bias"] = bias.npu()

        y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(x.npu(), **kwargs)
        torch.npu.synchronize()

        golden_kwargs = dict(
            beta=BETA, linear_beta=LINEAR_BETA,
            activate_left=True, quant_type="dynamic",
        )
        golden_kwargs["weight_scale"] = ws
        golden_kwargs["activation_scale"] = act_s
        if bias is not None:
            golden_kwargs["bias"] = bias

        y_cpu, scale_cpu = dequant_situ_quant_torch(x, **golden_kwargs)

        y_diff = (y.cpu().to(torch.int16) - y_cpu.to(torch.int16)).abs().max().item()
        scale_match = torch.allclose(y_scale.cpu(), scale_cpu, rtol=5e-3)
        n_total += 1
        if y_diff <= 1 and scale_match:
            n_pass += 1
            print(f"  TP{tp} W={width} ws=[1,W] act=[M,1] "
                  f"bias={'[1,W]' if bias is not None else 'None'}: "
                  f"y_diff={y_diff}, scale_match={scale_match}")
        else:
            print(f"  FAIL: TP{tp} W={width} ws=[1,W] act=[M,1] "
                  f"bias={'[1,W]' if bias is not None else 'None'}: "
                  f"y_diff={y_diff}, scale_match={scale_match}")
    print(f"INT32 shared combined 2D shapes: {n_pass}/{n_total} passed")
    assert n_pass == n_total


if __name__ == "__main__":
    print("=" * 60)
    print("BF16 Routed Experts (A3)")
    print("=" * 60)
    test_bf16_routed_k3_shapes()
    test_bf16_routed_empty()

    print("\n" + "=" * 60)
    print("INT32 Shared Experts (A3) — All TP widths")
    print("=" * 60)
    test_int32_shared_all_tp_shapes()
    test_int32_shared_weight_scale_2d()
    test_int32_shared_activation_scale_2d()
    test_int32_shared_with_bias()
    test_int32_shared_combined_2d_shapes()
    test_int32_shared_empty()

    print("\n" + "=" * 60)
    print("All Kimi K3 shape tests PASSED!")
    print("=" * 60)
