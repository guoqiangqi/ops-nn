# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
SwigluGroupGrad 算子 torch 适配验证脚本

测试 torch.ops.custom.swiglu_group_backward 的直调（Eager）和图模式（torch.compile + torchair）。

算子功能：SwiGLU 激活函数反向梯度计算
  输入：grad_y [T, H], x [T, 2H]
  可选输入：weight [T, 1], y_origin [T, H], group_index [G]
  属性：clamp_limit (float, 默认 0.0 表示不 clamp)
  输出：grad_x [T, 2H], grad_weight [T, 1] (可选)

运行方式：
  cd quant/swiglu_group_grad
  python examples/test_swiglu_group_backward.py
"""

import torch
import torch_npu
import torchair
import custom_ops  # 副作用导入，注册 torch.ops.custom 下的自定义算子
import numpy as np
import torch.nn as nn


np.random.seed(42)
DEVICE_ID = 0
torch_npu.npu.set_device(int(DEVICE_ID))


# ============================================================
# CPU Golden Reference（基于 ops-nn golden.py 改写为 torch 版本）
# 梯度公式：
#   x 沿最后一维切分为 gate(g) 和 up(u)
#   dg = grad_y * silu'(clamp(g)) * clip(u) * w * m_g * m_r
#   du = grad_y * silu(clamp(g))  * w * m_u * m_r
#   grad_weight = sum(grad_y * y_origin) along hidden dim
# ============================================================
def swiglu_group_grad_golden(grad_y, x, weight=None, y_origin=None,
                             group_index=None, clamp_limit=0.0):
    grad_y_f = grad_y.float()
    x_f = x.float()
    H = x_f.shape[-1] // 2
    g, u = x_f[..., :H], x_f[..., H:]

    c = float(clamp_limit)
    if c > 0.0:
        g_tilde = torch.clamp(g, max=c)
        u_tilde = torch.clamp(u, min=-c, max=c)
        m_g = (g < c).float()
        m_u = ((u > -c) & (u < c)).float()
    else:
        g_tilde, u_tilde = g, u
        m_g = torch.ones_like(g)
        m_u = torch.ones_like(u)

    outer_shape = g.shape[:-1]
    if group_index is not None:
        trunc = int(group_index.sum().item())
        m_r = torch.zeros(np.prod(outer_shape)).reshape(outer_shape + (1,))
        m_r.reshape(-1)[:min(trunc, m_r.numel())] = 1.0
    else:
        m_r = torch.ones(outer_shape + (1,))

    w = weight.float() if weight is not None else torch.ones(outer_shape + (1,))

    s = torch.sigmoid(g_tilde)
    f = g_tilde * s
    silu_prime = s + f - f * s  # 数值稳定改写，避免 inf*0

    dg = grad_y_f * silu_prime * u_tilde * w * m_g * m_r
    du = grad_y_f * f * w * m_u * m_r
    grad_x = torch.cat([dg, du], dim=-1)

    grad_weight = None
    if weight is not None and y_origin is not None:
        grad_weight = (grad_y_f * y_origin.float()).sum(dim=-1, keepdim=True)

    return grad_x, grad_weight


# ============================================================
# 测试参数组合：(dtype, clamp_limit, with_weight, T, H)
# 覆盖 FP32/FP16/BF16、有/无 clamp、有/无 weight 的主要场景
# ============================================================
TEST_CONFIGS = [
    # (dtype,       clamp_limit, with_weight, T,  H,   desc)
    (torch.float32, 0.0,         False,       8,  256, "FP32 no-clamp no-weight"),
    (torch.bfloat16,7.0,         True,        8,  256, "BF16 clamp+weight"),
    (torch.float16, 5.0,         False,       16, 128, "FP16 clamp"),
]


RESULTS = []


def _run_one(dtype, clamp_limit, with_weight, T, H, desc, graph_mode=False):
    torch_npu.npu.set_device(int(DEVICE_ID))
    mode_str = "graph" if graph_mode else "eager"
    label = f"[{mode_str}] {desc}"

    scale = 10.0 if clamp_limit > 0 else 1.0
    grad_y = torch.randn(T, H, dtype=dtype)
    x = torch.randn(T, 2 * H, dtype=dtype) * scale

    weight = torch.randn(T, 1, dtype=torch.float32) if with_weight else None
    y_origin = torch.randn(T, H, dtype=dtype) if with_weight else None

    grad_y_npu = grad_y.to(f"npu:{DEVICE_ID}")
    x_npu = x.to(f"npu:{DEVICE_ID}")
    weight_npu = weight.to(f"npu:{DEVICE_ID}") if weight is not None else None
    y_origin_npu = y_origin.to(f"npu:{DEVICE_ID}") if y_origin is not None else None

    golden_grad_x, golden_grad_w = swiglu_group_grad_golden(
        grad_y, x, weight=weight, y_origin=y_origin, clamp_limit=clamp_limit)

    try:
        if graph_mode:
            class Network(nn.Module):
                def __init__(self, clamp_limit, with_weight):
                    super().__init__()
                    self.clamp_limit = clamp_limit
                    self.with_weight = with_weight

                def forward(self, grad_y, x, weight=None, y_origin=None):
                    kw = {"clamp_limit": self.clamp_limit}
                    if self.with_weight:
                        kw["weight"] = weight
                        kw["y_origin"] = y_origin
                    grad_x, grad_weight = torch.ops.custom.swiglu_group_backward(
                        grad_y, x, **kw)
                    return grad_x, grad_weight

            from torchair.configs.compiler_config import CompilerConfig
            config = CompilerConfig()
            config.mode = "reduce-overhead"
            npu_backend = torchair.get_npu_backend(compiler_config=config)

            net = Network(clamp_limit, with_weight).to(f"npu:{DEVICE_ID}")
            net = torch.compile(net, fullgraph=True, backend=npu_backend, dynamic=False)
            grad_x_out, grad_w_out = net(grad_y_npu, x_npu, weight_npu, y_origin_npu)
        else:
            kw = {"clamp_limit": clamp_limit}
            if with_weight:
                kw["weight"] = weight_npu
                kw["y_origin"] = y_origin_npu
            grad_x_out, grad_w_out = torch.ops.custom.swiglu_group_backward(
                grad_y_npu, x_npu, **kw)
    except Exception as e:
        RESULTS.append(("RUNTIME_FAIL", label, str(e)))
        print(f"[RUNTIME_FAIL] {label}: {e}")
        return

    rtol = 1e-2 if dtype != torch.float32 else 1e-3
    atol = 1e-2 if dtype != torch.float32 else 1e-3

    fail_msgs = []
    if not torch.allclose(grad_x_out.cpu().float(), golden_grad_x.float(), rtol=rtol, atol=atol):
        max_diff = (grad_x_out.cpu().float() - golden_grad_x.float()).abs().max().item()
        fail_msgs.append(f"grad_x max_diff={max_diff:.6e}")

    if with_weight:
        if not torch.allclose(grad_w_out.cpu(), golden_grad_w, rtol=rtol, atol=atol):
            max_diff = (grad_w_out.cpu() - golden_grad_w).abs().max().item()
            fail_msgs.append(f"grad_weight max_diff={max_diff:.6e}")
    else:
        if grad_w_out is not None:
            fail_msgs.append("grad_weight should be None but got tensor")

    if fail_msgs:
        detail = "; ".join(fail_msgs)
        RESULTS.append(("PRECISION_FAIL", label, detail))
        print(f"[PRECISION_FAIL] {label}: {detail}")
    else:
        RESULTS.append(("PASS", label, ""))
        print(f"[PASS] {label}: grad_x={grad_x_out.shape}"
              + (f", grad_weight={grad_w_out.shape}" if with_weight else ""))


def _print_summary():
    print("\n" + "=" * 70)
    print(f"{'Status':<16} {'Case':<45} {'Detail'}")
    print("-" * 70)
    pass_n = fail_n = runtime_n = 0
    for status, label, detail in RESULTS:
        print(f"{status:<16} {label:<45} {detail}")
        if status == "PASS":
            pass_n += 1
        elif status == "PRECISION_FAIL":
            fail_n += 1
        else:
            runtime_n += 1
    print("-" * 70)
    print(f"Total: {len(RESULTS)}  PASS: {pass_n}  PRECISION_FAIL: {fail_n}  RUNTIME_FAIL: {runtime_n}")
    print("=" * 70)


if __name__ == "__main__":
    print("=" * 70)
    print("Eager mode tests")
    print("=" * 70)
    for dtype, clamp_limit, with_weight, T, H, desc in TEST_CONFIGS:
        _run_one(dtype, clamp_limit, with_weight, T, H, desc, graph_mode=False)

    print("\n" + "=" * 70)
    print("Graph mode tests (torch.compile + torchair)")
    print("=" * 70)
    for dtype, clamp_limit, with_weight, T, H, desc in TEST_CONFIGS:
        _run_one(dtype, clamp_limit, with_weight, T, H, desc, graph_mode=True)

    _print_summary()
