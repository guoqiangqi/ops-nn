# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""CPU Golden 计算模块 - fused_sgd（融合 SGD 优化器 step）

权威参考：docs/spec.yaml «math_semantics.formula» + tests/whitebox/golden_plugin.py
（逐子张量以 float32 中间精度计算，最终 cast 回原始 dtype，与 A5 RegBase kernel
「低精度 → fp32 中间 → CAST_RINT 回写」策略一致）。

7 步融合公式（逐元素，逐子张量）：
    g_scaled = grads / grad_scale        (grad_scale 提供时；否则 g_scaled = grads)
    g_max    = -g_scaled if maximize else g_scaled
    g_wd     = g_max + weight_decay * params
    v_next   = g_wd                                        if is_first_step 或无动量 buffer
               momentum * x + (1 - dampening) * g_wd       否则
    g_final  = g_wd + momentum * v_next   if nesterov
               v_next                     elif 有动量 buffer
               g_wd                       else
    params'  = params - lr * g_final      -> 输出 params
    grads'   = g_scaled                   -> 输出 grads
    y        = v_next                     -> 输出 y（动量 buffer）

输入顺序：params(list[Tensor]), grads(list[Tensor]), x(list[Tensor] 或空), grad_scale(Tensor 或 None)
输出顺序：(out_params: list, out_grads: list, out_y: list)
"""

import torch


def compute_golden_fused_sgd(
    params,
    grads,
    x=None,
    grad_scale=None,
    weight_decay: float = 0.0,
    momentum: float = 0.0,
    lr: float = 0.001,
    dampening: float = 0.0,
    nesterov: bool = False,
    maximize: bool = False,
    is_first_step: bool = True,
):
    """逐子张量 fp32 计算融合 SGD golden。

    params / grads / x 为 list[torch.Tensor]（CPU）；grad_scale 为 shape=[1] Tensor 或 None。
    返回 (out_params, out_grads, out_y)，每项为 list[torch.Tensor]，dtype 与对应输入一致。
    """
    weight_decay = float(weight_decay)
    momentum = float(momentum)
    lr = float(lr)
    dampening = float(dampening)
    nesterov = bool(nesterov)
    maximize = bool(maximize)
    is_first_step = bool(is_first_step)

    # grad_scale 标量值（None => 不缩放）
    s = None
    if grad_scale is not None:
        gs = grad_scale.to(torch.float32).reshape(-1)
        if gs.numel() > 0:
            s = float(gs[0].item())

    # x（动量 buffer）为空 list 视为 nullptr（无动量分支）
    has_x = isinstance(x, (list, tuple)) and len(x) > 0

    out_params, out_grads, out_y = [], [], []

    n = len(params)
    for i in range(n):
        theta_dtype = params[i].dtype
        grad_dtype = grads[i].dtype

        theta = params[i].to(torch.float32)
        g = grads[i].to(torch.float32)

        # Step1 梯度缩放
        g_tilde = g / s if (s is not None) else g
        # Step2 最大化取负
        g_hat = -g_tilde if maximize else g_tilde
        # Step3 权重衰减
        g_bar = g_hat + weight_decay * theta

        # Step4 动量更新
        if has_x and not is_first_step:
            v_prev = x[i].to(torch.float32)
            v_next = momentum * v_prev + (1.0 - dampening) * g_bar
        else:
            # 首步或无动量 buffer：v = g_bar
            v_next = g_bar

        # Step5 Nesterov / 标准动量
        if nesterov:
            g_final = g_bar + momentum * v_next
        elif has_x:
            g_final = v_next
        else:
            g_final = g_bar

        # Step6 参数更新
        theta_next = theta - lr * g_final

        out_params.append(theta_next.to(theta_dtype))
        out_grads.append(g_tilde.to(grad_dtype))
        # Step7 y（动量 buffer 输出）：dtype 跟随 x（有）否则 params
        if has_x:
            out_y.append(v_next.to(x[i].dtype))
        else:
            out_y.append(v_next.to(theta_dtype))

    return out_params, out_grads, out_y


# ============================================================================
# Golden 正确性自测（不依赖 NPU；对照手算/torch 参考值）
# ============================================================================

def test_golden_correctness() -> bool:
    """验证 golden 函数本身的正确性（对照解析解与分支覆盖）。"""
    all_passed = True

    def check(name, got, exp, atol=1e-5):
        nonlocal all_passed
        ok = torch.allclose(got.float(), exp.float(), atol=atol, rtol=1e-5)
        print(f"  {name}: {'PASS' if ok else 'FAIL'}")
        if not ok:
            print(f"    got ={got.flatten().tolist()}")
            print(f"    exp ={exp.flatten().tolist()}")
        all_passed = all_passed and ok
        return ok

    # T1: 最简 SGD（无动量/无缩放/无 wd）：θ' = θ - lr·g
    p = [torch.tensor([1.0, 2.0, 3.0])]
    g = [torch.tensor([0.5, 0.5, 0.5])]
    op, og, oy = compute_golden_fused_sgd(p, g, x=[], grad_scale=None, lr=0.1)
    check("T1 最简 SGD params", op[0], torch.tensor([0.95, 1.95, 2.95]))
    check("T1 最简 SGD grads(透传)", og[0], torch.tensor([0.5, 0.5, 0.5]))

    # T2: 梯度缩放 s=2 → g_scaled = g/2；params' = θ - lr·g_scaled
    p = [torch.tensor([1.0])]
    g = [torch.tensor([4.0])]
    gs = torch.tensor([2.0])
    op, og, oy = compute_golden_fused_sgd(p, g, x=[], grad_scale=gs, lr=1.0)
    check("T2 缩放 grads=g/s", og[0], torch.tensor([2.0]))
    check("T2 缩放 params", op[0], torch.tensor([-1.0]))  # 1 - 1*2

    # T3: maximize → ĝ = -g；params' = θ - lr·(-g) = θ + lr·g
    p = [torch.tensor([1.0])]
    g = [torch.tensor([0.5])]
    op, og, oy = compute_golden_fused_sgd(p, g, x=[], grad_scale=None, lr=1.0, maximize=True)
    check("T3 maximize params", op[0], torch.tensor([1.5]))

    # T4: weight_decay=0.1 → g_bar = g + 0.1·θ
    p = [torch.tensor([10.0])]
    g = [torch.tensor([1.0])]
    op, og, oy = compute_golden_fused_sgd(p, g, x=[], grad_scale=None, lr=1.0, weight_decay=0.1)
    # g_bar = 1 + 0.1*10 = 2 ; params' = 10 - 1*2 = 8
    check("T4 weight_decay params", op[0], torch.tensor([8.0]))

    # T5: 首步动量 → v = g_bar；y = v；有动量 g_final = v
    p = [torch.tensor([1.0])]
    g = [torch.tensor([0.5])]
    x = [torch.tensor([100.0])]  # 首步 v 应忽略 x
    op, og, oy = compute_golden_fused_sgd(p, g, x=x, grad_scale=None, lr=1.0,
                                          momentum=0.9, is_first_step=True)
    check("T5 首步动量 y=g_bar", oy[0], torch.tensor([0.5]))
    check("T5 首步动量 params", op[0], torch.tensor([0.5]))  # 1 - 1*0.5

    # T6: 非首步动量 → v = μ·v_prev + (1-damp)·g_bar
    p = [torch.tensor([1.0])]
    g = [torch.tensor([0.5])]
    x = [torch.tensor([1.0])]
    op, og, oy = compute_golden_fused_sgd(p, g, x=x, grad_scale=None, lr=1.0,
                                          momentum=0.9, dampening=0.0, is_first_step=False)
    # v = 0.9*1 + 1*0.5 = 1.4 ; g_final = v = 1.4 ; params = 1 - 1.4 = -0.4
    check("T6 非首步动量 y", oy[0], torch.tensor([1.4]))
    check("T6 非首步动量 params", op[0], torch.tensor([-0.4]))

    # T7: nesterov 非首步 → g_final = g_bar + μ·v_next
    p = [torch.tensor([1.0])]
    g = [torch.tensor([0.5])]
    x = [torch.tensor([1.0])]
    op, og, oy = compute_golden_fused_sgd(p, g, x=x, grad_scale=None, lr=1.0,
                                          momentum=0.9, dampening=0.0, nesterov=True,
                                          is_first_step=False)
    # v = 0.9*1 + 0.5 = 1.4 ; g_final = 0.5 + 0.9*1.4 = 1.76 ; params = 1 - 1.76 = -0.76
    check("T7 nesterov y", oy[0], torch.tensor([1.4]))
    check("T7 nesterov params", op[0], torch.tensor([-0.76]))

    # T8: 全零输入 → params 不变、动量为 0
    p = [torch.zeros(8)]
    g = [torch.zeros(8)]
    x = [torch.zeros(8)]
    op, og, oy = compute_golden_fused_sgd(p, g, x=x, grad_scale=None, lr=0.1,
                                          momentum=0.9, is_first_step=False)
    check("T8 全零 params 不变", op[0], torch.zeros(8))
    check("T8 全零 动量为 0", oy[0], torch.zeros(8))

    # T9: NaN 传播（对应元素位置）
    p = [torch.tensor([1.0, 2.0])]
    g = [torch.tensor([float("nan"), 0.5])]
    op, og, oy = compute_golden_fused_sgd(p, g, x=[], grad_scale=None, lr=1.0)
    nan_ok = torch.isnan(op[0][0]) and (not torch.isnan(op[0][1]))
    print(f"  T9 NaN 传播: {'PASS' if nan_ok else 'FAIL'}")
    all_passed = all_passed and bool(nan_ok)

    # T10: 多子张量 TensorList（逐槽独立）
    p = [torch.tensor([1.0]), torch.tensor([2.0, 2.0])]
    g = [torch.tensor([0.5]), torch.tensor([1.0, 1.0])]
    op, og, oy = compute_golden_fused_sgd(p, g, x=[], grad_scale=None, lr=1.0)
    check("T10 多槽 slot0", op[0], torch.tensor([0.5]))
    check("T10 多槽 slot1", op[1], torch.tensor([1.0, 1.0]))

    return all_passed


if __name__ == "__main__":
    ok = test_golden_correctness()
    print(f"\nGolden 自测: {'PASS' if ok else 'FAIL'}")
    import sys
    sys.exit(0 if ok else 1)
