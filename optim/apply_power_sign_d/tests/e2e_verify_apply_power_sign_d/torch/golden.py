#!/usr/bin/env python3
"""
CPU Golden 计算模块 - ApplyPowerSign

PowerSign optimizer update:
  m_out = beta * m + (1 - beta) * grad
  update = exp(logbase * sign_decay * sign(grad) * sign(m_out)) * grad
  var_out = var - lr * update
"""

import torch


def compute_golden(var, m, grad, lr, logbase, sign_decay, beta):
    """CPU golden: ApplyPowerSign optimizer step"""
    m_out = beta * m + (1.0 - beta) * grad
    sign_gm = torch.sign(grad) * torch.sign(m_out)
    update = torch.exp(logbase * sign_decay * sign_gm) * grad
    var_out = var - lr * update
    return var_out, m_out


def test_golden_correctness() -> bool:
    """验证 golden 函数本身的正确性"""
    test_cases = [
        {
            "name": "基本正数输入",
            "dtype": torch.float32,
            "inputs": [
                torch.tensor([1.0, 2.0]),   # var
                torch.tensor([0.1, 0.2]),   # m
                torch.tensor([0.5, 0.5]),   # grad
                torch.tensor([0.01]),       # lr
                torch.tensor([1.0]),        # logbase
                torch.tensor([0.1]),        # sign_decay
                torch.tensor([0.9]),        # beta
            ],
            "check_fn": lambda result: (
                result[0].shape == torch.Size([2]) and
                result[1].shape == torch.Size([2]) and
                torch.isfinite(result[0]).all() and
                torch.isfinite(result[1]).all()
            ),
        },
    ]

    all_passed = True
    for tc in test_cases:
        result = compute_golden(*tc["inputs"])
        passed = tc["check_fn"](result)
        print(f"  {tc['name']}: {'PASS' if passed else 'FAIL'}")
        if not passed:
            print(f"    var_out={result[0]}, m_out={result[1]}")
        all_passed = all_passed and passed

    return all_passed
