#!/usr/bin/env python3
"""最小化 SoftplusGrad E2E 验证"""
import os
os.environ["ASCEND_GLOBAL_LOG_LEVEL"] = "3"
os.environ["ASCEND_SLOG_PRINT_TO_STDOUT"] = "0"

import torch
import torch_npu

torch.npu.set_device(0)

# 测试 1: 最简单的 float32
print("Test 1: float32 basic")
x = torch.tensor([1.0, 2.0, 3.0], device="npu", requires_grad=True)
y = torch.nn.functional.softplus(x)
y.sum().backward()
print(f"  input: {x.detach().cpu()}")
print(f"  output: {y.detach().cpu()}")
print(f"  grad: {x.grad.cpu()}")
print("  PASS")

# 测试 2: float16
print("\nTest 2: float16")
x2 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float16, device="npu", requires_grad=True)
y2 = torch.nn.functional.softplus(x2)
y2.sum().backward()
print(f"  input: {x2.detach().cpu()}")
print(f"  output: {y2.detach().cpu()}")
print(f"  grad: {x2.grad.cpu()}")
print("  PASS")

print("\nAll tests passed!")
