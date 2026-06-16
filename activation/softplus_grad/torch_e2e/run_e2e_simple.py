#!/usr/bin/env python3
"""
SoftplusGrad torch-npu 简化 E2E 验证脚本
仅验证算子是否能被正确调用
"""

import os
os.environ.setdefault("ASCEND_GLOBAL_LOG_LEVEL", "3")     # ERROR 级
os.environ.setdefault("ASCEND_SLOG_PRINT_TO_STDOUT", "0") # 日志不直出 stdout

import torch
import torch_npu  # 注册 npu device

torch.npu.set_device(0)
device = "npu"

print("=" * 60)
print("SoftplusGrad torch-npu 简化 E2E 验证")
print("=" * 60)

# 测试用例 1: 基础 shape, float32
print("\n[Test 1] float32, shape=(8, 16)")
x1 = torch.randn(8, 16, dtype=torch.float32, device=device, requires_grad=True)
y1 = torch.nn.functional.softplus(x1, beta=1, threshold=20)
loss1 = y1.sum()
loss1.backward()
torch.npu.synchronize()
print(f"  input shape: {x1.shape}, dtype: {x1.dtype}")
print(f"  output shape: {y1.shape}, dtype: {y1.dtype}")
print(f"  grad shape: {x1.grad.shape}, dtype: {x1.grad.dtype}")
print(f"  output[0,:5]: {y1[0,:5].detach().cpu()}")
print(f"  grad[0,:5]:   {x1.grad[0,:5].cpu()}")
print("  ✅ Test 1 PASSED")

# 测试用例 2: float16
print("\n[Test 2] float16, shape=(4, 8)")
x2 = torch.randn(4, 8, dtype=torch.float16, device=device, requires_grad=True)
y2 = torch.nn.functional.softplus(x2, beta=2, threshold=15)
loss2 = y2.sum()
loss2.backward()
torch.npu.synchronize()
print(f"  input shape: {x2.shape}, dtype: {x2.dtype}")
print(f"  output shape: {y2.shape}, dtype: {y2.dtype}")
print(f"  grad shape: {x2.grad.shape}, dtype: {x2.grad.dtype}")
print(f"  output[0,:5]: {y2[0,:5].detach().cpu()}")
print(f"  grad[0,:5]:   {x2.grad[0,:5].cpu()}")
print("  ✅ Test 2 PASSED")

# CPU 参考验证
print("\n[CPU Reference] 验证精度")
x_cpu = torch.randn(8, 16, dtype=torch.float32, requires_grad=True)
y_cpu = torch.nn.functional.softplus(x_cpu, beta=1, threshold=20)
loss_cpu = y_cpu.sum()
loss_cpu.backward()

x_npu = x_cpu.detach().clone().to(device).requires_grad_(True)
y_npu = torch.nn.functional.softplus(x_npu, beta=1, threshold=20)
loss_npu = y_npu.sum()
loss_npu.backward()
torch.npu.synchronize()

# 对比
y_diff = (y_cpu - y_npu.cpu()).abs().max().item()
grad_diff = (x_cpu.grad - x_npu.grad.cpu()).abs().max().item()
print(f"  output max diff: {y_diff:.6e}")
print(f"  grad max diff:   {grad_diff:.6e}")

if y_diff < 1e-4 and grad_diff < 1e-4:
    print("  ✅ 精度验证通过")
else:
    print("  ❌ 精度验证失败")

print("\n" + "=" * 60)
print("E2E 验证完成")
print("=" * 60)
