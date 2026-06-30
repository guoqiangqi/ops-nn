#!/usr/bin/env python3
"""
Renorm 算子 maxNorm=0 场景穿刺验证脚本

验证内容：
  - torch.renorm(input, p, dim, maxnorm=0) 在 NPU 上输出全零
  - 与 CPU golden 结果对比（CPU 上 maxnorm=0 也输出全零）
  - 测试多种 dtype: FP32, FP16, BF16
  - 测试多种 shape/dim 组合

用法: python3 test_renorm_maxnorm_zero.py
"""

import torch
import torch_npu
import numpy as np

def test_renorm_maxnorm_zero(shape, dim, p, dtype_str):
    """测试 renorm 算子 maxNorm=0 场景"""
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[dtype_str]

    # 创建随机输入
    x = torch.randn(shape, dtype=dtype, device="cpu")
    x_npu = x.npu(2)

    # CPU golden: torch.renorm(x, p, dim, maxnorm=0) 应输出全零
    # 注意：PyTorch CPU 不支持 p<=0 和 p=inf，但 maxNorm=0 时输出一定是全零
    try:
        golden = torch.renorm(x, p, dim, 0.0)
    except RuntimeError:
        # p<=0 或 p=inf 时 PyTorch 不支持，直接用全零作为 golden
        golden = torch.zeros_like(x)

    # NPU 计算
    try:
        result = torch.renorm(x_npu, p, dim, 0.0)
        result_cpu = result.cpu()
    except Exception as e:
        print(f"  [FAIL] NPU execution error: {e}")
        return False

    # 验证结果：输出应该全为零
    all_zero = torch.all(result_cpu == 0).item()

    # 验证输出形状
    shape_match = result_cpu.shape == golden.shape

    # 验证与 golden 对比
    if dtype == torch.float32:
        diff = torch.max(torch.abs(result_cpu - golden)).item()
    else:
        diff = torch.max(torch.abs(result_cpu.float() - golden.float())).item()

    passed = all_zero and shape_match and (diff < 1e-6)

    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] shape={shape}, dim={dim}, p={p}, dtype={dtype_str}")
    print(f"    all_zero={all_zero}, shape_match={shape_match}, max_diff={diff:.6e}")
    if not passed:
        print(f"    result sample: {result_cpu.flatten()[:10]}")
        print(f"    golden sample: {golden.flatten()[:10]}")

    return passed

def main():
    print("=" * 60)
    print("Renorm maxNorm=0 穿刺验证")
    print("=" * 60)

    # 检查 NPU 设备
    if torch.npu.is_available():
        device_name = torch.npu.get_device_name(0)
        print(f"NPU device: {device_name}")
    else:
        print("[ERROR] NPU not available!")
        return

    all_passed = True

    # 测试场景
    test_cases = [
        # 基本场景：2D tensor, dim=0, p=1
        ((4, 6), 0, 1.0, "float32"),
        ((4, 6), 0, 1.0, "float16"),
        ((4, 6), 0, 1.0, "bfloat16"),

        # 2D tensor, dim=1
        ((3, 8), 1, 2.0, "float32"),

        # 3D tensor
        ((2, 3, 4), 1, 1.0, "float32"),
        ((2, 3, 4), 0, 2.0, "float16"),

        # 负 dim
        ((4, 6), -1, 1.0, "float32"),

        # p=0 (0-范数)
        ((4, 6), 0, 0.0, "float32"),

        # p=inf (inf-范数)
        ((4, 6), 0, float('inf'), "float32"),

        # 较大 tensor
        ((8, 64), 0, 1.0, "float32"),
    ]

    for shape, dim, p, dtype_str in test_cases:
        passed = test_renorm_maxnorm_zero(shape, dim, p, dtype_str)
        all_passed = all_passed and passed

    print()
    print("=" * 60)
    if all_passed:
        print("[SUCCESS] All tests passed!")
    else:
        print("[FAILED] Some tests failed!")
    print("=" * 60)

if __name__ == "__main__":
    main()
