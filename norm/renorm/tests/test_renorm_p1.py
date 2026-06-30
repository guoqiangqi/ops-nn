#!/usr/bin/env python3
"""
Renorm 算子 p=1 场景穿刺验证脚本

p=1: 1-范数（L1-norm）
  - 沿 dim 轴切片，对每个子张量计算 |x| 的求和（1-范数）
  - 若 norm > maxNorm: scale = maxNorm / norm，子张量 *= scale
  - 否则不缩放

PyTorch CPU 支持 p=1，golden 直接用 torch.renorm。

覆盖用例（TEST.md）：
  - L1 4.1: float32/float16/bfloat16, [4,8], p=1, dim=0, maxNorm=5.0
  - L1 4.2: dim 位置覆盖（0/1/-1/-2）
  - L1 4.4: maxNorm 覆盖（0.01/1.0/5.0/100.0）

用法: python3 test_renorm_p1.py
"""

import torch
import torch_npu


def test_renorm_p1(shape, dim, maxnorm, dtype_str, rtol, atol):
    """测试 renorm 算子 p=1 场景"""
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[dtype_str]

    # 随机输入（含正负值）
    x = torch.randn(shape, dtype=dtype, device="cpu") * 3.0
    x_npu = x.npu(2)

    golden = torch.renorm(x, 1.0, dim, maxnorm)

    try:
        result = torch.renorm(x_npu, 1.0, dim, maxnorm)
        result_cpu = result.cpu()
    except Exception as e:
        print(f"  [FAIL] NPU execution error: {e}")
        return False

    if result_cpu.shape != golden.shape:
        print(f"  [FAIL] Shape mismatch: result={result_cpu.shape}, golden={golden.shape}")
        return False

    result_f = result_cpu.float()
    golden_f = golden.float()
    diff = torch.max(torch.abs(result_f - golden_f)).item()
    max_golden = torch.max(torch.abs(golden_f)).item()
    rel_diff = diff / max(max_golden, 1e-8)

    passed = (diff < atol) or (rel_diff < rtol)
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] shape={shape}, dim={dim}, p=1, maxNorm={maxnorm}, dtype={dtype_str}")
    print(f"    max_diff={diff:.6e}, rel_diff={rel_diff:.6e}, rtol={rtol}, atol={atol}")
    if not passed:
        print(f"    result: {result_f.flatten()[:8]}")
        print(f"    golden: {golden_f.flatten()[:8]}")
    return passed


def main():
    print("=" * 60)
    print("Renorm p=1 (L1-范数) 穿刺验证")
    print("=" * 60)

    if not torch.npu.is_available():
        print("[ERROR] NPU not available!")
        return
    print(f"NPU device: {torch.npu.get_device_name(0)}")

    all_passed = True

    # 精度标准: FP32 atol=2^-14≈6.1e-5, FP16 atol=2^-11≈4.9e-4, BF16 atol=2^-9≈2e-3
    test_cases = [
        # L1 4.1: dtype 覆盖
        ((4, 8), 0, 5.0, "float32", 1e-5, 6e-5),
        ((4, 8), 0, 5.0, "float16", 1e-3, 5e-4),
        ((4, 8), 0, 5.0, "bfloat16", 1e-2, 2e-3),
        # L1 4.2: dim 位置覆盖
        ((4, 8), 1, 5.0, "float32", 1e-5, 6e-5),
        ((4, 8), -1, 5.0, "float32", 1e-5, 6e-5),
        ((4, 8), -2, 5.0, "float32", 1e-5, 6e-5),
        # L1 4.4: maxNorm 覆盖
        ((4, 8), 0, 1.0, "float32", 1e-5, 6e-5),
        ((4, 8), 0, 0.01, "float32", 1e-5, 6e-5),
        ((4, 8), 0, 100.0, "float32", 1e-5, 6e-5),  # norm<=maxNorm 不缩放
        # 3D tensor
        ((2, 3, 4), 1, 1.0, "float32", 1e-5, 6e-5),
        ((2, 3, 4), 0, 2.0, "float16", 1e-3, 5e-4),
        # 4D tensor
        ((2, 3, 4, 5), -1, 5.0, "float32", 1e-5, 6e-5),
        # 较大 tensor
        ((8, 64), 0, 5.0, "float32", 1e-5, 6e-5),
    ]

    print()
    for shape, dim, maxnorm, dtype_str, rtol, atol in test_cases:
        passed = test_renorm_p1(shape, dim, maxnorm, dtype_str, rtol, atol)
        all_passed = all_passed and passed

    print()
    print("=" * 60)
    if all_passed:
        print("[SUCCESS] All p=1 tests passed!")
    else:
        print("[FAILED] Some p=1 tests failed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
