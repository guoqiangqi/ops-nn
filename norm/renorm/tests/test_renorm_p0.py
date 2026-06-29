#!/usr/bin/env python3
"""
Renorm 算子 p=0 场景穿刺验证脚本

p=0: 0-范数（统计非零值个数）
  - 沿 dim 轴切片，对每个子张量统计非零元素个数（0-范数）
  - 若 nonzero_count > maxNorm: scale = maxNorm / nonzero_count，子张量 *= scale
  - 否则不缩放

注意：PyTorch CPU 不支持 p=0，golden 需手动实现。

覆盖用例（TEST.md）：
  - L0-004: float32, [3,4], p=0, dim=0, maxNorm=2.0
  - L1 4.3: p=0 值覆盖
  - L1 4.1: dtype 覆盖（FP32/FP16/BF16）

用法: python3 test_renorm_p0.py
"""

import torch
import torch_npu


def golden_renorm_p0(x, dim, maxnorm):
    """手动实现 p=0 的 renorm（PyTorch CPU 不支持 p=0）"""
    rank = x.dim()
    norm_dim = dim if dim >= 0 else dim + rank
    slice_count = x.shape[norm_dim]

    # 将 dim 轴交换到第 0 维，便于按切片处理
    perm = list(range(rank))
    perm[0], perm[norm_dim] = perm[norm_dim], perm[0]
    x_perm = x.permute(perm).contiguous()
    x_2d = x_perm.reshape(slice_count, -1)

    golden_2d = x_2d.clone()
    for i in range(slice_count):
        nonzero_count = (x_2d[i] != 0).sum().item()
        if nonzero_count > maxnorm:
            scale = maxnorm / nonzero_count
            golden_2d[i] = x_2d[i] * scale

    golden = golden_2d.reshape(x_perm.shape).permute(perm).contiguous()
    return golden


def make_input(shape, dtype):
    """生成含零值的随机输入（p=0 需要测试非零计数）"""
    x = torch.randn(shape, dtype=dtype, device="cpu") * 3.0
    # 制造一些零值，触发 0-范数缩放
    if len(shape) >= 2:
        x[0] = 0.0
        if x.shape[0] > 1:
            x[1, 0] = 0.0
    return x


def test_renorm_p0(shape, dim, maxnorm, dtype_str, rtol, atol):
    """测试 renorm 算子 p=0 场景"""
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[dtype_str]

    x = make_input(shape, dtype)
    x_npu = x.npu()

    golden = golden_renorm_p0(x, dim, maxnorm)

    try:
        result = torch.renorm(x_npu, 0, dim, maxnorm)
        result_cpu = result.cpu()
    except Exception as e:
        print(f"  [FAIL] NPU execution error: {e}")
        return False

    # 形状校验
    if result_cpu.shape != golden.shape:
        print(f"  [FAIL] Shape mismatch: result={result_cpu.shape}, golden={golden.shape}")
        return False

    # 精度对比（升 float32）
    result_f = result_cpu.float()
    golden_f = golden.float()
    diff = torch.max(torch.abs(result_f - golden_f)).item()
    max_golden = torch.max(torch.abs(golden_f)).item()
    rel_diff = diff / max(max_golden, 1e-8)

    passed = (diff < atol) or (rel_diff < rtol)
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] shape={shape}, dim={dim}, p=0, maxNorm={maxnorm}, dtype={dtype_str}")
    print(f"    max_diff={diff:.6e}, rel_diff={rel_diff:.6e}, rtol={rtol}, atol={atol}")
    if not passed:
        print(f"    result: {result_f.flatten()[:8]}")
        print(f"    golden: {golden_f.flatten()[:8]}")
    return passed


def main():
    print("=" * 60)
    print("Renorm p=0 (0-范数) 穿刺验证")
    print("=" * 60)

    if not torch.npu.is_available():
        print("[ERROR] NPU not available!")
        return
    print(f"NPU device: {torch.npu.get_device_name(0)}")

    all_passed = True

    # 精度标准: FP32 atol=2^-14≈6.1e-5, FP16 atol=2^-11≈4.9e-4, BF16 atol=2^-9≈2e-3
    test_cases = [
        # L0-004: FP32 基础功能
        ((3, 4), 0, 2.0, "float32", 1e-5, 6e-5),
        # dtype 覆盖
        ((3, 4), 0, 2.0, "float16", 1e-3, 5e-4),
        ((3, 4), 0, 2.0, "bfloat16", 1e-2, 2e-3),
        # dim 位置覆盖
        ((4, 6), 1, 3.0, "float32", 1e-5, 6e-5),
        ((4, 6), -1, 3.0, "float32", 1e-5, 6e-5),
        ((4, 6), -2, 3.0, "float32", 1e-5, 6e-5),
        # 不同 maxNorm
        ((3, 8), 0, 5.0, "float32", 1e-5, 6e-5),
        ((3, 8), 0, 1.0, "float32", 1e-5, 6e-5),
        # 3D tensor
        ((2, 3, 4), 1, 2.0, "float32", 1e-5, 6e-5),
        ((2, 3, 4), 0, 2.0, "float16", 1e-3, 5e-4),
        # 较大 tensor
        ((8, 64), 0, 10.0, "float32", 1e-5, 6e-5),
    ]

    print()
    for shape, dim, maxnorm, dtype_str, rtol, atol in test_cases:
        passed = test_renorm_p0(shape, dim, maxnorm, dtype_str, rtol, atol)
        all_passed = all_passed and passed

    print()
    print("=" * 60)
    if all_passed:
        print("[SUCCESS] All p=0 tests passed!")
    else:
        print("[FAILED] Some p=0 tests failed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
