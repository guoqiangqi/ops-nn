#!/usr/bin/env python3
"""
Renorm 算子 p=inf 场景穿刺验证脚本

p=inf: inf-范数（绝对值最大）
  - 沿 dim 轴切片，对每个子张量计算 max(|x_i|)（inf-范数）
  - 若 norm > maxNorm: scale = maxNorm / norm，子张量 *= scale
  - 否则不缩放

注意：PyTorch CPU 对 p=inf 支持有限，golden 优先用 torch.renorm，失败则手动实现。

覆盖用例（TEST.md）：
  - L0-005: float32, [3,4], p=inf, dim=0, maxNorm=5.0
  - L1 4.3: p=inf 值覆盖

用法: python3 test_renorm_p_inf.py
"""

import torch
import torch_npu


def golden_renorm_pinf(x, dim, maxnorm):
    """计算 p=inf 的 golden，PyTorch 不支持时手动实现"""
    try:
        return torch.renorm(x, float('inf'), dim, maxnorm)
    except RuntimeError:
        rank = x.dim()
        norm_dim = dim if dim >= 0 else dim + rank
        slice_count = x.shape[norm_dim]
        perm = list(range(rank))
        perm[0], perm[norm_dim] = perm[norm_dim], perm[0]
        x_perm = x.permute(perm).contiguous()
        x_2d = x_perm.reshape(slice_count, -1)
        golden_2d = x_2d.clone()
        for i in range(slice_count):
            max_abs = torch.max(torch.abs(x_2d[i].float())).item()
            if max_abs > maxnorm and max_abs > 0:
                scale = maxnorm / max_abs
                golden_2d[i] = x_2d[i] * scale
        return golden_2d.reshape(x_perm.shape).permute(perm).contiguous()


def test_renorm_pinf(shape, dim, maxnorm, dtype_str, rtol, atol):
    """测试 renorm 算子 p=inf 场景"""
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[dtype_str]

    x = torch.randn(shape, dtype=dtype, device="cpu") * 3.0
    x_npu = x.npu(2)

    golden = golden_renorm_pinf(x, dim, maxnorm)

    try:
        result = torch.renorm(x_npu, float('inf'), dim, maxnorm)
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
    print(f"  [{status}] shape={shape}, dim={dim}, p=inf, maxNorm={maxnorm}, dtype={dtype_str}")
    print(f"    max_diff={diff:.6e}, rel_diff={rel_diff:.6e}, rtol={rtol}, atol={atol}")
    if not passed:
        print(f"    result: {result_f.flatten()[:8]}")
        print(f"    golden: {golden_f.flatten()[:8]}")
    return passed


def main():
    print("=" * 60)
    print("Renorm p=inf (inf-范数) 穿刺验证")
    print("=" * 60)

    if not torch.npu.is_available():
        print("[ERROR] NPU not available!")
        return
    print(f"NPU device: {torch.npu.get_device_name(0)}")

    all_passed = True

    # 精度标准: FP32 atol=2^-14≈6.1e-5, FP16 atol=2^-11≈4.9e-4, BF16 atol=2^-9≈2e-3
    test_cases = [
        # L0-005: FP32 基础功能
        ((3, 4), 0, 5.0, "float32", 1e-5, 6e-5),
        # dtype 覆盖
        ((3, 4), 0, 5.0, "float16", 1e-3, 5e-4),
        ((3, 4), 0, 5.0, "bfloat16", 1e-2, 2e-3),
        # dim 位置覆盖
        ((4, 6), 1, 2.0, "float32", 1e-5, 6e-5),
        ((4, 6), -1, 2.0, "float32", 1e-5, 6e-5),
        ((4, 6), -2, 2.0, "float32", 1e-5, 6e-5),
        # 不同 maxNorm
        ((3, 8), 0, 1.0, "float32", 1e-5, 6e-5),
        ((3, 8), 0, 100.0, "float32", 1e-5, 6e-5),  # norm<=maxNorm 不缩放
        # 3D tensor
        ((2, 3, 4), 1, 2.0, "float32", 1e-5, 6e-5),
        ((2, 3, 4), 0, 5.0, "float16", 1e-3, 5e-4),
        # 较大 tensor
        ((8, 64), 0, 5.0, "float32", 1e-5, 6e-5),
    ]

    print()
    for shape, dim, maxnorm, dtype_str, rtol, atol in test_cases:
        passed = test_renorm_pinf(shape, dim, maxnorm, dtype_str, rtol, atol)
        all_passed = all_passed and passed

    print()
    print("=" * 60)
    if all_passed:
        print("[SUCCESS] All p=inf tests passed!")
    else:
        print("[FAILED] Some p=inf tests failed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
