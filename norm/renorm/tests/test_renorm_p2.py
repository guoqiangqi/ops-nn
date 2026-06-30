#!/usr/bin/env python3
"""
Renorm 算子 p=2 场景穿刺验证脚本

p=2: 2-范数（L2-norm）
  - 沿 dim 轴切片，对每个子张量计算 sqrt(sum(x_i^2))（2-范数）
  - 若 norm > maxNorm: scale = maxNorm / norm，子张量 *= scale
  - 否则不缩放

PyTorch CPU 支持 p=2，golden 直接用 torch.renorm。

覆盖用例（TEST.md L0 门槛 + L1 功能）：
  - L0-001/002/003: FP32/FP16/BF16 基础功能
  - L0-006: dim=-1 最内层维
  - L0-007: maxNorm=0（输出全零）
  - L0-008: norm<=maxNorm（不缩放）
  - L0-009: 空 Tensor
  - L0-010: reduce 轴长度=1

用法: python3 test_renorm_p2.py
"""

import torch
import torch_npu


def golden_renorm_p2(x, dim, maxnorm):
    """计算 p=2 的 golden，处理 maxNorm=0 与空 tensor 边界"""
    if maxnorm == 0.0:
        return torch.zeros_like(x)
    try:
        return torch.renorm(x, 2.0, dim, maxnorm)
    except RuntimeError:
        # 空 tensor 等 PyTorch 不支持的场景，手动实现
        rank = x.dim()
        norm_dim = dim if dim >= 0 else dim + rank
        slice_count = x.shape[norm_dim]
        perm = list(range(rank))
        perm[0], perm[norm_dim] = perm[norm_dim], perm[0]
        x_perm = x.permute(perm).contiguous()
        x_2d = x_perm.reshape(slice_count, -1)
        golden_2d = x_2d.clone()
        for i in range(slice_count):
            norm_val = torch.sqrt(torch.sum(x_2d[i].float() ** 2)).item()
            if norm_val > maxnorm and norm_val > 0:
                scale = maxnorm / norm_val
                golden_2d[i] = x_2d[i] * scale
        return golden_2d.reshape(x_perm.shape).permute(perm).contiguous()


def test_renorm_p2(shape, dim, maxnorm, dtype_str, rtol, atol, label=""):
    """测试 renorm 算子 p=2 场景"""
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[dtype_str]

    x = torch.randn(shape, dtype=dtype, device="cpu") * 3.0
    x_npu = x.npu(2)

    golden = golden_renorm_p2(x, dim, maxnorm)

    try:
        result = torch.renorm(x_npu, 2.0, dim, maxnorm)
        result_cpu = result.cpu()
    except Exception as e:
        print(f"  [FAIL] NPU execution error: {e}")
        return False

    if result_cpu.shape != golden.shape:
        print(f"  [FAIL] Shape mismatch: result={result_cpu.shape}, golden={golden.shape}")
        return False

    # 空 Tensor 特殊处理：形状匹配且无元素，直接判 PASS
    if result_cpu.numel() == 0:
        passed = result_cpu.shape == golden.shape
        status = "PASS" if passed else "FAIL"
        tag = f" [{label}]" if label else ""
        print(f"  [{status}]{tag} shape={shape}, dim={dim}, p=2, maxNorm={maxnorm}, dtype={dtype_str} (empty tensor)")
        return passed

    result_f = result_cpu.float()
    golden_f = golden.float()
    diff = torch.max(torch.abs(result_f - golden_f)).item()
    max_golden = torch.max(torch.abs(golden_f)).item()
    rel_diff = diff / max(max_golden, 1e-8)

    passed = (diff < atol) or (rel_diff < rtol)
    status = "PASS" if passed else "FAIL"
    tag = f" [{label}]" if label else ""
    print(f"  [{status}]{tag} shape={shape}, dim={dim}, p=2, maxNorm={maxnorm}, dtype={dtype_str}")
    print(f"    max_diff={diff:.6e}, rel_diff={rel_diff:.6e}, rtol={rtol}, atol={atol}")
    if not passed:
        print(f"    result: {result_f.flatten()[:8]}")
        print(f"    golden: {golden_f.flatten()[:8]}")
    return passed


def main():
    print("=" * 60)
    print("Renorm p=2 (L2-范数) 穿刺验证")
    print("=" * 60)

    if not torch.npu.is_available():
        print("[ERROR] NPU not available!")
        return
    print(f"NPU device: {torch.npu.get_device_name(0)}")

    all_passed = True

    # 精度标准: FP32 atol=2^-14≈6.1e-5, FP16 atol=2^-11≈4.9e-4, BF16 atol=2^-9≈2e-3
    test_cases = [
        # L0-001/002/003: dtype 基础功能
        ((3, 4), 0, 5.0, "float32", 1e-5, 6e-5, "L0-001"),
        ((3, 4), 0, 5.0, "float16", 1e-3, 5e-4, "L0-002"),
        ((3, 4), 0, 5.0, "bfloat16", 1e-2, 2e-3, "L0-003"),
        # L0-006: dim=-1 最内层维
        ((2, 3), -1, 1.0, "float32", 1e-5, 6e-5, "L0-006"),
        # L0-007: maxNorm=0 输出全零
        ((2, 3), 0, 0.0, "float32", 1e-5, 6e-5, "L0-007"),
        # L0-008: norm<=maxNorm 不缩放
        ((3, 4), 0, 100.0, "float32", 1e-5, 6e-5, "L0-008"),
        # L0-009: 空 Tensor
        ((0, 4), 0, 5.0, "float32", 1e-5, 6e-5, "L0-009"),
        # L0-010: reduce 轴长度=1
        ((1, 4), 0, 5.0, "float32", 1e-5, 6e-5, "L0-010"),
        # L1 补充: dim 位置覆盖
        ((4, 8), 1, 5.0, "float32", 1e-5, 6e-5, ""),
        ((4, 8), -2, 5.0, "float32", 1e-5, 6e-5, ""),
        # 3D/4D tensor
        ((2, 3, 4), 1, 2.0, "float32", 1e-5, 6e-5, ""),
        ((2, 3, 4, 5), -1, 5.0, "float32", 1e-5, 6e-5, ""),
        # 较大 tensor
        ((8, 64), 0, 5.0, "float32", 1e-5, 6e-5, ""),
    ]

    print()
    for shape, dim, maxnorm, dtype_str, rtol, atol, label in test_cases:
        passed = test_renorm_p2(shape, dim, maxnorm, dtype_str, rtol, atol, label)
        all_passed = all_passed and passed

    print()
    print("=" * 60)
    if all_passed:
        print("[SUCCESS] All p=2 tests passed!")
    else:
        print("[FAILED] Some p=2 tests failed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
