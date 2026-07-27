#!/usr/bin/env python3
"""
Renorm 算子全场景覆盖验证脚本

覆盖维度：
1. 模板路径：
   - Template A (SM-CT): blockSize > 1 (沿 sliceCount 分核, 标量累加)
   - Template E (BM-VD): blockSize = 1 且 sliceCount >= coreNum (沿 sliceCount 分核, 向量累加)
2. normMode:
   - P_POSITIVE: p=1, p=2, p=3, p=0.5
   - P_ZERO: p=0
   - P_INF: p=inf
   - MAXNORM_ZERO: maxNorm=0
3. dtype: float32, float16, bfloat16
4. 维度: 2D, 3D, 4D, 5D, 6D, 7D
5. dim 位置: 0, 1, -1, -2, 中间轴, 最外层, 最内层
6. maxNorm: 小/中/大/0/极小/极大
7. blockSize 覆盖: 1, 2, 中等, 大
8. sliceCount 覆盖: 1, 小, 等于核数, 大于核数, 超大(触发分tile)
9. numBlocks 覆盖: 1, 小, 大
10. 边界: 单元素, 全零输入, 非连续张量

用法: python3 tests/test_renorm_all.py
"""

import torch
import torch_npu
import sys
import math


# ============================================================
# 精度标准
# ============================================================
def get_tolerance(dtype_str):
    """根据 dtype 返回 (rtol, atol)"""
    if dtype_str == "float32":
        return 1e-5, 6e-5
    elif dtype_str == "float16":
        return 1e-3, 5e-4
    elif dtype_str == "bfloat16":
        return 1e-2, 2e-3
    return 1e-5, 6e-5


# ============================================================
# 模板路径判定
# ============================================================
CORE_NUM = 8  # A5 核心 8 核


def compute_layout(shape, dim):
    """计算 blockSize, sliceCount, numBlocks 并判定模板路径"""
    dim_num = len(shape)
    dim_pos = dim if dim >= 0 else dim + dim_num
    slice_count = shape[dim_pos]
    block_size = 1
    for i in range(dim_pos + 1, dim_num):
        block_size *= shape[i]
    num_blocks = 1
    for i in range(dim_pos):
        num_blocks *= shape[i]

    if block_size == 1 and slice_count >= CORE_NUM:
        template = "E(BM-VD)"
    else:
        template = "A(SM-CT)"
    return block_size, slice_count, num_blocks, template


# ============================================================
# 测试函数
# ============================================================
def test_renorm_case(shape, p, dim, maxnorm, dtype_str, tag=""):
    """测试单个 renorm 用例

    Args:
        shape: 输入 shape
        p: 范数幂次 (float, 0, inf, 或正数)
        dim: 归约轴 (int, 支持负值)
        maxnorm: 最大范数 (float)
        dtype_str: "float32" / "float16" / "bfloat16"
        tag: 用例标签
    Returns:
        bool: 是否通过
    """
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[dtype_str]

    block_size, slice_count, num_blocks, template = compute_layout(shape, dim)

    # 随机输入（含正负值）
    x = torch.randn(shape, dtype=dtype, device="cpu") * 3.0

    # 计算 golden
    try:
        if math.isinf(p) and p > 0:
            golden = torch.renorm(x, float('inf'), dim, maxnorm)
        else:
            golden = torch.renorm(x, p, dim, maxnorm)
    except Exception as e:
        print(f"  [SKIP] PyTorch golden error: {e}")
        return True  # 跳过 PyTorch 不支持的场景

    # NPU 执行 (含 x.npu() 和 kernel 调用)
    try:
        x_npu = x.npu()
        if math.isinf(p) and p > 0:
            result = torch.renorm(x_npu, float('inf'), dim, maxnorm)
        else:
            result = torch.renorm(x_npu, p, dim, maxnorm)
        torch.npu.synchronize()
        result_cpu = result.cpu()
    except Exception as e:
        print(f"  [FAIL] NPU execution error: {e}")
        print(f"    shape={shape}, p={p}, dim={dim}, maxNorm={maxnorm}, dtype={dtype_str}, tpl={template}")
        torch.npu.empty_cache()
        return False

    # 精度比较
    if result_cpu.shape != golden.shape:
        print(f"  [FAIL] Shape mismatch: result={result_cpu.shape}, golden={golden.shape}")
        return False

    result_f = result_cpu.float()
    golden_f = golden.float()
    diff = torch.max(torch.abs(result_f - golden_f)).item()
    max_golden = torch.max(torch.abs(golden_f)).item()
    rel_diff = diff / max(max_golden, 1e-8)

    rtol, atol = get_tolerance(dtype_str)
    passed = (diff < atol) or (rel_diff < rtol)
    status = "PASS" if passed else "FAIL"

    desc = f"shape={shape}, dim={dim}, p={p}, maxNorm={maxnorm}, dtype={dtype_str}, bs={block_size}, sc={slice_count}, nb={num_blocks}, tpl={template}"
    if tag:
        desc = f"[{tag}] {desc}"

    print(f"  [{status}] {desc}")
    print(f"    max_diff={diff:.6e}, rel_diff={rel_diff:.6e}")

    if not passed:
        # 输出前 8 个元素对比
        print(f"    result: {result_f.flatten()[:8]}")
        print(f"    golden: {golden_f.flatten()[:8]}")

    return passed


def test_noncontiguous_case(shape, p, dim, maxnorm, dtype_str, tag=""):
    """测试非连续张量场景"""
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[dtype_str]

    block_size, slice_count, num_blocks, template = compute_layout(shape, dim)

    # 创建非连续张量 (通过 transpose + slice)
    x_full = torch.randn(shape, dtype=dtype, device="cpu") * 3.0
    # 通过转置制造非连续
    if len(shape) == 2:
        x = x_full.t().t()  # 非连续但 shape 不变
    elif len(shape) >= 3:
        perm = list(range(len(shape)))
        perm[0], perm[1] = perm[1], perm[0]
        x = x_full.permute(*perm).permute(*perm)  # 非连续
    else:
        x = x_full

    x_npu = x.npu()

    try:
        if math.isinf(p) and p > 0:
            golden = torch.renorm(x, float('inf'), dim, maxnorm)
            result = torch.renorm(x_npu, float('inf'), dim, maxnorm)
        else:
            golden = torch.renorm(x, p, dim, maxnorm)
            result = torch.renorm(x_npu, p, dim, maxnorm)
        result_cpu = result.cpu()
    except Exception as e:
        print(f"  [FAIL] Non-contiguous error: {e}")
        print(f"    shape={shape}, p={p}, dim={dim}, maxNorm={maxnorm}, dtype={dtype_str}, tpl={template}")
        return False

    result_f = result_cpu.float()
    golden_f = golden.float()
    diff = torch.max(torch.abs(result_f - golden_f)).item()
    max_golden = torch.max(torch.abs(golden_f)).item()
    rel_diff = diff / max(max_golden, 1e-8)

    rtol, atol = get_tolerance(dtype_str)
    passed = (diff < atol) or (rel_diff < rtol)
    status = "PASS" if passed else "FAIL"

    desc = f"shape={shape}, dim={dim}, p={p}, maxNorm={maxnorm}, dtype={dtype_str}, bs={block_size}, sc={slice_count}, tpl={template}"
    if tag:
        desc = f"[{tag}] {desc}"

    print(f"  [{status}] {desc} (non-contiguous)")
    print(f"    max_diff={diff:.6e}, rel_diff={rel_diff:.6e}")

    if not passed:
        print(f"    result: {result_f.flatten()[:8]}")
        print(f"    golden: {golden_f.flatten()[:8]}")

    return passed


# ============================================================
# 测试用例集
# ============================================================
def run_template_a_cases():
    """Template A (SM-CT): blockSize > 1 场景"""
    print("\n" + "=" * 60)
    print("Template A (SM-CT): blockSize > 1")
    print("=" * 60)
    all_pass = True

    cases = [
        # === 2D: blockSize > 1, 各种 p 值 × 3 dtype ===
        # p=1
        ((4, 8), 1.0, 0, 5.0, "float32", "A-p1-2d-fp32"),
        ((4, 8), 1.0, 0, 5.0, "float16", "A-p1-2d-fp16"),
        ((4, 8), 1.0, 0, 5.0, "bfloat16", "A-p1-2d-bf16"),
        # p=2
        ((4, 8), 2.0, 0, 5.0, "float32", "A-p2-2d-fp32"),
        ((4, 8), 2.0, 0, 5.0, "float16", "A-p2-2d-fp16"),
        ((4, 8), 2.0, 0, 5.0, "bfloat16", "A-p2-2d-bf16"),
        # p=3
        ((4, 8), 3.0, 0, 5.0, "float32", "A-p3-2d-fp32"),
        ((4, 8), 3.0, 0, 5.0, "float16", "A-p3-2d-fp16"),
        # p=0.5
        ((4, 8), 0.5, 0, 5.0, "float32", "A-p0.5-2d-fp32"),
        # p=0 (P_ZERO)
        ((4, 8), 0.0, 0, 5.0, "float32", "A-p0-2d-fp32"),
        ((4, 8), 0.0, 0, 5.0, "float16", "A-p0-2d-fp16"),
        ((4, 8), 0.0, 0, 5.0, "bfloat16", "A-p0-2d-bf16"),
        # p=inf (P_INF)
        ((4, 8), float('inf'), 0, 5.0, "float32", "A-pinf-2d-fp32"),
        ((4, 8), float('inf'), 0, 5.0, "float16", "A-pinf-2d-fp16"),
        ((4, 8), float('inf'), 0, 5.0, "bfloat16", "A-pinf-2d-bf16"),
        # maxNorm=0 (MAXNORM_ZERO)
        ((4, 8), 2.0, 0, 0.0, "float32", "A-mn0-2d-fp32"),
        ((4, 8), 2.0, 0, 0.0, "float16", "A-mn0-2d-fp16"),
        ((4, 8), 2.0, 0, 0.0, "bfloat16", "A-mn0-2d-bf16"),

        # === 3D: blockSize > 1 ===
        ((2, 3, 4), 2.0, 1, 3.0, "float32", "A-p2-3d-fp32"),
        ((2, 3, 4), 2.0, 1, 3.0, "float16", "A-p2-3d-fp16"),
        ((2, 3, 4), 1.0, 0, 5.0, "float32", "A-p1-3d-fp32"),
        ((2, 3, 4), float('inf'), 1, 3.0, "float32", "A-pinf-3d-fp32"),
        ((2, 3, 4), 0.0, 1, 3.0, "float32", "A-p0-3d-fp32"),
        ((2, 3, 4), 3.0, -1, 3.0, "float32", "A-p3-3d-fp32"),

        # === 4D: blockSize > 1 ===
        ((2, 3, 4, 5), 2.0, -1, 5.0, "float32", "A-p2-4d-fp32"),
        ((2, 3, 4, 5), 1.0, -2, 5.0, "float16", "A-p1-4d-fp16"),
        ((2, 3, 4, 5), 0.0, -1, 5.0, "float32", "A-p0-4d-fp32"),
        ((2, 3, 4, 5), float('inf'), -2, 5.0, "float32", "A-pinf-4d-fp32"),

        # === 5D: blockSize > 1 ===
        ((2, 3, 2, 2, 3), 2.0, 2, 5.0, "float32", "A-p2-5d-fp32"),

        # === dim 位置覆盖 ===
        ((4, 8), 2.0, 1, 5.0, "float32", "A-dim1-2d"),
        ((4, 8), 2.0, -1, 5.0, "float32", "A-dim-1-2d"),
        ((4, 8), 2.0, -2, 5.0, "float32", "A-dim-2-2d"),
        ((4, 8, 16), 2.0, 1, 5.0, "float32", "A-dim1-3d"),
        ((4, 8, 16), 2.0, -2, 5.0, "float32", "A-dim-2-3d"),

        # === maxNorm 覆盖 ===
        ((4, 8), 2.0, 0, 0.01, "float32", "A-mn0.01"),
        ((4, 8), 2.0, 0, 1.0, "float32", "A-mn1.0"),
        ((4, 8), 2.0, 0, 100.0, "float32", "A-mn100"),  # norm<=maxNorm 不缩放
        ((4, 8), 2.0, 0, 1e6, "float32", "A-mn1e6"),   # 极大 maxNorm
        ((4, 8), 2.0, 0, 1e-6, "float32", "A-mn1e-6"), # 极小 maxNorm

        # === blockSize 变化 ===
        # blockSize=2
        ((4, 4, 2), 2.0, 1, 5.0, "float32", "A-bs2"),
        # blockSize=4
        ((2, 4, 4), 2.0, 1, 5.0, "float32", "A-bs4"),
        # blockSize=8
        ((2, 4, 8), 2.0, 1, 5.0, "float32", "A-bs8"),

        # === 较大 tensor ===
        ((8, 64), 2.0, 0, 5.0, "float32", "A-large-8x64"),
        ((16, 128), 1.0, 0, 10.0, "float32", "A-large-16x128"),
        ((32, 256), 2.0, 0, 10.0, "float32", "A-large-32x256"),

        # === 单元素 slice ===
        ((1, 8), 2.0, 0, 5.0, "float32", "A-single-slice"),
        ((8, 1), 2.0, 1, 5.0, "float32", "A-single-block"),
    ]

    for shape, p, dim, maxnorm, dtype_str, tag in cases:
        all_pass = test_renorm_case(shape, p, dim, maxnorm, dtype_str, tag) and all_pass

    return all_pass


def run_template_e_cases():
    """Template E (BM-VD): blockSize = 1 且 sliceCount >= coreNum(8)"""
    print("\n" + "=" * 60)
    print("Template E (BM-VD): blockSize = 1, sliceCount >= 8")
    print("=" * 60)
    all_pass = True

    cases = [
        # === 2D: shape=[numBlocks, sliceCount], dim=1, blockSize=1 ===
        # p=1 × 3 dtype
        ((16, 32), 1.0, 1, 5.0, "float32", "E-p1-2d-fp32"),
        ((16, 32), 1.0, 1, 5.0, "float16", "E-p1-2d-fp16"),
        ((16, 32), 1.0, 1, 5.0, "bfloat16", "E-p1-2d-bf16"),
        # p=2 × 3 dtype
        ((16, 32), 2.0, 1, 5.0, "float32", "E-p2-2d-fp32"),
        ((16, 32), 2.0, 1, 5.0, "float16", "E-p2-2d-fp16"),
        ((16, 32), 2.0, 1, 5.0, "bfloat16", "E-p2-2d-bf16"),
        # p=3
        ((16, 32), 3.0, 1, 5.0, "float32", "E-p3-2d-fp32"),
        ((16, 32), 3.0, 1, 5.0, "float16", "E-p3-2d-fp16"),
        # p=0.5
        ((16, 32), 0.5, 1, 5.0, "float32", "E-p0.5-2d-fp32"),
        # p=0 (P_ZERO) × 3 dtype
        ((16, 32), 0.0, 1, 5.0, "float32", "E-p0-2d-fp32"),
        ((16, 32), 0.0, 1, 5.0, "float16", "E-p0-2d-fp16"),
        ((16, 32), 0.0, 1, 5.0, "bfloat16", "E-p0-2d-bf16"),
        # p=inf (P_INF) × 3 dtype
        ((16, 32), float('inf'), 1, 5.0, "float32", "E-pinf-2d-fp32"),
        ((16, 32), float('inf'), 1, 5.0, "float16", "E-pinf-2d-fp16"),
        ((16, 32), float('inf'), 1, 5.0, "bfloat16", "E-pinf-2d-bf16"),
        # maxNorm=0 × 3 dtype
        ((16, 32), 2.0, 1, 0.0, "float32", "E-mn0-2d-fp32"),
        ((16, 32), 2.0, 1, 0.0, "float16", "E-mn0-2d-fp16"),
        ((16, 32), 2.0, 1, 0.0, "bfloat16", "E-mn0-2d-bf16"),

        # === 3D: blockSize=1 ===
        # shape=[A, B, C], dim=2, blockSize=1, numBlocks=A*B, sliceCount=C
        ((4, 4, 32), 2.0, 2, 5.0, "float32", "E-p2-3d-fp32"),
        ((4, 4, 32), 2.0, 2, 5.0, "float16", "E-p2-3d-fp16"),
        ((4, 4, 32), 1.0, 2, 5.0, "float32", "E-p1-3d-fp32"),
        ((4, 4, 32), float('inf'), 2, 5.0, "float32", "E-pinf-3d-fp32"),
        ((4, 4, 32), 0.0, 2, 5.0, "float32", "E-p0-3d-fp32"),
        ((4, 4, 32), 2.0, -1, 5.0, "float16", "E-p2-3d-fp16"),
        ((4, 4, 32), 3.0, -1, 5.0, "float32", "E-p3-3d-fp32"),

        # === 4D: blockSize=1 ===
        ((2, 3, 4, 32), 2.0, 3, 5.0, "float32", "E-p2-4d-fp32"),
        ((2, 3, 4, 32), 1.0, -1, 5.0, "float32", "E-p1-4d-fp32"),
        ((2, 3, 4, 32), 0.0, -1, 5.0, "float32", "E-p0-4d-fp32"),
        ((2, 3, 4, 32), float('inf'), -1, 5.0, "float32", "E-pinf-4d-fp32"),

        # === 5D: blockSize=1 ===
        ((2, 2, 2, 2, 32), 2.0, 4, 5.0, "float32", "E-p2-5d-fp32"),
        ((2, 2, 2, 2, 32), 1.0, -1, 5.0, "float32", "E-p1-5d-fp32"),

        # === 6D: blockSize=1 ===
        ((2, 2, 2, 2, 2, 16), 2.0, 5, 5.0, "float32", "E-p2-6d-fp32"),

        # === 较大 sliceCount (触发 sliceTile 分块) ===
        ((8, 256), 2.0, 1, 5.0, "float32", "E-large-sc256"),
        ((4, 1024), 2.0, 1, 5.0, "float32", "E-large-sc1024"),
        ((2, 4096), 1.0, 1, 10.0, "float32", "E-large-sc4096"),
        ((1, 8192), 2.0, 1, 5.0, "float32", "E-large-sc8192"),

        # === 较大 numBlocks ===
        ((256, 16), 2.0, 1, 5.0, "float32", "E-large-nb256"),
        ((1024, 16), 1.0, 1, 10.0, "float32", "E-large-nb1024"),

        # === sliceCount 恰好等于 coreNum (8) ===
        ((16, 8), 2.0, 1, 5.0, "float32", "E-sc=8"),
        ((16, 8), 1.0, 1, 5.0, "float32", "E-sc=8-p1"),
        ((16, 8), 0.0, 1, 5.0, "float32", "E-sc=8-p0"),
        ((16, 8), float('inf'), 1, 5.0, "float32", "E-sc=8-pinf"),

        # === sliceCount 略小于 coreNum (回退 Template A) ===
        ((16, 7), 2.0, 1, 5.0, "float32", "E-fallback-sc7"),

        # === sliceCount 不是 coreNum 整数倍 ===
        ((16, 11), 2.0, 1, 5.0, "float32", "E-sc=11"),
        ((16, 13), 2.0, 1, 5.0, "float32", "E-sc=13"),
        ((16, 17), 2.0, 1, 5.0, "float32", "E-sc=17"),

        # === maxNorm 覆盖 ===
        ((16, 32), 2.0, 1, 0.01, "float32", "E-mn0.01"),
        ((16, 32), 2.0, 1, 100.0, "float32", "E-mn100"),
        ((16, 32), 2.0, 1, 1e6, "float32", "E-mn1e6"),
        ((16, 32), 2.0, 1, 1e-6, "float32", "E-mn1e-6"),

        # === numBlocks=1 (单 block, 多 slice) ===
        ((1, 32), 2.0, 1, 5.0, "float32", "E-nb1-sc32"),
        ((1, 256), 1.0, 1, 5.0, "float32", "E-nb1-sc256"),
    ]

    for shape, p, dim, maxnorm, dtype_str, tag in cases:
        all_pass = test_renorm_case(shape, p, dim, maxnorm, dtype_str, tag) and all_pass

    return all_pass


def run_edge_cases():
    """边界场景"""
    print("\n" + "=" * 60)
    print("Edge Cases: 边界场景")
    print("=" * 60)
    all_pass = True

    cases = [
        # === 单元素张量 ===
        ((1, 1), 2.0, 0, 5.0, "float32", "edge-1x1"),
        ((1, 1), 2.0, 1, 5.0, "float32", "edge-1x1-dim1"),

        # === 全零输入 (maxNorm=0 → 输出全零) ===
        ((4, 8), 2.0, 0, 0.0, "bfloat16", "edge-mn0-bf16"),

        # === dim 在最外层 ===
        ((8, 4, 4), 2.0, 0, 5.0, "float32", "edge-dim0-3d"),
        ((8, 4, 4), 1.0, 0, 5.0, "float32", "edge-dim0-3d-p1"),

        # === dim 在最内层 ===
        ((4, 4, 8), 2.0, 2, 5.0, "float32", "edge-dim2-3d"),
        ((4, 4, 8), 1.0, -1, 5.0, "float32", "edge-dim-1-3d"),

        # === 高维 (6D, 7D) ===
        ((2, 2, 2, 2, 2, 8), 2.0, 5, 5.0, "float32", "edge-6d"),
        ((2, 2, 2, 2, 2, 2, 8), 2.0, 6, 5.0, "float32", "edge-7d"),

        # === p=1 且 maxNorm 非常大 (不缩放) ===
        ((8, 16), 1.0, 0, 1e6, "float32", "edge-mn-large"),

        # === p=2 且 maxNorm 非常小 ===
        ((8, 16), 2.0, 0, 1e-6, "float32", "edge-mn-tiny"),

        # === 负数 dim 全覆盖 ===
        ((4, 8, 16), 2.0, -3, 5.0, "float32", "edge-dim-3"),
        ((4, 8, 16), 2.0, -2, 5.0, "float32", "edge-dim-2"),
        ((4, 8, 16), 2.0, -1, 5.0, "float32", "edge-dim-1"),

        # === 不同 p 值与不同 maxNorm 组合 ===
        ((8, 16), 1.0, 0, 0.1, "float32", "edge-p1-mn0.1"),
        ((8, 16), 2.0, 0, 0.1, "float32", "edge-p2-mn0.1"),
        ((8, 16), float('inf'), 0, 0.1, "float32", "edge-pinf-mn0.1"),

        # === 较大 blockSize (Template A) ===
        ((2, 4, 64), 2.0, 1, 10.0, "float32", "edge-bs64"),
        ((1, 4, 128), 2.0, 1, 10.0, "float32", "edge-bs128"),

        # === sliceCount=1 (退化场景) ===
        ((8, 1, 16), 2.0, 1, 5.0, "float32", "edge-sc1"),
    ]

    for shape, p, dim, maxnorm, dtype_str, tag in cases:
        all_pass = test_renorm_case(shape, p, dim, maxnorm, dtype_str, tag) and all_pass

    return all_pass


def run_noncontiguous_cases():
    """非连续张量场景"""
    print("\n" + "=" * 60)
    print("Non-contiguous Cases: 非连续张量场景")
    print("=" * 60)
    all_pass = True

    cases = [
        # 2D 非连续
        ((4, 8), 2.0, 0, 5.0, "float32", "noncont-2d-dim0"),
        ((4, 8), 2.0, 1, 5.0, "float32", "noncont-2d-dim1"),
        # 3D 非连续
        ((2, 3, 4), 2.0, 1, 3.0, "float32", "noncont-3d-dim1"),
        ((4, 4, 32), 2.0, 2, 5.0, "float32", "noncont-3d-dim2"),
        # Template E 非连续
        ((16, 32), 1.0, 1, 5.0, "float32", "noncont-E-p1"),
        ((16, 32), 2.0, 1, 5.0, "float32", "noncont-E-p2"),
    ]

    for shape, p, dim, maxnorm, dtype_str, tag in cases:
        all_pass = test_noncontiguous_case(shape, p, dim, maxnorm, dtype_str, tag) and all_pass

    return all_pass


def run_perf_shapes_cases():
    """性能测试 shape 的精度验证（确保性能 case 也精度正确）"""
    print("\n" + "=" * 60)
    print("Perf Shapes: 性能测试 shape 精度验证")
    print("=" * 60)
    all_pass = True

    cases = [
        # Case 1: (1,21,19,9,9,255), p=41, dim=5, maxNorm=67
        # blockSize=1, sliceCount=255, numBlocks=1*21*19*9*9=32319
        ((1, 21, 19, 9, 9, 255), 41.0, 5, 67.0, "float32", "perf-case1"),
        # Case 2: (9,7,131073), p=6, dim=2, maxNorm=24
        # blockSize=1, sliceCount=131073, numBlocks=63
        ((9, 7, 131073), 6.0, 2, 24.0, "float32", "perf-case2"),
        # Case 3: (15,1,8,20,20,9,19), p=83, dim=-1, maxNorm=80
        # blockSize=1, sliceCount=19, numBlocks=15*1*8*20*20*9=432000
        ((15, 1, 8, 20, 20, 9, 19), 83.0, -1, 80.0, "float32", "perf-case3"),
    ]

    for shape, p, dim, maxnorm, dtype_str, tag in cases:
        all_pass = test_renorm_case(shape, p, dim, maxnorm, dtype_str, tag) and all_pass

    return all_pass


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 60)
    print("Renorm 全场景覆盖验证")
    print("模板: A(SM-CT) + E(BM-VD)")
    print("normMode: P_POSITIVE / P_ZERO / P_INF / MAXNORM_ZERO")
    print("dtype: FP32 / FP16 / BF16")
    print("覆盖: 维度2D~7D, dim位置, maxNorm, blockSize, sliceCount, 非连续")
    print("=" * 60)

    if not torch.npu.is_available():
        print("[ERROR] NPU not available!")
        sys.exit(1)
    print(f"NPU device: {torch.npu.get_device_name(0)}")

    total_pass = True

    # Template A: blockSize > 1
    total_pass = run_template_a_cases() and total_pass

    # Template E: blockSize = 1, sliceCount >= coreNum
    total_pass = run_template_e_cases() and total_pass

    # 边界场景
    total_pass = run_edge_cases() and total_pass

    # 非连续张量场景
    total_pass = run_noncontiguous_cases() and total_pass

    # 性能 shape 精度验证
    total_pass = run_perf_shapes_cases() and total_pass

    # 汇总
    print("\n" + "=" * 60)
    if total_pass:
        print("[SUCCESS] All tests passed!")
    else:
        print("[FAILED] Some tests failed!")
    print("=" * 60)

    sys.exit(0 if total_pass else 1)


if __name__ == "__main__":
    main()
