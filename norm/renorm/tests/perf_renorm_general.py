#!/usr/bin/env python3
"""
Renorm 算子泛化性能测试脚本 — 用于 A2 vs A5 性能对比

覆盖维度:
  - sliceCount (A轴): 8, 16, 17, 19, 32, 64, 128, 255, 512, 1024, 4096, 131073
  - numBlocks (R轴): 10 ~ 432000
  - blockSize: 1 (Template B/E) 和 >1 (Template A)
  - p: 1, 2, 6, 41, 83, inf
  - dim: 最后一维 (-1) 和中间维度
  - dtype: float32

用法:
  python3 tests/perf_renorm_general.py
"""

import torch
import torch_npu
import time
import sys
import json


def run_perf_case(shape, p, dim, maxnorm, dtype=torch.float32, label=""):
    """运行单个性能用例，返回 (label, avg_us)"""
    # 确定性输入：用固定种子生成数据，保证 A2/A5 输入完全一致
    gen = torch.Generator(device="npu").manual_seed(42)
    x = torch.randn(shape, dtype=dtype, device="npu", generator=gen)

    # 预热
    for _ in range(5):
        _ = torch.renorm(x, p, dim, maxnorm)
    torch.npu.synchronize()

    # 正式计时
    repeat = 10
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(repeat):
        result = torch.renorm(x, p, dim, maxnorm)
    torch.npu.synchronize()
    end = time.perf_counter()

    avg_us = (end - start) / repeat * 1e6

    total_elements = 1
    for s in shape:
        total_elements *= s

    print(f"[PERF] {label} | shape={shape}, p={p}, dim={dim}, maxNorm={maxnorm}, dtype={dtype}")
    print(f"  total_elements={total_elements}, avg_time={avg_us:.2f}us")
    print()

    return avg_us


def main():
    print("=" * 70)
    print("Renorm 泛化性能测试 (A2/A5 对比)")
    print("=" * 70)

    if not torch.npu.is_available():
        print("[ERROR] NPU not available!")
        sys.exit(1)
    print(f"NPU device: {torch.npu.get_device_name(0)}")

    # 确定性输入：固定随机种子，保证 A2/A5 输入完全一致
    # 注：执行确定性由算子实现保证（SetAtomicAdd/Max 原子归约 + SyncAll 全局同步）
    torch.manual_seed(42)
    print(f"  seed=42 (确定性输入)")
    print()

    # === 泛化用例 ===
    # 格式: (shape, p, dim, maxNorm, label)
    cases = [
        # --- 原始 3 个性能用例 ---
        ((1, 21, 19, 9, 9, 255), 41, 5, 67.0, "orig-case1"),
        ((9, 7, 131073), 6, 2, 24.0, "orig-case2"),
        ((15, 1, 8, 20, 20, 9, 19), 83, -1, 80.0, "orig-case3"),

        # --- Template B (SM-TL): bs=1, sc>16, nb>=sc ---
        # 小 sc (19), 不同 nb
        ((432000, 19), 83, 1, 80.0, "B-sc19-nb432k"),
        ((100000, 19), 2, 1, 1.0, "B-sc19-nb100k"),
        ((10000, 19), 2, 1, 1.0, "B-sc19-nb10k"),
        ((1000, 19), 2, 1, 1.0, "B-sc19-nb1k"),
        # sc=17 (边界: 刚好 > 16)
        ((100000, 17), 2, 1, 1.0, "B-sc17-nb100k"),
        # sc=32, 不同 nb
        ((100000, 32), 2, 1, 1.0, "B-sc32-nb100k"),
        ((10000, 32), 2, 1, 1.0, "B-sc32-nb10k"),
        # sc=64
        ((10000, 64), 2, 1, 1.0, "B-sc64-nb10k"),
        ((10000, 64), 1, 1, 1.0, "B-sc64-nb10k-p1"),
        # sc=128
        ((1000, 128), 2, 1, 1.0, "B-sc128-nb1k"),
        ((1000, 128), 41, 1, 1.0, "B-sc128-nb1k-p41"),
        # sc=255, 不同 nb
        ((32319, 255), 41, 1, 67.0, "B-sc255-nb32k"),
        ((10000, 255), 2, 1, 1.0, "B-sc255-nb10k"),
        ((1000, 255), 2, 1, 1.0, "B-sc255-nb1k"),
        # sc=512
        ((1000, 512), 2, 1, 1.0, "B-sc512-nb1k"),
        # 大 sc, 小 nb (但 nb >= sc)
        ((1024, 1024), 2, 1, 1.0, "B-sc1024-nb1k"),
        # p=inf
        ((10000, 64), float('inf'), 1, 1.0, "B-sc64-nb10k-pinf"),

        # --- Template E (BM-VD): bs=1, sc<=16 或 nb<sc ---
        # sc=8 (<=16)
        ((100000, 8), 2, 1, 1.0, "E-sc8-nb100k"),
        ((10000, 8), 2, 1, 1.0, "E-sc8-nb10k"),
        # sc=16 (边界: =16, 不 > 16)
        ((100000, 16), 2, 1, 1.0, "E-sc16-nb100k"),
        ((10000, 16), 2, 1, 1.0, "E-sc16-nb10k"),
        # 大 sc, 小 nb (nb < sc)
        ((63, 131073), 6, 1, 24.0, "E-sc131k-nb63"),
        ((100, 255), 2, 1, 1.0, "E-sc255-nb100"),
        ((100, 1024), 2, 1, 1.0, "E-sc1024-nb100"),
        ((10, 4096), 2, 1, 1.0, "E-sc4096-nb10"),
        # p=inf
        ((10000, 16), float('inf'), 1, 1.0, "E-sc16-nb10k-pinf"),

        # --- Template A (SM-CT): bs>1 ---
        ((1000, 19, 8), 2, 1, 1.0, "A-bs8-sc19-nb1k"),
        ((100, 255, 8), 2, 1, 1.0, "A-bs8-sc255-nb100"),
        ((1000, 32, 4), 2, 1, 1.0, "A-bs4-sc32-nb1k"),
        ((100, 64, 16), 2, 1, 1.0, "A-bs16-sc64-nb100"),
        ((100, 128, 8), 2, 1, 1.0, "A-bs8-sc128-nb100"),

        # --- 多维 shape (实际场景) ---
        ((2, 4, 8, 128), 2, 2, 1.0, "multi-bs8-sc128-nb8"),
        ((4, 4, 4, 64), 2, 2, 1.0, "multi-bs64-sc4-nb16"),
        ((8, 16, 32, 64), 2, 2, 1.0, "multi-bs64-sc32-nb128"),
        ((1, 128, 256), 2, 1, 1.0, "multi-bs256-sc128-nb128"),
    ]

    results = []
    for shape, p, dim, maxnorm, label in cases:
        avg_us = run_perf_case(shape, p, dim, maxnorm, label=label)
        results.append({"label": label, "shape": str(shape), "p": p,
                        "dim": dim, "maxNorm": maxnorm, "avg_us": avg_us})

    # 汇总 (JSON 格式, 便于 A2/A5 对比)
    print("=" * 70)
    print("汇总:")
    print(f"{'Label':<30} {'Shape':<30} {'p':>8} {'dim':>4} {'avg_us':>10}")
    print("-" * 88)
    for r in results:
        p_str = str(r['p'])
        print(f"{r['label']:<30} {r['shape']:<30} {p_str:>8} {r['dim']:>4} {r['avg_us']:>10.2f}")
    print()

    # 输出 JSON (供对比脚本解析)
    print("=== JSON_START ===")
    print(json.dumps(results, indent=2))
    print("=== JSON_END ===")
    print("=" * 70)


if __name__ == "__main__":
    main()
