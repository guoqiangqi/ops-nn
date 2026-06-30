#!/usr/bin/env python3
"""
Renorm 算子性能测试脚本

性能测试用例：
| shape              | p | dim | maxNorm | 目标(us) |
|--------------------|---|-----|---------|----------|
| (1,21,19,9,9,255)  | 2 | 5   | 67      | 80       |
| (9,7,131073)       | 2 | 2   | 24      | 100      |

用法:
  # 直接运行（单次计时）
  python3 tests/perf_renorm.py

  # 用 msopprof 采集性能数据
  msprof op --warm-up=10 --output=./msprof_output python3 tests/perf_renorm.py
"""

import torch
import torch_npu
import time
import sys


def run_perf_case(shape, p, dim, maxnorm, dtype=torch.float32, target_us=None):
    """运行单个性能用例"""
    # 生成随机输入
    x = torch.randn(shape, dtype=dtype, device="npu")

    # 预热（避免首次运行开销）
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

    # 输出结果
    total_elements = 1
    for s in shape:
        total_elements *= s
    print(f"[PERF] shape={shape}, p={p}, dim={dim}, maxNorm={maxnorm}, dtype={dtype}")
    print(f"  total_elements={total_elements}, avg_time={avg_us:.2f}us")
    if target_us is not None:
        ratio = avg_us / target_us
        status = "PASS" if avg_us <= target_us else "FAIL"
        print(f"  target={target_us}us, ratio={ratio:.2f}x, status={status}")
    print()

    return avg_us


def main():
    print("=" * 60)
    print("Renorm 性能测试")
    print("=" * 60)

    if not torch.npu.is_available():
        print("[ERROR] NPU not available!")
        sys.exit(1)
    print(f"NPU device: {torch.npu.get_device_name(0)}")
    print()

    # 性能用例
    cases = [
        # (shape, p, dim, maxNorm, dtype, target_us)
        ((1, 21, 19, 9, 9, 255), 2, 5, 67.0, torch.float32, 80),
        ((9, 7, 131073), 2, 2, 24.0, torch.float32, 100),
    ]

    results = []
    for shape, p, dim, maxnorm, dtype, target in cases:
        avg_us = run_perf_case(shape, p, dim, maxnorm, dtype, target)
        results.append((shape, avg_us, target))

    # 汇总
    print("=" * 60)
    print("汇总:")
    all_pass = True
    for shape, avg_us, target in results:
        status = "PASS" if avg_us <= target else "FAIL"
        if avg_us > target:
            all_pass = False
        print(f"  {shape}: {avg_us:.2f}us / {target}us [{status}]")

    if all_pass:
        print("\n[SUCCESS] All performance targets met!")
    else:
        print("\n[FAILED] Some performance targets not met!")
    print("=" * 60)


if __name__ == "__main__":
    main()
