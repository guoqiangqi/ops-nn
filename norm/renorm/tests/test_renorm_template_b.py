#!/usr/bin/env python3
"""Test Template B (SM-TL) multi-core precision.

Template B triggers when blockSize==1 (ARA HighPrecision case).
Tests norm > maxNorm (scale < 1.0) which is the failing scenario.
"""
import torch
import torch_npu
import os
import sys

os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "1"

def run_case_2d(nb, sc, p, max_norm, dtype=torch.float32, runs=3):
    """Run a 2D test case (shape=[nb, sc], dim=-1) multiple times."""
    results = []
    for run_idx in range(runs):
        torch.manual_seed(42 + run_idx)
        # Use values that ensure norm > maxNorm (to trigger scale < 1.0)
        x = torch.randn(nb, sc, dtype=dtype) * 3.0
        x_npu = x.npu()

        try:
            y_npu = torch.renorm(x_npu, p, -1, max_norm)
            torch.npu.synchronize()
            y_golden = torch.renorm(x.cpu(), p, -1, max_norm)

            max_diff = (y_npu.cpu() - y_golden).abs().max().item()
            atol = 1e-3 if dtype == torch.float32 else 1e-2
            passed = max_diff < atol
            results.append(passed)
            status = "PASS" if passed else "FAIL"
            print(f"  Run {run_idx+1}: {status} max_diff={max_diff:.6e}")
            if not passed:
                norm_golden = x.abs().pow(p).sum(dim=0).pow(1.0/p)
                print(f"    norm_golden[:8]={norm_golden[:8]}")
                print(f"    max_norm={max_norm}, need_scale={((norm_golden > max_norm).any()).item()}")
        except Exception as e:
            results.append(False)
            print(f"  Run {run_idx+1}: ERROR {e}")
            return False

    return all(results)

def run_case_nd(shape, p, dim, max_norm, dtype=torch.float32, runs=1):
    """Run an N-D test case multiple times."""
    results = []
    for run_idx in range(runs):
        torch.manual_seed(42 + run_idx)
        x = torch.randn(*shape, dtype=dtype) * 3.0
        x_npu = x.npu()

        try:
            y_npu = torch.renorm(x_npu, p, dim, max_norm)
            torch.npu.synchronize()
            y_golden = torch.renorm(x.cpu(), p, dim, max_norm)

            max_diff = (y_npu.cpu() - y_golden).abs().max().item()
            atol = 1e-3 if dtype == torch.float32 else 1e-2
            passed = max_diff < atol
            results.append(passed)
            status = "PASS" if passed else "FAIL"
            print(f"  Run {run_idx+1}: {status} max_diff={max_diff:.6e}")
        except Exception as e:
            results.append(False)
            print(f"  Run {run_idx+1}: ERROR {e}")
            return False

    return all(results)

def main():
    print("=== Template B Multi-Core Precision Test ===")
    print("Testing blockSize=1 (ARA HighPrecision) with norm > maxNorm\n")

    all_pass = True

    # Test various numBlocks with p=2, maxNorm=5.0 (ensures norm > maxNorm)
    print("--- Multi-core tests (p=2.0, maxNorm=5.0, dim=-1) ---")
    for nb in [8, 16, 32, 56, 100, 200]:
        sc = 16
        p = 2.0
        mn = 5.0
        print(f"\nCase nb={nb} sc={sc} p={p} mn={mn}:")
        passed = run_case_2d(nb, sc, p, mn)
        if not passed:
            all_pass = False
            print(f"  => FAIL nb={nb}")
        else:
            print(f"  => PASS nb={nb}")

    # Test with p=1 (different normMode path)
    print("\n--- Multi-core tests (p=1.0, maxNorm=3.0, dim=-1) ---")
    for nb in [32, 56, 100]:
        sc = 16
        p = 1.0
        mn = 3.0
        print(f"\nCase nb={nb} sc={sc} p={p} mn={mn}:")
        passed = run_case_2d(nb, sc, p, mn)
        if not passed:
            all_pass = False
            print(f"  => FAIL nb={nb}")
        else:
            print(f"  => PASS nb={nb}")

    # sc<16 tests: previously failed due to L2 cache visibility issue
    # These are the key regression tests for the DataCacheCleanAndInvalid fix
    print("\n--- sc<16 tests (previously failed, now fixed) ---")
    for sc in [8, 4, 1]:
        for p in [2.0, 1.0]:
            nb = 100
            mn = 5.0 if p == 2.0 else 3.0
            print(f"\nCase nb={nb} sc={sc} p={p} mn={mn}:")
            passed = run_case_2d(nb, sc, p, mn)
            if not passed:
                all_pass = False
                print(f"  => FAIL nb={nb} sc={sc}")
            else:
                print(f"  => PASS nb={nb} sc={sc}")

    # sc=8 with various numBlocks (multi-core scaling)
    print("\n--- sc=8 multi-core scaling (p=2.0, maxNorm=5.0) ---")
    for nb in [8, 16, 32, 56, 100, 200]:
        sc = 8
        p = 2.0
        mn = 5.0
        print(f"\nCase nb={nb} sc={sc} p={p} mn={mn}:")
        passed = run_case_2d(nb, sc, p, mn)
        if not passed:
            all_pass = False
            print(f"  => FAIL nb={nb}")
        else:
            print(f"  => PASS nb={nb}")

    # Performance cases (should PASS - norm < maxNorm)
    print("\n--- Performance cases (norm < maxNorm, scale=1.0) ---")
    perf_cases = [
        ((1, 21, 19, 9, 9, 255), 41, 5, 67.0),
        ((9, 7, 131073), 6, 2, 24.0),
        ((15, 1, 8, 20, 20, 9, 19), 83, -1, 80.0),
    ]
    for idx, (shape, p, dim, mn) in enumerate(perf_cases):
        print(f"\nPerf Case{idx+1} shape={shape} p={p} dim={dim} mn={mn}:")
        passed = run_case_nd(shape, p, dim, mn, runs=1)
        if not passed:
            all_pass = False
            print(f"  => FAIL Perf Case{idx+1}")
        else:
            print(f"  => PASS Perf Case{idx+1}")

    print("\n" + "=" * 50)
    if all_pass:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")
    sys.exit(0 if all_pass else 1)

if __name__ == "__main__":
    main()
