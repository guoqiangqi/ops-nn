#!/usr/bin/env python3
"""Debug Template B: test single-core vs multi-core to isolate sync vs computation issues."""
import torch
import torch_npu
import os
import sys

os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "3"

def test_case(nb, sc, p, max_norm, label="", verbose=False):
    """Test a case and print norm comparison."""
    torch.manual_seed(42)
    x = torch.randn(nb, sc, dtype=torch.float32) * 3.0
    x_npu = x.npu()

    y_npu = torch.renorm(x_npu, p, -1, max_norm)
    torch.npu.synchronize()
    y_golden = torch.renorm(x.cpu(), p, -1, max_norm)

    max_diff = (y_npu.cpu() - y_golden).abs().max().item()

    # Compute golden norm (p-th root of sum of |x|^p)
    norm_golden = x.abs().pow(p).sum(dim=0).pow(1.0/p)

    # Compute NPU scale per slice: y = x * scale → scale = y / x (where x != 0)
    scale_npu = torch.zeros(sc, dtype=torch.float32)
    for s in range(sc):
        col = x[:, s]
        out = y_npu.cpu()[:, s]
        nonzero = col.abs() > 1e-10
        if nonzero.any():
            ratios = out[nonzero] / col[nonzero]
            scale_npu[s] = ratios.mean().item()

    # Infer NPU norm from scale: scale = max_norm / norm_root (where scale < 1)
    # norm_root = max_norm / scale
    norm_npu_inferred = torch.where(
        scale_npu < 0.9999,
        max_norm / scale_npu.clamp(min=1e-10),
        torch.tensor(max_norm, dtype=torch.float32)  # scale=1 → norm <= max_norm
    )

    passed = max_diff < 1e-3
    status = "PASS" if passed else "FAIL"
    print(f"  {label}: {status} max_diff={max_diff:.6e}")

    if verbose or not passed:
        print(f"    norm_golden[:8]={norm_golden[:8]}")
        print(f"    norm_npu[:8]  ={norm_npu_inferred[:8]}")
        print(f"    scale_npu[:8] ={scale_npu[:8]}")
        # Print norm difference for failing cases
        norm_diff = (norm_npu_inferred - norm_golden).abs()
        print(f"    norm_diff[:8] ={norm_diff[:8]}")
        # Count how many slices have norm_diff > 0.1
        bad_count = (norm_diff > 0.1).sum().item()
        print(f"    bad_slices(norm_diff>0.1)={bad_count}/{sc}")
        # Check direction: how many are too small vs too large
        too_small = (norm_npu_inferred < norm_golden - 0.01).sum().item()
        too_large = (norm_npu_inferred > norm_golden + 0.01).sum().item()
        correct = sc - too_small - too_large
        print(f"    direction: too_small={too_small} too_large={too_large} correct={correct}")

    need_scale = (norm_golden > max_norm).any().item()
    print(f"    need_scale={need_scale}, max_norm={max_norm}")

    return passed


def main():
    print("=== Template B Debug: Single-core vs Multi-core ===\n")

    all_pass = True

    # Test 1: Same maxNorm=5.0, varying nb to isolate core count effect
    print("--- Same maxNorm=5.0, varying nb (isolate core count) ---")
    for nb in [1, 2, 4, 8, 16, 32, 56]:
        if not test_case(nb, 16, 2.0, 5.0, f"nb={nb} sc=16 p=2 mn=5.0", verbose=True):
            all_pass = False
        print()

    # Test 2: Same maxNorm=0.1, varying nb
    print("--- Same maxNorm=0.1, varying nb ---")
    for nb in [1, 2, 4, 8, 16, 32, 56]:
        if not test_case(nb, 16, 2.0, 0.1, f"nb={nb} sc=16 p=2 mn=0.1"):
            all_pass = False
        print()

    # Test 3: nb=8 with different maxNorm values
    print("--- nb=8, varying maxNorm ---")
    for mn in [0.1, 1.0, 5.0, 10.0, 50.0]:
        if not test_case(8, 16, 2.0, mn, f"nb=8 sc=16 p=2 mn={mn}", verbose=True):
            all_pass = False
        print()

    # Test 4: Large sliceCount
    print("--- Large sliceCount ---")
    if not test_case(8, 8192, 2.0, 5.0, "nb=8 sc=8192 p=2 mn=5.0"):
        all_pass = False
    print()
    if not test_case(56, 8192, 2.0, 5.0, "nb=56 sc=8192 p=2 mn=5.0"):
        all_pass = False

    print("\n" + "=" * 50)
    if all_pass:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")
    sys.exit(0 if all_pass else 1)

if __name__ == "__main__":
    main()
