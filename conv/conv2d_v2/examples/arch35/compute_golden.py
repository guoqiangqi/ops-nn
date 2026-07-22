#!/usr/bin/env python3
"""
Depthwise Conv2d golden calculator for NCHW and NHWC formats.

Parameters match the C++ aclnn example test_aclnn_conv2d_v2.cpp:
  batch=1, ci=16=groups, co=16, kh=kw=3, stride=1, pad=1, fp16

Usage:
  python3 compute_golden.py

Output:
  - NCHW golden (first 10 values)
  - NHWC golden (first 10 values)
  - Cross-format consistency check
  - Summary stats
"""

import math

# ============ Parameters (match C++ example) ============
BATCH = 1
CI = 16
CO = 16
GROUPS = 16
HI = 16
WI = 16
KH = 3
KW = 3
STRIDE_H = 1
STRIDE_W = 1
PAD_TOP = 1
PAD_LEFT = 1

HO = (HI + 2 * PAD_TOP - KH) // STRIDE_H + 1  # = 16
WO = (WI + 2 * PAD_LEFT - KW) // STRIDE_W + 1  # = 16


def fill_fmap():
    """Fill fmap[c,h,w] = (c*7 + h*3 + w) * 0.1 (deterministic, traceable)"""
    fmap = {}
    for c in range(CI):
        for h in range(HI):
            for w in range(WI):
                fmap[(c, h, w)] = (c * 7 + h * 3 + w) * 0.1
    return fmap


def fill_weight():
    """Fill weight = 0.5 for all elements"""
    weight = {}
    for c in range(CO):
        for kh in range(KH):
            for kw in range(KW):
                weight[(c, kh, kw)] = 0.5
    return weight


def fill_bias():
    """Fill bias[c] = c * 0.01"""
    return {c: c * 0.01 for c in range(CO)}


def compute_golden_nchw(fmap, weight, bias):
    """
    NCHW depthwise golden:
      output[n,c,h,w] = bias[c] + sum_{kh,kw} fmap[n,c,h+kh-pad, w+kw-pad] * weight[c,0,kh,kw]
      (boundary padded with 0)
    """
    output = []
    for n in range(BATCH):
        for c in range(CO):
            for h in range(HO):
                for w in range(WO):
                    val = bias[c]
                    for kh in range(KH):
                        for kw in range(KW):
                            ih = h * STRIDE_H + kh - PAD_TOP
                            iw = w * STRIDE_W + kw - PAD_LEFT
                            if 0 <= ih < HI and 0 <= iw < WI:
                                val += fmap[(c, ih, iw)] * weight[(c, kh, kw)]
                    output.append(val)
    return output


def compute_golden_nhwc(fmap, weight, bias):
    """
    NHWC depthwise golden:
      output[n,h,w,c] = bias[c] + sum_{kh,kw} fmap[n,h+kh-pad, w+kw-pad, c] * weight[c,0,kh,kw]
      (boundary padded with 0)
    """
    output = []
    for n in range(BATCH):
        for h in range(HO):
            for w in range(WO):
                for c in range(CO):
                    val = bias[c]
                    for kh in range(KH):
                        for kw in range(KW):
                            ih = h * STRIDE_H + kh - PAD_TOP
                            iw = w * STRIDE_W + kw - PAD_LEFT
                            if 0 <= ih < HI and 0 <= iw < WI:
                                val += fmap[(c, ih, iw)] * weight[(c, kh, kw)]
                    output.append(val)
    return output


def compare(a, b, eps=0.01):
    if len(a) != len(b):
        return False, f"size mismatch: {len(a)} vs {len(b)}"
    fail_count = 0
    max_diff = 0.0
    for i in range(len(a)):
        diff = abs(a[i] - b[i])
        if diff > max_diff:
            max_diff = diff
        if diff > eps:
            fail_count += 1
            if fail_count <= 5:
                print(f"  MISMATCH at [{i}]: nchw={a[i]:.6f} nhwc={b[i]:.6f} diff={diff:.6f}")
    if fail_count == 0:
        return True, f"all {len(a)} elements match (max_diff={max_diff:.6f}, eps={eps})"
    return False, f"{fail_count}/{len(a)} elements mismatch (max_diff={max_diff:.6f})"


def main():
    print("=" * 60)
    print("Depthwise Conv2d Golden Calculator")
    print(f"  batch={BATCH} ci={CI}=groups={GROUPS} co={CO}")
    print(f"  hi={HI} wi={WI} kh={KH} kw={KW} stride=({STRIDE_H},{STRIDE_W}) pad=({PAD_TOP},{PAD_LEFT})")
    print(f"  ho={HO} wo={WO} total_output={BATCH*CO*HO*WO}")
    print("=" * 60)

    fmap = fill_fmap()
    weight = fill_weight()
    bias = fill_bias()

    # Compute golden
    print("\n[1] Computing NCHW golden...")
    golden_nchw = compute_golden_nchw(fmap, weight, bias)
    print(f"    Done. {len(golden_nchw)} elements.")

    print("\n[2] Computing NHWC golden...")
    golden_nhwc = compute_golden_nhwc(fmap, weight, bias)
    print(f"    Done. {len(golden_nhwc)} elements.")

    # Print first 10 values
    print("\n[3] NCHW golden (first 10 values, layout [n][c][h][w]):")
    for i in range(min(10, len(golden_nchw))):
        c = (i // (HO * WO)) % CO
        h = (i // WO) % HO
        w = i % WO
        print(f"    output[0,{c},{h},{w}] = {golden_nchw[i]:.6f}")

    print("\n[4] NHWC golden (first 10 values, layout [n][h][w][c]):")
    for i in range(min(10, len(golden_nhwc))):
        h = (i // (WO * CO)) % HO
        w = (i // CO) % WO
        c = i % CO
        print(f"    output[0,{h},{w},{c}] = {golden_nhwc[i]:.6f}")

    # Cross-format consistency
    # NCHW output[n,c,h,w] should equal NHWC output[n,h,w,c] in value
    # But the linear order is different, so we verify element-wise by coordinate
    print("\n[5] Cross-format consistency (NCHW output[n,c,h,w] == NHWC output[n,h,w,c]):")
    mismatches = 0
    for n in range(BATCH):
        for c in range(CO):
            for h in range(HO):
                for w in range(WO):
                    nchw_idx = ((n * CO + c) * HO + h) * WO + w
                    nhwc_idx = ((n * HO + h) * WO + w) * CO + c
                    if abs(golden_nchw[nchw_idx] - golden_nhwc[nhwc_idx]) > 0.001:
                        mismatches += 1
                        if mismatches <= 3:
                            print(f"    MISMATCH at (n={n},c={c},h={h},w={w}): "
                                  f"nchw={golden_nchw[nchw_idx]:.6f} nhwc={golden_nhwc[nhwc_idx]:.6f}")
    if mismatches == 0:
        print("    PASS: All elements match across formats (same value, different layout)")
    else:
        print(f"    FAIL: {mismatches} mismatches")

    # Summary stats
    print("\n[6] Summary:")
    print(f"    Total elements: {len(golden_nchw)}")
    print(f"    NCHW: min={min(golden_nchw):.6f} max={max(golden_nchw):.6f} "
          f"mean={sum(golden_nchw)/len(golden_nchw):.6f}")
    print(f"    NHWC: min={min(golden_nhwc):.6f} max={max(golden_nhwc):.6f} "
          f"mean={sum(golden_nhwc)/len(golden_nhwc):.6f}")

    # Sample values for manual comparison with aclnn output
    print("\n[7] Sample values for aclnn comparison (first 10 NCHW):")
    print("    " + " ".join(f"{v:.4f}" for v in golden_nchw[:10]))
    print("\n[7] Sample values for aclnn comparison (first 10 NHWC):")
    print("    " + " ".join(f"{v:.4f}" for v in golden_nhwc[:10]))

    print("\n" + "=" * 60)
    print("Done. Compare these values with aclnn example output.")
    print("  aclnn NCHW 'First 10 results' should match [7] NCHW")
    print("  aclnn NHWC 'First 10 results' should match [7] NHWC")
    print("=" * 60)


if __name__ == "__main__":
    main()
