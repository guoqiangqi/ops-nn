#!/usr/bin/env python3
"""
NCHW vs NHWC depthwise conv2d output comparison.

Usage (run on 950 server after TTK dump):
  python3 compare_nchw_nhwc.py /path/to/dump_dir

Expects files in dump_dir:
  dw_compare_nchw_dyn_input_0.npy   (fmap NCHW)
  dw_compare_nchw_dyn_input_1.npy   (weight NCHW)
  dw_compare_nchw_dyn_output_0.npy  (output NCHW)
  dw_compare_nchw_golden_0.npy      (golden NCHW)
  dw_compare_nhwc_dyn_input_0.npy   (fmap NHWC)
  dw_compare_nhwc_dyn_input_1.npy   (weight HWCN)
  dw_compare_nhwc_dyn_output_0.npy  (output NHWC)
  dw_compare_nhwc_golden_0.npy      (golden NHWC)
"""
import sys
import os
import numpy as np

def load(dump_dir, prefix, suffix):
    path = os.path.join(dump_dir, f"{prefix}_{suffix}.npy")
    if not os.path.exists(path):
        path = os.path.join(dump_dir, f"{prefix}_{suffix}.bin")
        if not os.path.exists(path):
            print(f"WARNING: {prefix}_{suffix} not found in {dump_dir}")
            return None
    arr = np.load(path) if path.endswith('.npy') else np.fromfile(path, dtype=np.float16)
    return arr

def main():
    dump_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/dw_compare_dump"
    print(f"=== Loading from {dump_dir} ===\n")

    nchw_in = load(dump_dir, "dw_compare_nchw", "dyn_input_0")
    nchw_w = load(dump_dir, "dw_compare_nchw", "dyn_input_1")
    nchw_out = load(dump_dir, "dw_compare_nchw", "dyn_output_0")
    nchw_golden = load(dump_dir, "dw_compare_nchw", "golden_0")

    nhwc_in = load(dump_dir, "dw_compare_nhwc", "dyn_input_0")
    nhwc_w = load(dump_dir, "dw_compare_nhwc", "dyn_input_1")
    nhwc_out = load(dump_dir, "dw_compare_nhwc", "dyn_output_0")
    nhwc_golden = load(dump_dir, "dw_compare_nhwc", "golden_0")

    if nchw_in is not None:
        print(f"NCHW input shape: {nchw_in.shape}, dtype: {nchw_in.dtype}")
    if nhwc_in is not None:
        print(f"NHWC input shape: {nhwc_in.shape}, dtype: {nhwc_in.dtype}")

    if nchw_in is not None and nhwc_in is not None:
        nchw_in_t = nchw_in.transpose(0, 3, 1, 2) if nchw_in.shape != nhwc_in.shape else nchw_in
        in_equal = np.allclose(nchw_in_t.astype(np.float32), nhwc_in.astype(np.float32), atol=0.001)
        print(f"Inputs equal (after transpose): {in_equal}")
        if not in_equal:
            print("  WARNING: inputs differ - TTK may use different random seeds")
            print(f"  NCHW in[0,:3]: {nchw_in.flatten()[:3]}")
            print(f"  NHWC in[0,:3]: {nhwc_in.flatten()[:3]}")

    print()
    if nchw_w is not None and nhwc_w is not None:
        print(f"NCHW weight shape: {nchw_w.shape}")
        print(f"NHWC weight shape: {nhwc_w.shape}")
        if nchw_w.ndim == 4 and nhwc_w.ndim == 4:
            nchw_w_t = nchw_w.transpose(2, 3, 1, 0)
            w_equal = np.allclose(nchw_w_t.astype(np.float32), nhwc_w.astype(np.float32), atol=0.001)
            print(f"Weights equal (after transpose NCHW->HWCN): {w_equal}")

    print("\n" + "=" * 60)
    print("=== NCHW Results ===")
    print("=" * 60)
    if nchw_out is not None and nchw_golden is not None:
        print(f"Output shape: {nchw_out.shape}")
        print(f"Golden shape: {nchw_golden.shape}")
        diff = np.abs(nchw_out.astype(np.float32) - nchw_golden.astype(np.float32))
        print(f"Max diff:  {diff.max():.6f}")
        print(f"Mean diff: {diff.mean():.6f}")
        print(f"PASS: {diff.max() < 0.001}")
        print(f"Output[0:10]: {nchw_out.flatten()[:10]}")
        print(f"Golden[0:10]: {nchw_golden.flatten()[:10]}")
    else:
        print("NCHW output or golden not found!")

    print("\n" + "=" * 60)
    print("=== NHWC Results ===")
    print("=" * 60)
    if nhwc_out is not None and nhwc_golden is not None:
        print(f"Output shape: {nhwc_out.shape}")
        print(f"Golden shape: {nhwc_golden.shape}")
        diff = np.abs(nhwc_out.astype(np.float32) - nhwc_golden.astype(np.float32))
        print(f"Max diff:  {diff.max():.6f}")
        print(f"Mean diff: {diff.mean():.6f}")
        print(f"PASS: {diff.max() < 0.001}")
        print(f"Output[0:10]: {nhwc_out.flatten()[:10]}")
        print(f"Golden[0:10]: {nhwc_golden.flatten()[:10]}")
    else:
        print("NHWC output or golden not found!")

    print("\n" + "=" * 60)
    print("=== Cross-Format Comparison ===")
    print("=" * 60)
    if nchw_out is not None and nhwc_out is not None:
        if nchw_out.ndim == 4:
            nchw_out_t = nchw_out.transpose(0, 2, 3, 1)
        else:
            nchw_out_t = nchw_out
        cross_diff = np.abs(nchw_out_t.astype(np.float32) - nhwc_out.astype(np.float32))
        print(f"NCHW output (transposed to NHWC) vs NHWC output:")
        print(f"  Max diff:  {cross_diff.max():.6f}")
        print(f"  Mean diff: {cross_diff.mean():.6f}")
        print(f"  Equal:     {cross_diff.max() < 0.001}")
        print(f"  NCHW (as NHWC) [0:10]: {nchw_out_t.flatten()[:10]}")
        print(f"  NHWC           [0:10]: {nhwc_out.flatten()[:10]}")
    else:
        print("Cannot compare - missing output data")

    print("\n" + "=" * 60)
    print("=== Golden Comparison ===")
    print("=" * 60)
    if nchw_golden is not None and nhwc_golden is not None:
        if nchw_golden.ndim == 4:
            nchw_golden_t = nchw_golden.transpose(0, 2, 3, 1)
        else:
            nchw_golden_t = nchw_golden
        golden_diff = np.abs(nchw_golden_t.astype(np.float32) - nhwc_golden.astype(np.float32))
        print(f"NCHW golden (transposed) vs NHWC golden:")
        print(f"  Max diff:  {golden_diff.max():.6f}")
        print(f"  Equal:     {golden_diff.max() < 0.001}")
        print(f"  NCHW golden (as NHWC) [0:10]: {nchw_golden_t.flatten()[:10]}")
        print(f"  NHWC golden           [0:10]: {nhwc_golden.flatten()[:10]}")
    else:
        print("Cannot compare - missing golden data")

    print("\n" + "=" * 60)
    print("=== Independent PyTorch Golden Verification ===")
    print("=" * 60)
    try:
        import torch
        import torch.nn.functional as F
        if nhwc_in is not None and nhwc_w is not None:
            x = torch.from_numpy(nhwc_in.astype(np.float32))
            w = torch.from_numpy(nhwc_w.astype(np.float32))
            x_nchw = x.permute(0, 3, 1, 2)
            if w.ndim == 4:
                w_nchw = w.permute(3, 2, 0, 1)
            else:
                w_nchw = w
            out = F.conv2d(x_nchw, w_nchw, padding=1, groups=16)
            out_nhwc = out.permute(0, 2, 3, 1).numpy()

            if nhwc_golden is not None:
                torch_vs_golden = np.abs(out_nhwc - nhwc_golden.astype(np.float32))
                print(f"PyTorch golden vs TTK NHWC golden:")
                print(f"  Max diff: {torch_vs_golden.max():.6f}")
                print(f"  Equal:    {torch_vs_golden.max() < 0.01}")

            if nhwc_out is not None:
                torch_vs_out = np.abs(out_nhwc - nhwc_out.astype(np.float32))
                print(f"PyTorch golden vs NHWC kernel output:")
                print(f"  Max diff: {torch_vs_out.max():.6f}")
                print(f"  Equal:    {torch_vs_out.max() < 0.01}")
                print(f"  PyTorch [0:10]: {out_nhwc.flatten()[:10]}")
                print(f"  Kernel  [0:10]: {nhwc_out.flatten()[:10]}")
        else:
            print("Cannot verify - missing NHWC input/weight")
    except ImportError:
        print("PyTorch not available - skipping independent golden verification")

    print("\n" + "=" * 60)
    print("=== Diagnosis ===")
    print("=" * 60)
    nchw_pass = nchw_out is not None and nchw_golden is not None and \
                np.abs(nchw_out.astype(np.float32) - nchw_golden.astype(np.float32)).max() < 0.001
    nhwc_pass = nhwc_out is not None and nhwc_golden is not None and \
                np.abs(nhwc_out.astype(np.float32) - nhwc_golden.astype(np.float32)).max() < 0.001

    if nchw_pass and nhwc_pass:
        print("BOTH PASS - bug is fixed!")
    elif nchw_pass and not nhwc_pass:
        print("NCHW PASS + NHWC FAIL -> bug in NHWC kernel branch")
        if nchw_out is not None and nhwc_out is not None:
            if nchw_out.ndim == 4:
                nchw_out_t = nchw_out.transpose(0, 2, 3, 1)
            else:
                nchw_out_t = nchw_out
            cross = np.abs(nchw_out_t.astype(np.float32) - nhwc_out.astype(np.float32))
            if cross.max() < 0.001:
                print("  BUT: NCHW output == NHWC output (after transpose)")
                print("  -> Kernel output is CORRECT, golden is WRONG")
            else:
                print("  NCHW output != NHWC output -> kernel NHWC branch has bug")
    elif not nchw_pass and not nhwc_pass:
        print("BOTH FAIL -> likely golden.py issue or environment problem")
    else:
        print("NCHW FAIL + NHWC PASS -> unexpected, check NCHW path")

if __name__ == "__main__":
    main()
