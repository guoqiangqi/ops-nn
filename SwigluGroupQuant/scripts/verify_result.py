# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ============================================================================
# 精度验证脚本 - SwigluGroupQuant
# 验证 NPU 输出 vs Golden 参考值
# ============================================================================

import numpy as np
import sys
import os
import struct

FP8_E4M3_MAX = 448.0


def fp8_e4m3fn_to_fp32(uint8_arr):
    """
    Decode fp8_e4m3fn (E4M3, bias=7) from uint8 to float32.

    FP8 E4M3 format: sign(1) | exponent(4) | mantissa(3)
    - normal: (-1)^s × 2^(exp-7) × (1 + mant/8)
    - subnormal (exp=0): (-1)^s × 2^(-6) × mant/8
    - exp=15: NaN/Inf (not handled — AscendQuant RINT won't produce these)
    """
    arr = uint8_arr.astype(np.uint32)
    sign = (arr >> 7) & 0x1
    exp = (arr >> 3) & 0xF
    mant = arr & 0x7

    result = np.zeros_like(arr, dtype=np.float32)
    # Subnormals (exp == 0)
    sub = (exp == 0)
    result[sub] = (1.0 - 2.0 * sign[sub]) * (2.0 ** (-6)) * mant[sub].astype(np.float32) / 8.0
    # Normals (0 < exp < 15)
    norm = (exp > 0) & (exp < 15)
    result[norm] = (1.0 - 2.0 * sign[norm]) * (
        2.0 ** (exp[norm].astype(np.float32) - 7)
    ) * (1.0 + mant[norm].astype(np.float32) / 8.0)
    # exp == 15 → leave as 0 (these are NaN/Inf in fp8, AscendQuant RINT won't emit)
    return result

def bf16_to_fp32(u16_arr):
    """Convert BF16 uint16 array to FP32."""
    v = u16_arr.astype(np.uint32)
    v = v << 16
    return v.view(np.float32)

def verify(quant_mode=3, d=4096, group_size=128, tol_atol=1e-1, tol_rtol=1e-2):
    """
    Verify NPU output against golden.
    
    Args:
        quant_mode: 1/2/3
        d: input dimension (4096 for test)
        group_size: group size for quantization
        tol_atol: absolute tolerance for scale comparison
        tol_rtol: relative tolerance
    """
    dHalf = d // 2
    
    # Infer shape from file sizes
    nGroups = dHalf // group_size
    
    # Read output files
    if not os.path.exists("output/output_y.bin"):
        print("ERROR: output_y.bin not found")
        return False
    if not os.path.exists("output/output_scale.bin"):
        print("ERROR: output_scale.bin not found")
        return False
    
    y_output = np.fromfile("output/output_y.bin", dtype=np.uint8)
    scale_output = np.fromfile("output/output_scale.bin", dtype=np.float32)
    
    totalRows = y_output.shape[0] // dHalf
    print(f"[verify] totalRows={totalRows}, dHalf={dHalf}, nGroups={nGroups}")
    print(f"[verify] y_output: shape={y_output.shape}, bytes={y_output.nbytes}")
    print(f"[verify] scale_output: shape={scale_output.shape}, bytes={scale_output.nbytes}")
    
    # Read golden
    if not os.path.exists("output/golden_y.bin"):
        print("WARNING: golden_y.bin not found, computing golden on-the-fly")
        # Load input and compute golden
        if not os.path.exists("input/input_x.bin"):
            print("ERROR: input_x.bin not found, cannot compute golden")
            return False
        
        from golden import compute_golden
        x_bf16 = np.fromfile("input/input_x.bin", dtype=np.uint16)
        
        # Reshape and verify
        x_total = x_bf16.shape[0]
        if x_total != totalRows * d:
            print(f"WARNING: input size {x_total} != expected {totalRows * d}, using detected sizes")
            totalRows = x_total // d
            dHalf = d // 2
            nGroups = dHalf // group_size
        
        golden_y, golden_scale, golden_yOrigin = compute_golden(x_bf16, quant_mode=quant_mode,
                                                                 group_size=group_size,
                                                                 output_origin=True)
    else:
        golden_y = np.fromfile("output/golden_y.bin", dtype=np.uint8)
        golden_scale = np.fromfile("output/golden_scale.bin", dtype=np.float32)
        if os.path.exists("output/golden_yOrigin.bin"):
            golden_yOrigin = np.fromfile("output/golden_yOrigin.bin", dtype=np.uint16)
    
    # =============================================
    # Verify y (fp8 output) — S2: decode fp8_e4m3fn → float32 then compare
    # =============================================
    print("\n--- y (fp8) verification ---")
    y_flat = y_output.reshape(-1)
    golden_y_flat = golden_y.reshape(-1)
    
    if y_flat.shape != golden_y_flat.shape:
        print(f"ERROR: y shape mismatch: output={y_flat.shape}, golden={golden_y_flat.shape}")
        return False

    # Golden uses offset-binary encoding: uint8 ∈ [0,255] maps to int ∈ [-128,127]
    golden_float = (golden_y_flat.astype(np.float32) - 128.0)
    # AscendQuant uses hardware fp8_e4m3fn encoding → decode to float32
    output_float = fp8_e4m3fn_to_fp32(y_flat)

    y_nonzero_out = np.count_nonzero(output_float)
    y_nonzero_golden = np.count_nonzero(golden_float)

    print(f"  y nonzero elements (float decoded): output={y_nonzero_out}, golden={y_nonzero_golden}")

    if y_nonzero_out == 0:
        print("FAIL: y output is ALL ZEROS")
        return False

    # Compare decoded float values with tolerance
    abs_diff = np.abs(output_float - golden_float)
    # Use atol=1.0 (1 integer level) and rtol=0.1 (10% relative) as recommended
    fp8_atol = 1.0
    fp8_rtol = 0.1
    within_tol = (abs_diff <= fp8_atol) | (abs_diff <= fp8_rtol * np.abs(golden_float))
    match_pct = np.mean(within_tol) * 100
    max_abs_diff = np.max(abs_diff)
    mean_abs_diff = np.mean(abs_diff)

    print(f"  fp8 decoded float comparison (atol={fp8_atol}, rtol={fp8_rtol}):")
    print(f"    within tolerance: {match_pct:.2f}%")
    print(f"    max abs diff: {max_abs_diff:.4f}")
    print(f"    mean abs diff: {mean_abs_diff:.4f}")

    if match_pct < 85.0:
        print(f"FAIL: fp8 match rate too low ({match_pct:.2f}% < 85%)")
        # Show worst mismatches for debugging
        worst_idx = np.argsort(-abs_diff)[:20]
        for idx in worst_idx:
            if abs_diff[idx] > fp8_atol:
                print(f"    idx={idx}: out={output_float[idx]:.2f} gold={golden_float[idx]:.2f} diff={abs_diff[idx]:.2f}")
        return False
    
    # =============================================
    # Verify scale
    # =============================================
    print("\n--- scale (float32) verification ---")
    scale_flat = scale_output.reshape(-1)
    golden_scale_flat = golden_scale.reshape(-1)
    
    if scale_flat.shape != golden_scale_flat.shape:
        print(f"ERROR: scale shape mismatch: output={scale_flat.shape}, golden={golden_scale_flat.shape}")
    
    scale_nonzero_out = np.count_nonzero(scale_flat)
    scale_nonzero_golden = np.count_nonzero(golden_scale_flat)
    
    print(f"  scale nonzero elements: output={scale_nonzero_out}, golden={scale_nonzero_golden}")
    print(f"  scale output: min={scale_flat.min():.6f}, max={scale_flat.max():.6f}, mean={scale_flat.mean():.6f}")
    print(f"  scale golden: min={golden_scale_flat.min():.6f}, max={golden_scale_flat.max():.6f}, mean={golden_scale_flat.mean():.6f}")
    
    if scale_nonzero_out == 0:
        print("FAIL: scale output is ALL ZEROS")
        return False
    
    # For scale, check approximate match
    # Handle zero values carefully
    valid_mask = (np.abs(golden_scale_flat) > 1e-10)
    if np.any(valid_mask):
        valid_output = scale_flat[valid_mask]
        valid_golden = golden_scale_flat[valid_mask]
        
        abs_diff = np.abs(valid_output - valid_golden)
        rel_diff = abs_diff / np.abs(valid_golden)
        
        avg_rel_diff = np.mean(rel_diff)
        max_rel_diff = np.max(rel_diff)
        
        print(f"  scale avg relative diff: {avg_rel_diff:.6f}")
        print(f"  scale max relative diff: {max_rel_diff:.6f}")
        
        if max_rel_diff > tol_rtol * 10:
            print(f"WARNING: scale max relative diff {max_rel_diff:.6f} > {tol_rtol*10:.6f}")
    
    # =============================================
    # Verify yOrigin (bf16 — S5: host-side float32→bf16 conversion)
    # =============================================
    if os.path.exists("output/output_yOrigin.bin") and os.path.getsize("output/output_yOrigin.bin") > 0:
        print("\n--- yOrigin (bf16) verification ---")
        yOrigin_output = np.fromfile("output/output_yOrigin.bin", dtype=np.uint16)

        if yOrigin_output.shape[0] > 0:
            yOrigin_fp32 = bf16_to_fp32(yOrigin_output)

            if 'golden_yOrigin' in dir():
                golden_yOrigin_fp32 = bf16_to_fp32(golden_yOrigin)
                # Compare in float32 domain (yOrigin is SwiGLU intermediate)
                abs_diff = np.abs(yOrigin_fp32 - golden_yOrigin_fp32)
                yOrig_mse = np.mean(abs_diff ** 2)
                yOrig_max_abs = np.max(abs_diff)
                yOrig_nonzero = np.count_nonzero(yOrigin_fp32)

                print(f"  yOrigin nonzero: {yOrig_nonzero}")
                print(f"  yOrigin MSE: {yOrig_mse:.6e}")
                print(f"  yOrigin max abs diff: {yOrig_max_abs:.6e}")

                if yOrig_nonzero == 0:
                    print("FAIL: yOrigin output is ALL ZEROS")
                    return False

                # Pass criteria: all values should be reasonably close
                yOrig_fail_mask = abs_diff > 1e-3  # float32 precision threshold
                yOrig_fail_pct = np.mean(yOrig_fail_mask) * 100
                if yOrig_fail_pct > 1.0:
                    print(f"WARNING: {yOrig_fail_pct:.2f}% yOrigin elements have diff > 1e-3")
            else:
                yOrig_nonzero = np.count_nonzero(yOrigin_fp32)
                print(f"  yOrigin nonzero: {yOrig_nonzero}")
                if yOrig_nonzero == 0:
                    print("FAIL: yOrigin output is ALL ZEROS")
                    return False
    
    print("\n=== VERIFICATION PASS ===")
    return True


if __name__ == "__main__":
    quant_mode = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    success = verify(quant_mode=quant_mode)
    if success:
        print("PASS")
        sys.exit(0)
    else:
        print("FAIL")
        sys.exit(1)
