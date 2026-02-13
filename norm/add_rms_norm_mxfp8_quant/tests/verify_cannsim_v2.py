#!/usr/bin/env python3
"""
Verify cannsim output for AddRmsNormMxfp8Quant - v2 with detailed block analysis.
Focus on understanding the e8m0 scale discrepancy.
"""
import numpy as np
import struct
import math

def float_to_bf16(val):
    bits = struct.unpack('>I', struct.pack('>f', val))[0]
    return bits >> 16

def bf16_to_float(val_u16):
    bits = int(val_u16) << 16
    return struct.unpack('>f', struct.pack('>I', bits & 0xFFFFFFFF))[0]

def fp8_e4m3_to_float(val_u8):
    sign = (val_u8 >> 7) & 1
    exp = (val_u8 >> 3) & 0xF
    mant = val_u8 & 0x7
    if exp == 0:
        result = math.ldexp(mant, -9)
    elif exp == 15 and mant == 7:
        result = float('nan')
    else:
        result = math.ldexp(1.0 + mant / 8.0, exp - 7)
    return -result if sign else result

# ============================================================
# Generate test data
# ============================================================
batch = 2
hidden_size = 64
total_elements = batch * hidden_size

x1_bf16 = [float_to_bf16(-1.0 + 2.0 * i / (total_elements - 1)) for i in range(total_elements)]
x2_bf16 = [float_to_bf16(0.1 * math.sin(i)) for i in range(total_elements)]
gamma_bf16 = [float_to_bf16(0.8 + 0.4 * i / (hidden_size - 1)) for i in range(hidden_size)]

epsilon = 1e-6

# ============================================================
# Compute x_out and norm_out
# ============================================================
x_out_fp32 = []
for i in range(total_elements):
    x1_f = bf16_to_float(x1_bf16[i])
    x2_f = bf16_to_float(x2_bf16[i])
    x_out_fp32.append(x1_f + x2_f)

norm_out_fp32 = []
norm_out_bf16 = []

for row in range(batch):
    rs = row * hidden_size
    row_fp32 = x_out_fp32[rs:rs + hidden_size]
    sum_sq = sum(v * v for v in row_fp32)
    avg_factor = 1.0 / hidden_size
    var = sum_sq * avg_factor + epsilon
    rstd = 1.0 / math.sqrt(var)

    print(f"Row {row}: sum_sq={sum_sq:.6f}, var={var:.6f}, rstd={rstd:.6f}")

    for j in range(hidden_size):
        x_val = row_fp32[j]
        gamma_val = bf16_to_float(gamma_bf16[j])
        n = x_val * rstd * gamma_val
        n_bf16 = float_to_bf16(n)
        norm_out_fp32.append(n)
        norm_out_bf16.append(n_bf16)

# ============================================================
# Detailed block analysis
# ============================================================
BF16_EMASK = 0x7F80
LOWER_BOUND = 0x0400
BF16_EXP_INVSUB = 0x7F00

print("\n" + "="*80)
print("DETAILED BLOCK ANALYSIS")
print("="*80)

for row in range(batch):
    for blk in range(2):
        rs = row * hidden_size + blk * 32
        print(f"\n--- Row {row}, Block {blk} (elements {blk*32}-{blk*32+31}) ---")

        max_exp_val = 0
        max_abs_val = 0
        max_abs_idx = 0

        for j in range(32):
            idx = rs + j
            fp32_val = norm_out_fp32[idx]
            bf16_val_u16 = norm_out_bf16[idx]
            bf16_val_f = bf16_to_float(bf16_val_u16)
            exp_field = (bf16_val_u16 & BF16_EMASK)
            exp_biased = (exp_field >> 7) & 0xFF

            if exp_field > max_exp_val:
                max_exp_val = exp_field
            if abs(bf16_val_f) > max_abs_val:
                max_abs_val = abs(bf16_val_f)
                max_abs_idx = j

            # Print elements near or above 1.0
            if abs(bf16_val_f) >= 0.9 or j < 4 or j >= 28:
                print(f"  [{blk*32+j:2d}] fp32={fp32_val:9.5f}, bf16=0x{bf16_val_u16:04x} ({bf16_val_f:9.5f}), "
                      f"exp_field=0x{exp_field:04x} (biased={exp_biased})")

        max_exp_biased = (max_exp_val >> 7) & 0xFF
        print(f"\n  BLOCK SUMMARY:")
        print(f"    max_abs_value (bf16) = {max_abs_val:.6f} at local idx {max_abs_idx}")
        print(f"    maxExp = 0x{max_exp_val:04x} (biased exp field = {max_exp_biased})")

        # Kernel computation
        if max_exp_val < LOWER_BOUND:
            clamped = LOWER_BOUND
        else:
            clamped = max_exp_val
        shared_exp = clamped - LOWER_BOUND
        mx_scale = shared_exp >> 7
        inv_scale_bf16 = BF16_EXP_INVSUB - shared_exp
        inv_scale_f = bf16_to_float(inv_scale_bf16)

        print(f"    clamped maxExp = 0x{clamped:04x}")
        print(f"    sharedExp = 0x{shared_exp:04x}")
        print(f"    mxScale (integer Sub) = {mx_scale} (0x{mx_scale & 0xFF:02x})")
        print(f"    invScale = 0x{inv_scale_bf16:04x} ({inv_scale_f})")

        # Alternative: if Sub is bf16 subtraction
        clamped_f = bf16_to_float(clamped)
        lower_f = bf16_to_float(LOWER_BOUND)
        shared_f = clamped_f - lower_f
        shared_bf16 = float_to_bf16(shared_f)
        mx_scale_bf16sub = shared_bf16 >> 7

        print(f"    --- If Sub is bf16 arithmetic: ---")
        print(f"    clamped as bf16 float = {clamped_f}")
        print(f"    LOWER_BOUND as bf16 float = {lower_f}")
        print(f"    clamped - lower (bf16) = {shared_f}")
        print(f"    shared as bf16 uint16 = 0x{shared_bf16:04x}")
        print(f"    mxScale (bf16 Sub then >>7) = {mx_scale_bf16sub} (0x{mx_scale_bf16sub & 0xFF:02x})")

        # Alternative: maxExp_field directly
        print(f"    --- If mxScale = maxExp_field directly: ---")
        print(f"    mxScale = {max_exp_biased} (0x{max_exp_biased:02x})")

        # Alternative: maxExp_field + 1
        print(f"    --- If mxScale = maxExp_field + 1: ---")
        print(f"    mxScale = {max_exp_biased + 1} (0x{(max_exp_biased + 1) & 0xFF:02x})")

# ============================================================
# Check: what e8m0 value would produce the cannsim fp8 results?
# ============================================================
print("\n" + "="*80)
print("REVERSE ENGINEERING: What e8m0 gives cannsim fp8 output?")
print("="*80)

cannsim_y = [0xfc, 0xfb, 0xfb, 0xfc, 0xfd, 0xfd, 0xfc, 0xfb]
cannsim_yscale = [0x80, 0x80, 0x80, 0x81]

# For each cannsim y value, find what invScale would produce it from norm_out
for i in range(8):
    fp8_val = cannsim_y[i]
    fp8_float = fp8_e4m3_to_float(fp8_val)
    expected_norm = norm_out_fp32[i]
    expected_norm_bf16_f = bf16_to_float(norm_out_bf16[i])

    # quantized = norm_out_bf16 * invScale
    # So invScale = quantized / norm_out_bf16
    if abs(expected_norm_bf16_f) > 1e-10:
        needed_invScale = fp8_float / expected_norm_bf16_f
        needed_invScale_exp = math.log2(abs(needed_invScale)) if abs(needed_invScale) > 0 else 0
    else:
        needed_invScale = float('inf')
        needed_invScale_exp = float('inf')

    print(f"  y[{i}]=0x{fp8_val:02x} ({fp8_float:8.2f}), norm_bf16={expected_norm_bf16_f:8.4f}")
    print(f"    Needed invScale = {needed_invScale:.4f} (2^{needed_invScale_exp:.2f})")
    print(f"    If invScale=128: quantized = {expected_norm_bf16_f * 128:.2f}")
    print(f"    If invScale=256: quantized = {expected_norm_bf16_f * 256:.2f}")
    print(f"    If invScale=512: quantized = {expected_norm_bf16_f * 512:.2f}")
    print()

# ============================================================
# Check what invScale=256 produces (my computation)
# vs what invScale the cannsim might be using
# ============================================================
print("\n" + "="*80)
print("WHICH invScale PRODUCES THE CANNSIM RESULTS?")
print("="*80)

# If cannsim y[0] = 0xFC = -384, and this is cast_to_fp8(norm * invScale),
# then norm * invScale should round to -384.
# -384 = -(1+4/8)*2^8 = -1.5*256
# So norm * invScale should be in [-400, -368] (midpoint between -384 and -416 or -352)
# Actually for RINT: rounds to nearest even. fp8 values near -384:
# -352 (0xFB), -384 (0xFC), -416 (0xFD)
# So -384 is selected when norm*invScale is in [-368, -400)

norm_bf16_0 = bf16_to_float(norm_out_bf16[0])  # -1.367188
print(f"norm_out_bf16[0] = {norm_bf16_0}")
print(f"  * 128 = {norm_bf16_0 * 128:.2f}")
print(f"  * 256 = {norm_bf16_0 * 256:.2f}  → fp8 = -352 (0xFB)")
print(f"  * 280 = {norm_bf16_0 * 280:.2f}  → fp8 = -384 (0xFC)")
print(f"  * 512 = {norm_bf16_0 * 512:.2f}  → fp8 would saturate")

# But the cannsim x_out might be slightly different, leading to different norm_out
# Let's compute with cannsim x_out values
print("\n--- Using cannsim x_out values instead ---")
cannsim_xout = [-1.000000, -0.898438, -0.875000, -0.933594,
                -1.007812, -1.015625, -0.929688, -0.820312,
                -0.773438, -0.812500, -0.894531, -0.921875,
                -0.863281, -0.750000, -0.679688, -0.695312]

# Recompute RMS using cannsim x_out for first 16 values... but we need all 64
# For now, let's see how much the x_out difference affects things

print("\nDifferences in x_out (first 16):")
for i in range(16):
    my_xout = bf16_to_float(float_to_bf16(x_out_fp32[i]))
    cs_xout = cannsim_xout[i]
    print(f"  [{i:2d}] mine={my_xout:10.6f}, cannsim={cs_xout:10.6f}, diff={abs(my_xout-cs_xout):.6f}")
