#!/usr/bin/env python3
"""
Verify cannsim output for AddRmsNormMxfp8Quant operator.

Reproduces the exact computation from the C++ test example:
  Shape: [2, 64], bf16 input, fp8_e4m3fn output

Step-by-step:
  1. Generate same input data as C++ test
  2. Compute x_out = x1 + x2 (residual)
  3. Compute RMS norm: norm_out = (x1+x2) / RMS * gamma
  4. Simulate MXFP8 quantization (same algorithm as kernel)
  5. Compare with cannsim output
"""

import numpy as np
import struct
import math

# ============================================================
# BF16 utilities
# ============================================================

def float_to_bf16(val):
    """Convert float to bf16 (truncate lower 16 bits), returns uint16."""
    bits = struct.unpack('>I', struct.pack('>f', val))[0]
    return bits >> 16

def bf16_to_float(val_u16):
    """Convert bf16 uint16 to float."""
    bits = int(val_u16) << 16
    return struct.unpack('>f', struct.pack('>I', bits & 0xFFFFFFFF))[0]

def float_to_bf16_float(val):
    """Convert float to bf16 and back (simulate bf16 precision)."""
    return bf16_to_float(float_to_bf16(val))

# ============================================================
# FP8 E4M3FN utilities
# ============================================================

def fp8_e4m3_to_float(val_u8):
    """Decode fp8_e4m3fn to float."""
    sign = (val_u8 >> 7) & 1
    exp = (val_u8 >> 3) & 0xF
    mant = val_u8 & 0x7
    if exp == 0:
        result = math.ldexp(mant, -9)  # subnormal
    elif exp == 15 and mant == 7:
        result = float('nan')
    else:
        result = math.ldexp(1.0 + mant / 8.0, exp - 7)
    return -result if sign else result

def float_to_fp8_e4m3(val):
    """Encode float to fp8_e4m3fn (round to nearest even)."""
    if math.isnan(val):
        return 0x7F  # NaN
    sign = 0
    if val < 0:
        sign = 1
        val = -val
    if val == 0:
        return sign << 7
    # Max value: 448
    if val >= 448:
        return (sign << 7) | 0x7E  # max finite = 448? No, exp=15 mant=6 = (1+6/8)*256 = 448
    # Find exponent
    if val < math.ldexp(1, -9):  # smaller than smallest subnormal
        return sign << 7  # zero
    # Subnormal: val = mant * 2^(-9), mant in [0, 7]
    if val < math.ldexp(1, -6):  # 2^(1-7) = 2^(-6) is smallest normal
        mant = round(val / math.ldexp(1, -9))
        mant = min(mant, 7)
        return (sign << 7) | mant
    # Normal
    exp_unbiased = math.floor(math.log2(val))
    frac = val / math.ldexp(1, exp_unbiased) - 1.0  # fractional part
    mant = round(frac * 8)
    if mant >= 8:
        mant = 0
        exp_unbiased += 1
    exp_biased = exp_unbiased + 7
    if exp_biased >= 15:
        exp_biased = 15
        # Recalculate mantissa for exp=15
        frac = val / math.ldexp(1, 15 - 7) - 1.0
        mant = round(frac * 8)
        if mant > 6:
            mant = 6  # cap at max finite (exp=15, mant=6)
        mant = max(mant, 0)
    if exp_biased < 1:
        exp_biased = 0
        mant = round(val / math.ldexp(1, -9))
        mant = min(mant, 7)
    return (sign << 7) | (exp_biased << 3) | mant

# ============================================================
# Generate test data (same as C++ test)
# ============================================================

batch = 2
hidden_size = 64
scale_size = (hidden_size + 31) // 32  # ceil(64/32) = 2
scale_align = (scale_size + 1) // 2 * 2  # ceil_align(2, 2) = 2
total_elements = batch * hidden_size
total_scale_elements = batch * scale_align

print(f"Shape: [{batch}, {hidden_size}]")
print(f"scale_size={scale_size}, scale_align={scale_align}")
print(f"total_elements={total_elements}, total_scale_elements={total_scale_elements}")
print()

# x1: values from -1.0 to 1.0
x1_bf16 = []
for i in range(total_elements):
    val = -1.0 + 2.0 * i / (total_elements - 1)
    x1_bf16.append(float_to_bf16(val))

# x2 (residual): small values around 0
x2_bf16 = []
for i in range(total_elements):
    val = 0.1 * math.sin(i)
    x2_bf16.append(float_to_bf16(val))

# gamma: values around 1.0
gamma_bf16 = []
for i in range(hidden_size):
    val = 0.8 + 0.4 * i / (hidden_size - 1)
    gamma_bf16.append(float_to_bf16(val))

epsilon = 1e-6

# ============================================================
# Step 1: Compute x_out = x1 + x2 (in fp32, store as bf16)
# ============================================================

x_out_fp32 = []  # fp32 intermediate for RMS norm
x_out_bf16 = []  # bf16 output for CopyOut

for i in range(total_elements):
    x1_f = bf16_to_float(x1_bf16[i])
    x2_f = bf16_to_float(x2_bf16[i])
    s = x1_f + x2_f  # fp32 add
    x_out_fp32.append(s)
    x_out_bf16.append(float_to_bf16(s))

print("===== x_out verification (first 16 values) =====")
# Cannsim values for comparison
cannsim_xout = [-1.000000, -0.898438, -0.875000, -0.933594,
                -1.007812, -1.015625, -0.929688, -0.820312,
                -0.773438, -0.812500, -0.894531, -0.921875,
                -0.863281, -0.750000, -0.679688, -0.695312]

for i in range(16):
    computed = bf16_to_float(x_out_bf16[i])
    expected = cannsim_xout[i]
    diff = abs(computed - expected)
    match = "OK" if diff < 0.01 else "MISMATCH"
    print(f"  x_out[{i:2d}]: computed={computed:10.6f}, cannsim={expected:10.6f}, diff={diff:.6f} [{match}]")

# ============================================================
# Step 2: Compute RMS norm (per row)
# ============================================================

norm_out = []  # fp32 norm output
norm_out_bf16_val = []  # as bf16 uint16 for MXFP8 quantization

for row in range(batch):
    row_start = row * hidden_size
    row_fp32 = x_out_fp32[row_start:row_start + hidden_size]

    # sum of squares
    sum_sq = sum(v * v for v in row_fp32)
    avg_factor = 1.0 / hidden_size
    var = sum_sq * avg_factor + epsilon

    # rstd = 1/sqrt(var) - kernel uses Newton refinement, but result should be close
    rstd = 1.0 / math.sqrt(var)

    print(f"\nRow {row}: sum_sq={sum_sq:.6f}, var={var:.6f}, rstd={rstd:.6f}")

    # norm_out = x * rstd * gamma
    row_norm = []
    row_norm_bf16 = []
    for j in range(hidden_size):
        x_val = row_fp32[j]  # fp32
        gamma_val = bf16_to_float(gamma_bf16[j])  # load gamma as bf16->fp32
        n = x_val * rstd * gamma_val
        # Store as bf16 (this is what the kernel does before MXFP8 quant)
        n_bf16 = float_to_bf16(n)
        row_norm.append(n)
        row_norm_bf16.append(n_bf16)
    norm_out.extend(row_norm)
    norm_out_bf16_val.extend(row_norm_bf16)

print("\n===== norm_out (first 16 values, before quantization) =====")
for i in range(16):
    fp32_val = norm_out[i]
    bf16_val = bf16_to_float(norm_out_bf16_val[i])
    print(f"  norm_out[{i:2d}]: fp32={fp32_val:10.6f}, bf16={bf16_val:10.6f}, bf16_hex=0x{norm_out_bf16_val[i]:04x}")

# ============================================================
# Step 3: Simulate MXFP8 quantization (same algorithm as kernel)
# ============================================================

LOWER_BOUND_E4M3 = 0x0400
BF16_EMASK = 0x7F80
BF16_EXP_INVSUB = 0x7F00
BF16_INF = 0x7F80
MX_BLOCK_SIZE = 32

print("\n===== MXFP8 Quantization Simulation =====")

all_y_fp8 = []
all_y_scale = []

for row in range(batch):
    row_start = row * hidden_size
    num_blocks = (hidden_size + MX_BLOCK_SIZE - 1) // MX_BLOCK_SIZE

    for blk in range(num_blocks):
        blk_start = row_start + blk * MX_BLOCK_SIZE
        blk_end = min(blk_start + MX_BLOCK_SIZE, row_start + hidden_size)
        blk_size = blk_end - blk_start

        # Step 3a: Extract BF16 exponent (AND with 0x7F80) and find max
        max_exp = 0
        for j in range(blk_start, blk_end):
            bf16_val = norm_out_bf16_val[j]
            exp_val = bf16_val & BF16_EMASK  # extract exponent (zeroing sign and mantissa)
            if exp_val > max_exp:
                max_exp = exp_val

        # Step 3b: Clamp to lower bound
        if max_exp < LOWER_BOUND_E4M3:
            max_exp = LOWER_BOUND_E4M3

        # Step 3c: Compute shared exponent and mxScale
        shared_exp = max_exp - LOWER_BOUND_E4M3  # as uint16 in bf16 exponent format
        mx_scale = shared_exp >> 7  # extract exponent field value

        # Step 3d: Compute invScale (as bf16)
        if max_exp == BF16_INF:
            inv_scale_bf16 = 0x7F81  # NaN
            mx_scale_byte = 0xFF  # NaN for e8m0
        elif max_exp == 0:
            inv_scale_bf16 = 0x0000  # zero
            mx_scale_byte = 0x00
        else:
            inv_scale_bf16 = BF16_EXP_INVSUB - shared_exp
            mx_scale_byte = mx_scale & 0xFF
            # Check special min
            if inv_scale_bf16 == 0:  # invSub == sharedExp
                inv_scale_bf16 = 0x0040  # special min

        inv_scale_float = bf16_to_float(inv_scale_bf16)

        # Extract the biased exponent from maxExp for analysis
        max_exp_field = (max_exp >> 7) & 0xFF
        max_abs_value = 2.0 ** (max_exp_field - 127) if max_exp_field > 0 else 0

        print(f"\nRow {row}, Block {blk}:")
        print(f"  maxExp=0x{max_exp:04x} (exp_field={max_exp_field}, ~{max_abs_value:.4f})")
        print(f"  sharedExp=0x{shared_exp:04x}")
        print(f"  mxScale={mx_scale} (0x{mx_scale_byte:02x})")
        print(f"  invScale_bf16=0x{inv_scale_bf16:04x} ({inv_scale_float})")

        all_y_scale.append(mx_scale_byte)

        # Step 3e: Quantize each element
        for j in range(blk_start, blk_end):
            val_bf16 = bf16_to_float(norm_out_bf16_val[j])
            scaled = val_bf16 * inv_scale_float
            fp8_byte = float_to_fp8_e4m3(scaled)
            all_y_fp8.append(fp8_byte)

            if j < row_start + 16:  # Print first 16 per row
                dequant_standard = fp8_e4m3_to_float(fp8_byte) * (2.0 ** (mx_scale_byte - 127))
                dequant_custom = fp8_e4m3_to_float(fp8_byte) / inv_scale_float if inv_scale_float != 0 else 0
                print(f"  elem[{j-row_start:2d}]: bf16={val_bf16:8.4f}, scaled={scaled:10.4f}, "
                      f"fp8=0x{fp8_byte:02x} ({fp8_e4m3_to_float(fp8_byte):8.2f}), "
                      f"dequant_std={dequant_standard:8.4f}, dequant_inv={dequant_custom:8.4f}")

# ============================================================
# Step 4: Compare with cannsim output
# ============================================================

print("\n===== Comparison with cannsim output =====")

cannsim_y = [0xfb, 0xfa, 0xfa, 0xfa, 0xfb, 0xfc, 0xfb, 0xfa,
             0xf9, 0xfa, 0xfb, 0xfb, 0xfa, 0xf9, 0xf8, 0xf9]
cannsim_yscale = [0x77, 0x76, 0x76, 0x78]

print("\n--- y (fp8) comparison (first 16) ---")
for i in range(16):
    sim = cannsim_y[i]
    comp = all_y_fp8[i]
    match = "OK" if sim == comp else "MISMATCH"
    sim_f = fp8_e4m3_to_float(sim)
    comp_f = fp8_e4m3_to_float(comp)
    print(f"  y[{i:2d}]: cannsim=0x{sim:02x} ({sim_f:8.2f}), computed=0x{comp:02x} ({comp_f:8.2f}) [{match}]")

print("\n--- y_scale (e8m0) comparison ---")
for i in range(len(cannsim_yscale)):
    sim = cannsim_yscale[i]
    comp = all_y_scale[i] if i < len(all_y_scale) else -1
    match = "OK" if sim == comp else "MISMATCH"
    print(f"  y_scale[{i}]: cannsim=0x{sim:02x} ({sim}), computed=0x{comp:02x} ({comp}) [{match}]")

# ============================================================
# Step 5: Determine correct dequantization formula
# ============================================================

print("\n===== Dequantization formula analysis =====")
print("Testing different dequantization formulas:")
print()

for i in range(min(8, len(cannsim_y))):
    fp8_val = fp8_e4m3_to_float(cannsim_y[i])
    e8m0 = cannsim_yscale[0]  # block 0 scale
    expected = norm_out[i]  # our computed norm_out

    # Formula 1: standard OCP - fp8 * 2^(e8m0 - 127)
    d1 = fp8_val * (2.0 ** (e8m0 - 127))

    # Formula 2: fp8 * 2^(e8m0 - 135)
    d2 = fp8_val * (2.0 ** (e8m0 - 135))

    # Formula 3: fp8 * 2^(e8m0 - 136)
    d3 = fp8_val * (2.0 ** (e8m0 - 136))

    # Formula 4: fp8 / invScale (using computed invScale)
    comp_e8m0 = all_y_scale[0]
    comp_shared = comp_e8m0 << 7
    comp_inv_bf16 = BF16_EXP_INVSUB - comp_shared
    comp_inv_f = bf16_to_float(comp_inv_bf16)
    d4 = fp8_val / comp_inv_f if comp_inv_f != 0 else float('inf')

    print(f"  y[{i}]=0x{cannsim_y[i]:02x} ({fp8_val:8.2f}), expected norm_out={expected:8.4f}")
    print(f"    F1: fp8 * 2^(e8m0-127)      = {d1:10.4f}  (e8m0={e8m0})")
    print(f"    F2: fp8 * 2^(e8m0-135)      = {d2:10.4f}")
    print(f"    F3: fp8 * 2^(e8m0-136)      = {d3:10.4f}")
    print(f"    F4: fp8/invScale (comp_e8m0) = {d4:10.4f}  (comp_e8m0={comp_e8m0})")
    print()

# ============================================================
# Summary
# ============================================================

print("\n===== Summary =====")
print(f"Computed mxScale values: {[f'0x{v:02x}' for v in all_y_scale]}")
print(f"Cannsim  mxScale values: {[f'0x{v:02x}' for v in cannsim_yscale]}")

y_match = sum(1 for i in range(min(16, len(all_y_fp8))) if all_y_fp8[i] == cannsim_y[i])
print(f"\nFP8 values match: {y_match}/16")
scale_match = sum(1 for i in range(len(cannsim_yscale)) if i < len(all_y_scale) and all_y_scale[i] == cannsim_yscale[i])
print(f"Scale values match: {scale_match}/{len(cannsim_yscale)}")
