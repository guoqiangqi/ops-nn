#!/usr/bin/env python3
"""
Golden reference for SwigluMxQuant: supports all 4 output types.
Usage: python3 golden_multi_dtype.py <dst_type>
  40=FP4_E2M1, 41=FP4_E1M2, 36=FP8_E4M3FN, 35=FP8_E5M2
"""

import numpy as np
import struct
import sys
import os

# ============================================================
# BF16 utilities
# ============================================================
def bf16_bits_to_float(bits):
    fp32_bits = int(bits) << 16
    return struct.unpack('<f', struct.pack('<I', fp32_bits & 0xFFFFFFFF))[0]

def float_to_bf16_trunc_bits(val):
    bits = struct.unpack('<I', struct.pack('<f', val))[0]
    return (bits >> 16) & 0xFFFF

def bf16_mul(a_bits, b_bits):
    a_f = bf16_bits_to_float(a_bits)
    b_f = bf16_bits_to_float(b_bits)
    return float_to_bf16_trunc_bits(a_f * b_f)

# ============================================================
# SwiGLU (same for all output types)
# ============================================================
def swiglu_fp32(gate_bf16, up_bf16):
    n = len(gate_bf16)
    result = np.zeros(n, dtype=np.uint16)
    for i in range(n):
        g = bf16_bits_to_float(gate_bf16[i])
        u = bf16_bits_to_float(up_bf16[i])
        neg_g = g * (-1.0)
        silu = g / (np.exp(neg_g) + 1.0)
        result[i] = float_to_bf16_trunc_bits(silu * u)
    return result

# ============================================================
# FP4 encoding
# ============================================================
FP4_E2M1_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
FP4_E1M2_VALUES = [0.0, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5]

def float_to_fp4_rint(val, table):
    sign = 0
    if val < 0:
        sign = 1
        val = -val
    best_idx = 0
    best_dist = abs(val - table[0])
    for i in range(1, len(table)):
        dist = abs(val - table[i])
        if dist < best_dist:
            best_dist = dist
            best_idx = i
        elif dist == best_dist:
            if i % 2 == 0:
                best_idx = i
    if val > table[-1]:
        best_idx = len(table) - 1
    return ((sign << 3) | best_idx) & 0x0F

# ============================================================
# FP8 encoding
# ============================================================
def float_to_fp8_e4m3_rint(val):
    """FP8 E4M3: 1 sign + 4 exp + 3 mantissa, bias=7, max=448, no inf/nan"""
    sign = 0
    if val < 0:
        sign = 1
        val = -val
    if val == 0.0:
        return sign << 7
    # Clamp to max
    if val >= 448.0:
        return (sign << 7) | 0x7E  # max normal: 0x7E = 126 = 0_1111_110 = 448
    # Subnormal threshold: 2^(-6) * (1/8) = 2^(-9) = 0.001953125
    if val < 0.001953125:
        return sign << 7  # rounds to zero
    # Find exponent
    import math
    exp = math.floor(math.log2(val))
    exp = max(exp, -6)  # min normal exponent
    exp = min(exp, 8)   # max exponent
    biased_exp = exp + 7
    if biased_exp <= 0:
        # Subnormal
        mantissa = val / (2.0 ** (-6))  # subnormal scale = 2^(1-bias) = 2^(-6)
        mantissa_int = int(round(mantissa * 8))  # 3 mantissa bits
        mantissa_int = min(mantissa_int, 7)
        return (sign << 7) | mantissa_int
    else:
        mantissa = val / (2.0 ** exp) - 1.0  # remove implicit 1
        mantissa_int = int(round(mantissa * 8))  # 3 mantissa bits
        if mantissa_int >= 8:
            mantissa_int = 0
            biased_exp += 1
            if biased_exp > 15:
                return (sign << 7) | 0x7E  # clamp to max
        return (sign << 7) | (biased_exp << 3) | mantissa_int

def float_to_fp8_e5m2_rint(val):
    """FP8 E5M2: 1 sign + 5 exp + 2 mantissa, bias=15, max=57344"""
    sign = 0
    if val < 0:
        sign = 1
        val = -val
    if val == 0.0:
        return sign << 7
    if val >= 57344.0:
        return (sign << 7) | 0x7B  # max finite: 0x7B = 0_11110_11
    if val < 2.0**(-16):  # min subnormal = 2^(-14) * 0.25 = 2^(-16)
        return sign << 7
    import math
    exp = math.floor(math.log2(val))
    exp = max(exp, -14)
    exp = min(exp, 15)
    biased_exp = exp + 15
    if biased_exp <= 0:
        mantissa = val / (2.0 ** (-14))
        mantissa_int = int(round(mantissa * 4))
        mantissa_int = min(mantissa_int, 3)
        return (sign << 7) | mantissa_int
    else:
        mantissa = val / (2.0 ** exp) - 1.0
        mantissa_int = int(round(mantissa * 4))
        if mantissa_int >= 4:
            mantissa_int = 0
            biased_exp += 1
            if biased_exp >= 31:
                return (sign << 7) | 0x7B
        return (sign << 7) | (biased_exp << 2) | mantissa_int

# ============================================================
# MX Quantization constants
# ============================================================
BF16_EXP_MASK = 0x7f80
BF16_EXP_BIAS_FIELD = 0x7f00
SHR_NUM = 7
SPECIAL_EXP_THRESHOLD = 0x0040
MAX_EXP_FP8 = 0x00FF
BLOCK_SIZE = 32

F4_EMAX = {40: 0x0100, 41: 0x0000, 36: 0x0400, 35: 0x0780}

DST_NAMES = {40: "FP4_E2M1", 41: "FP4_E1M2", 36: "FP8_E4M3FN", 35: "FP8_E5M2"}

def quantize_element(scaled_bf16_bits, dst_type):
    """Cast a scaled BF16 value to target dtype."""
    val = bf16_bits_to_float(scaled_bf16_bits)
    if dst_type == 40:
        return float_to_fp4_rint(val, FP4_E2M1_VALUES)
    elif dst_type == 41:
        return float_to_fp4_rint(val, FP4_E1M2_VALUES)
    elif dst_type == 36:
        return float_to_fp8_e4m3_rint(val)
    elif dst_type == 35:
        return float_to_fp8_e5m2_rint(val)
    return 0

# ============================================================
# MX Quant block
# ============================================================
def mx_quant_block(data_bf16, dst_type, f4_emax):
    n = len(data_bf16)
    exponents = np.array([int(b) & BF16_EXP_MASK for b in data_bf16], dtype=np.uint16)
    max_exp = int(np.max(exponents))

    is_inf = (max_exp == BF16_EXP_MASK)
    is_zero = (max_exp == 0)

    if is_inf:
        quant = np.array([quantize_element(0, dst_type) for _ in range(n)], dtype=np.uint8)
        return 0xFF, quant
    if is_zero:
        return 0, np.zeros(n, dtype=np.uint8)

    if max_exp <= f4_emax:
        max_exp = f4_emax
    shared_exp = max_exp - f4_emax
    scale_e8m0 = shared_exp >> SHR_NUM

    half_scale_bits = BF16_EXP_BIAS_FIELD - shared_exp
    if shared_exp == BF16_EXP_BIAS_FIELD:
        half_scale_bits = SPECIAL_EXP_THRESHOLD

    quant = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        scaled = bf16_mul(data_bf16[i], half_scale_bits)
        quant[i] = quantize_element(scaled, dst_type)
    return scale_e8m0, quant

def mx_quant_row(row_bf16, dst_type, f4_emax, block_size=BLOCK_SIZE):
    n = len(row_bf16)
    num_blocks = (n + block_size - 1) // block_size
    scales = []
    quant_vals = []
    for b in range(num_blocks):
        start = b * block_size
        end = min(start + block_size, n)
        block = row_bf16[start:end]
        if len(block) < block_size:
            block = np.concatenate([block, np.zeros(block_size - len(block), dtype=np.uint16)])
        scale, qv = mx_quant_block(block, dst_type, f4_emax)
        scales.append(scale)
        quant_vals.extend(qv[:end - start])
    return np.array(scales, dtype=np.uint8), np.array(quant_vals, dtype=np.uint8)

# ============================================================
# Packing
# ============================================================
def pack_fp4_nibbles(nibbles):
    n = len(nibbles)
    packed = np.zeros((n + 1) // 2, dtype=np.uint8)
    for i in range(0, n, 2):
        lo = nibbles[i] & 0x0F
        hi = (nibbles[i + 1] & 0x0F) if (i + 1) < n else 0
        packed[i // 2] = lo | (hi << 4)
    return packed

def pack_mxscale(all_scales, num_rows, blocks_per_row):
    packed_cols = (blocks_per_row + 1) // 2
    result = np.zeros((num_rows, packed_cols, 2), dtype=np.uint8)
    for r in range(num_rows):
        for c in range(blocks_per_row):
            result[r, c // 2, c % 2] = all_scales[r][c]
    return result

# ============================================================
# Main
# ============================================================
def main():
    if len(sys.argv) < 2:
        print("Usage: python3 golden_multi_dtype.py <dst_type>")
        print("  40=FP4_E2M1, 41=FP4_E1M2, 36=FP8_E4M3FN, 35=FP8_E5M2")
        return 1

    dst_type = int(sys.argv[1])
    is_fp4 = dst_type in (40, 41)
    f4_emax = F4_EMAX[dst_type]
    dst_name = DST_NAMES[dst_type]

    examples_dir = "/mnt/workspace/gitCode/cann/cheng-ziyang2/ops-nn/quant/swiglu_mx_quant/examples"
    input_file = os.path.join(examples_dir, "input_x.bin")
    y_file = os.path.join(examples_dir, f"output_y_{dst_type}.bin")
    mx_file = os.path.join(examples_dir, f"output_mxscale_{dst_type}.bin")

    x_shape = (4, 256)
    half_dim = 128
    block_size = 32
    blocks_per_row = half_dim // block_size  # 4

    print(f"{'='*60}")
    print(f"SwigluMxQuant Precision: bf16 -> {dst_name} (dst_type={dst_type})")
    print(f"{'='*60}")

    # Read input
    with open(input_file, 'rb') as f:
        x_bf16 = np.frombuffer(f.read(), dtype=np.uint16).reshape(x_shape)

    # SwiGLU
    gate = x_bf16[:, :half_dim]
    up = x_bf16[:, half_dim:]
    swiglu = np.zeros((x_shape[0], half_dim), dtype=np.uint16)
    for r in range(x_shape[0]):
        swiglu[r] = swiglu_fp32(gate[r], up[r])

    # MX Quant
    all_scales = []
    all_quant = []
    for r in range(x_shape[0]):
        scales, qv = mx_quant_row(swiglu[r], dst_type, f4_emax, block_size)
        all_scales.append(scales)
        all_quant.append(qv)

    # Pack golden y
    if is_fp4:
        golden_y = np.concatenate([pack_fp4_nibbles(q) for q in all_quant])
    else:
        golden_y = np.concatenate(all_quant)  # FP8: 1 byte per element

    # Pack golden mxscale
    golden_mx = pack_mxscale(all_scales, x_shape[0], blocks_per_row).flatten()

    # Load actual
    with open(y_file, 'rb') as f:
        actual_y = np.frombuffer(f.read(), dtype=np.uint8)
    with open(mx_file, 'rb') as f:
        actual_mx = np.frombuffer(f.read(), dtype=np.uint8)

    print(f"\nGolden y: {len(golden_y)} bytes, first 8: {['0x%02x'%b for b in golden_y[:8]]}")
    print(f"Actual y: {len(actual_y)} bytes, first 8: {['0x%02x'%b for b in actual_y[:8]]}")
    print(f"Golden mx: {list(golden_mx)}")
    print(f"Actual mx: {list(actual_mx)}")

    # Compare y
    y_total = min(len(golden_y), len(actual_y))
    y_match = sum(1 for i in range(y_total) if golden_y[i] == actual_y[i])
    y_mismatch = y_total - y_match

    print(f"\n### Output y ({dst_name})")
    print(f"  Total bytes: {y_total}")
    print(f"  Match: {y_match}, Mismatch: {y_mismatch}")

    y_mismatches = []
    for i in range(y_total):
        if golden_y[i] != actual_y[i]:
            y_mismatches.append((i, golden_y[i], actual_y[i]))

    if y_mismatches:
        print(f"  First 10 mismatches:")
        for idx, g, a in y_mismatches[:10]:
            diff = abs(int(g) - int(a))
            print(f"    [{idx}] golden=0x{g:02x} actual=0x{a:02x} diff={diff}")

    # Analyze mismatch severity for FP8
    if not is_fp4 and y_mismatches:
        off_by_1 = sum(1 for _, g, a in y_mismatches if abs(int(g) - int(a)) == 1)
        off_by_2 = sum(1 for _, g, a in y_mismatches if abs(int(g) - int(a)) == 2)
        large = sum(1 for _, g, a in y_mismatches if abs(int(g) - int(a)) > 2)
        print(f"  Mismatch analysis: off-by-1={off_by_1}, off-by-2={off_by_2}, larger={large}")

    y_pass = (y_mismatch == 0)
    print(f"  Status: {'PASS' if y_pass else 'FAIL'}")

    # Compare mxscale
    mx_total = min(len(golden_mx), len(actual_mx))
    mx_match = sum(1 for i in range(mx_total) if golden_mx[i] == actual_mx[i])
    mx_mismatch = mx_total - mx_match

    print(f"\n### Output mxscale")
    print(f"  Total: {mx_total}, Match: {mx_match}, Mismatch: {mx_mismatch}")
    if mx_mismatch:
        for i in range(mx_total):
            if golden_mx[i] != actual_mx[i]:
                print(f"    [{i}] golden={golden_mx[i]} actual={actual_mx[i]}")
    mx_pass = (mx_mismatch == 0)
    print(f"  Status: {'PASS' if mx_pass else 'FAIL'}")

    overall = y_pass and mx_pass
    print(f"\n{'='*60}")
    print(f"VERDICT: {'PASS' if overall else 'FAIL'}")
    print(f"{'='*60}")
    return 0 if overall else 1

if __name__ == '__main__':
    sys.exit(main())
