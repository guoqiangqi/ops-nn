#!/usr/bin/env python3
"""
Multi-case golden reference for SwigluMxQuant operator.
Generates input/golden for multiple attribute combinations (no group_index).

Test matrix:
  Case 1: bf16 [2,128], swiglu_mode=0, activate_left=0, dst_type=40(FP4_E2M1), activate_dim=-1
  Case 2: bf16 [2,128], swiglu_mode=0, activate_left=1, dst_type=40(FP4_E2M1), activate_dim=-1
  Case 3: bf16 [2,128], swiglu_mode=1, dst_type=40(FP4_E2M1), activate_dim=-1
  Case 4: bf16 [2,128], swiglu_mode=0, activate_left=0, dst_type=36(FP8_E4M3FN), activate_dim=-1
  Case 5: fp16 [2,128], swiglu_mode=0, activate_left=0, dst_type=40(FP4_E2M1), activate_dim=-1
"""

import numpy as np
import struct
import os
import sys
import json

# ============================================================
# BF16 / FP16 utilities
# ============================================================

def float_to_bf16_bits(val):
    bits = struct.unpack('<I', struct.pack('<f', float(val)))[0]
    if np.isnan(val): return 0x7FC0
    if np.isinf(val): return 0x7F80 if val > 0 else 0xFF80
    round_bit = 1 << 15
    lsb = (bits >> 16) & 1
    bits += round_bit - (1 if lsb == 0 else 0)
    return (bits >> 16) & 0xFFFF

def bf16_bits_to_float(bits):
    fp32_bits = int(bits) << 16
    return struct.unpack('<f', struct.pack('<I', fp32_bits & 0xFFFFFFFF))[0]

def float_to_bf16_trunc_bits(val):
    bits = struct.unpack('<I', struct.pack('<f', float(val)))[0]
    return (bits >> 16) & 0xFFFF

def bf16_mul(a_bits, b_bits):
    return float_to_bf16_trunc_bits(bf16_bits_to_float(a_bits) * bf16_bits_to_float(b_bits))

def float_to_fp16_bits(val):
    return int(np.float16(val).view(np.uint16))

def fp16_bits_to_float(bits):
    return float(np.array(bits, dtype=np.uint16).view(np.float16))

# ============================================================
# FP4_E2M1 encoding
# ============================================================
FP4_E2M1_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

def float_to_fp4_e2m1_rint(val):
    sign = 0
    if val < 0:
        sign = 1
        val = -val
    if val > 6.0:
        return (sign << 3) | 7
    best_idx = 0
    best_dist = abs(val - FP4_E2M1_VALUES[0])
    for i in range(1, len(FP4_E2M1_VALUES)):
        dist = abs(val - FP4_E2M1_VALUES[i])
        if dist < best_dist:
            best_dist = dist
            best_idx = i
        elif dist == best_dist:
            if i % 2 == 0:
                best_idx = i
    return ((sign << 3) | best_idx) & 0x0F

# ============================================================
# FP8_E4M3FN encoding (round-to-nearest-even)
# ============================================================

def float_to_fp8_e4m3fn_rint(val):
    """Convert float to FP8_E4M3FN byte using round-to-nearest-even."""
    sign = 0
    if val < 0:
        sign = 1
        val = -val
    if val == 0.0:
        return sign << 7
    if np.isnan(val):
        return 0x7F  # NaN
    max_val = 448.0
    if val >= max_val:
        return (sign << 7) | 0x7E  # max normal = 448
    # E4M3FN: bias=7, 4 exp bits, 3 mantissa bits
    # Try to encode: find biased exponent
    import math
    if val < 2**(-9):  # subnormal threshold (min_normal = 2^(-6), min_subnorm = 2^(-9))
        # subnormal: val = mantissa * 2^(-6), mantissa in [0.001, 0.111] binary = [0.125, 0.875]
        mantissa = val / (2**(-6))
        m = int(round(mantissa * 8))  # 3-bit mantissa
        m = max(0, min(m, 7))
        return (sign << 7) | m
    exp = math.floor(math.log2(val))
    biased_exp = exp + 7
    if biased_exp < 1:
        biased_exp = 1
        exp = biased_exp - 7
    if biased_exp > 14:
        biased_exp = 14
        exp = biased_exp - 7
    frac = val / (2 ** exp) - 1.0  # in [0, 1)
    m = int(round(frac * 8))  # 3 mantissa bits
    if m >= 8:
        m = 0
        biased_exp += 1
        if biased_exp > 14:
            biased_exp = 14
            m = 7  # clamp to max
    if biased_exp == 15 and m == 7:
        return 0x7F  # NaN encoding, use max instead
    if biased_exp == 15:
        biased_exp = 14
        m = 7  # clamp
    return (sign << 7) | (biased_exp << 3) | m

# ============================================================
# MX Quantization constants
# ============================================================
BF16_EXP_MASK = 0x7F80
BF16_EXP_BIAS_FIELD = 0x7F00
SHR_NUM_FOR_BF16 = 7
FP4_E2M1_BF16_MAX_EXP = 0x0100
FP8_E4M3_BF16_MAX_EXP = 0x0400
SPECIAL_EXP_THRESHOLD = 0x0040
BLOCK_SIZE = 32

def get_f4_emax(dst_type):
    if dst_type == 40: return FP4_E2M1_BF16_MAX_EXP
    if dst_type == 41: return 0x0000
    if dst_type == 36: return FP8_E4M3_BF16_MAX_EXP
    if dst_type == 35: return 0x0780
    return FP4_E2M1_BF16_MAX_EXP

def is_fp4(dst_type):
    return dst_type in (40, 41)

# ============================================================
# SwiGLU computation
# ============================================================

def swiglu_mode0(gate_bf16, up_bf16):
    """Mode 0: SiLU(gate) * up in FP32, output BF16 truncation."""
    n = len(gate_bf16)
    result = np.zeros(n, dtype=np.uint16)
    for i in range(n):
        g = bf16_bits_to_float(gate_bf16[i])
        u = bf16_bits_to_float(up_bf16[i])
        neg_g = g * (-1.0)
        exp_neg = float(np.exp(np.float32(neg_g)))
        denom = exp_neg + 1.0
        silu = g / denom
        result[i] = float_to_bf16_trunc_bits(silu * u)
    return result

def swiglu_mode1(interleaved_bf16, clamp_limit, glu_alpha, glu_bias):
    """Mode 1: even-odd split variant."""
    n = len(interleaved_bf16) // 2
    result = np.zeros(n, dtype=np.uint16)
    for i in range(n):
        x_glu_f = bf16_bits_to_float(interleaved_bf16[2*i])
        x_lin_f = bf16_bits_to_float(interleaved_bf16[2*i+1])
        # clamp
        x_glu_f = max(0.0, min(x_glu_f, clamp_limit))
        x_lin_f = max(-clamp_limit, min(x_lin_f, clamp_limit))
        # swish with alpha
        alpha_x = glu_alpha * x_glu_f
        neg_alpha_x = -alpha_x
        exp_neg = float(np.exp(np.float32(neg_alpha_x)))
        denom = exp_neg + 1.0
        swish = x_glu_f / denom
        # result
        res = swish * (x_lin_f + glu_bias)
        result[i] = float_to_bf16_trunc_bits(res)
    return result

# ============================================================
# MX Quantization
# ============================================================

def mx_quant_block(data_bf16, f4_emax, dst_type):
    n = len(data_bf16)
    exponents = np.array([int(b) & BF16_EXP_MASK for b in data_bf16], dtype=np.uint16)
    max_exp = int(np.max(exponents))
    if max_exp == BF16_EXP_MASK:
        return 0xFF, np.zeros(n, dtype=np.uint8)
    if max_exp == 0:
        return 0, np.zeros(n, dtype=np.uint8)
    if max_exp < f4_emax:
        max_exp = f4_emax
    shared_exp = max_exp - f4_emax
    scale_e8m0 = (shared_exp >> SHR_NUM_FOR_BF16) & 0xFF
    half_scale_bits = BF16_EXP_BIAS_FIELD - shared_exp
    if shared_exp == BF16_EXP_BIAS_FIELD:
        half_scale_bits = SPECIAL_EXP_THRESHOLD
    quantized = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        scaled_bits = bf16_mul(data_bf16[i], half_scale_bits)
        scaled_float = bf16_bits_to_float(scaled_bits)
        if is_fp4(dst_type):
            quantized[i] = float_to_fp4_e2m1_rint(scaled_float)
        else:
            quantized[i] = float_to_fp8_e4m3fn_rint(scaled_float)
    return scale_e8m0, quantized

def mx_quant_row(row_bf16, f4_emax, dst_type):
    n = len(row_bf16)
    num_blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
    scales = []
    quant_values = []
    for b in range(num_blocks):
        start = b * BLOCK_SIZE
        end = min(start + BLOCK_SIZE, n)
        block = row_bf16[start:end]
        if len(block) < BLOCK_SIZE:
            block = np.concatenate([block, np.zeros(BLOCK_SIZE - len(block), dtype=np.uint16)])
        scale, quant = mx_quant_block(block, f4_emax, dst_type)
        scales.append(scale)
        quant_values.extend(quant[:end - start])
    return np.array(scales, dtype=np.uint8), np.array(quant_values, dtype=np.uint8)

def pack_fp4_nibbles(nibbles):
    n = len(nibbles)
    packed = np.zeros((n + 1) // 2, dtype=np.uint8)
    for i in range(0, n, 2):
        low = nibbles[i] & 0x0F
        high = (nibbles[i + 1] & 0x0F) if (i + 1) < n else 0
        packed[i // 2] = low | (high << 4)
    return packed

def pack_mxscale(all_scales, num_rows, blocks_per_row):
    packed_cols = (blocks_per_row + 1) // 2
    result = np.zeros((num_rows, packed_cols, 2), dtype=np.uint8)
    for r in range(num_rows):
        for c in range(blocks_per_row):
            result[r, c // 2, c % 2] = all_scales[r][c]
    return result

# ============================================================
# Test case runner
# ============================================================

def run_case(case_id, x_shape, input_dtype, activate_dim, swiglu_mode, activate_left,
             dst_type, clamp_limit=7.0, glu_alpha=1.702, glu_bias=1.0, seed=42):
    """Generate golden for one test case. Returns dict with config + golden binaries."""
    half_dim = x_shape[-1] // 2
    num_rows = int(np.prod(x_shape[:-1]))
    blocks_per_row = (half_dim + BLOCK_SIZE - 1) // BLOCK_SIZE
    f4_emax = get_f4_emax(dst_type)

    rng = np.random.RandomState(seed + case_id)
    float_vals = rng.uniform(-1.0, 1.0, x_shape).astype(np.float32)

    if input_dtype == "bf16":
        x_bits = np.array([[float_to_bf16_bits(v) for v in row] for row in float_vals.reshape(num_rows, -1)],
                          dtype=np.uint16)
        to_float = bf16_bits_to_float
    else:
        x_bits = np.array([[float_to_fp16_bits(v) for v in row] for row in float_vals.reshape(num_rows, -1)],
                          dtype=np.uint16)
        # For fp16 input, VF1 still does: fp16 → fp32 → SwiGLU → bf16 trunc
        # So we convert fp16 bits to float for computation
        def to_float(b):
            return fp16_bits_to_float(b)

    # SwiGLU
    swiglu_result = np.zeros((num_rows, half_dim), dtype=np.uint16)
    for r in range(num_rows):
        if swiglu_mode == 0:
            gate = x_bits[r, :half_dim]
            up = x_bits[r, half_dim:]
            if activate_left:
                gate, up = up, gate
            # Convert to bf16 domain for computation if fp16
            if input_dtype == "fp16":
                gate_f = np.array([fp16_bits_to_float(b) for b in gate])
                up_f = np.array([fp16_bits_to_float(b) for b in up])
                gate_bf16 = np.array([float_to_bf16_bits(v) for v in gate_f], dtype=np.uint16)
                up_bf16 = np.array([float_to_bf16_bits(v) for v in up_f], dtype=np.uint16)
            else:
                gate_bf16 = gate
                up_bf16 = up
            swiglu_result[r] = swiglu_mode0(gate_bf16, up_bf16)
        else:
            row_data = x_bits[r]
            if input_dtype == "fp16":
                row_f = np.array([fp16_bits_to_float(b) for b in row_data])
                row_bf16 = np.array([float_to_bf16_bits(v) for v in row_f], dtype=np.uint16)
            else:
                row_bf16 = row_data
            swiglu_result[r] = swiglu_mode1(row_bf16, clamp_limit, glu_alpha, glu_bias)

    # MX Quant
    all_scales = []
    all_quant = []
    for r in range(num_rows):
        scales, quant = mx_quant_row(swiglu_result[r], f4_emax, dst_type)
        all_scales.append(scales)
        all_quant.append(quant)

    # Pack output
    if is_fp4(dst_type):
        y_packed = np.concatenate([pack_fp4_nibbles(q) for q in all_quant])
    else:
        y_packed = np.concatenate(all_quant)

    golden_mxscale = pack_mxscale(all_scales, num_rows, blocks_per_row)
    mxscale_flat = golden_mxscale.flatten()

    # Compute shapes
    y_shape = list(x_shape)
    y_shape[-1] = half_dim
    mxscale_packed_cols = (blocks_per_row + 1) // 2
    mxscale_shape = list(x_shape[:-1]) + [mxscale_packed_cols, 2]

    return {
        "case_id": case_id,
        "x_shape": list(x_shape),
        "y_shape": y_shape,
        "mxscale_shape": mxscale_shape,
        "input_dtype": input_dtype,
        "activate_dim": activate_dim,
        "swiglu_mode": swiglu_mode,
        "activate_left": activate_left,
        "dst_type": dst_type,
        "clamp_limit": clamp_limit,
        "glu_alpha": glu_alpha,
        "glu_bias": glu_bias,
        "seed": seed + case_id,
        "x_bits": x_bits.flatten(),
        "y_packed": y_packed,
        "mxscale_flat": mxscale_flat,
        "scales_per_row": [list(s.astype(int)) for s in all_scales],
    }

# ============================================================
# Main
# ============================================================

def main():
    output_dir = os.path.dirname(os.path.abspath(__file__))
    cases_dir = os.path.join(output_dir, "test_cases")
    os.makedirs(cases_dir, exist_ok=True)

    cases = [
        # Case 1: baseline — bf16, mode=0, activate_left=0, FP4_E2M1
        {"case_id": 1, "x_shape": (2, 128), "input_dtype": "bf16",
         "activate_dim": -1, "swiglu_mode": 0, "activate_left": False,
         "dst_type": 40},
        # Case 2: activate_left=1
        {"case_id": 2, "x_shape": (2, 128), "input_dtype": "bf16",
         "activate_dim": -1, "swiglu_mode": 0, "activate_left": True,
         "dst_type": 40},
        # Case 3: swiglu_mode=1 (even-odd)
        {"case_id": 3, "x_shape": (2, 128), "input_dtype": "bf16",
         "activate_dim": -1, "swiglu_mode": 1, "activate_left": False,
         "dst_type": 40, "clamp_limit": 7.0, "glu_alpha": 1.702, "glu_bias": 1.0},
        # Case 4: FP8_E4M3FN output
        {"case_id": 4, "x_shape": (2, 128), "input_dtype": "bf16",
         "activate_dim": -1, "swiglu_mode": 0, "activate_left": False,
         "dst_type": 36},
        # Case 5: fp16 input
        {"case_id": 5, "x_shape": (2, 128), "input_dtype": "fp16",
         "activate_dim": -1, "swiglu_mode": 0, "activate_left": False,
         "dst_type": 40},
    ]

    manifest = []

    for cfg in cases:
        cid = cfg["case_id"]
        print(f"\n{'='*60}")
        print(f"Case {cid}: dtype={cfg['input_dtype']}, mode={cfg['swiglu_mode']}, "
              f"activate_left={cfg['activate_left']}, dst_type={cfg['dst_type']}")
        print(f"{'='*60}")

        result = run_case(**cfg)

        # Save binaries
        case_dir = os.path.join(cases_dir, f"case{cid}")
        os.makedirs(case_dir, exist_ok=True)

        result["x_bits"].tofile(os.path.join(case_dir, "input_x.bin"))
        result["y_packed"].tofile(os.path.join(case_dir, "golden_y.bin"))
        result["mxscale_flat"].tofile(os.path.join(case_dir, "golden_mxscale.bin"))

        print(f"  x_shape: {result['x_shape']}, y_shape: {result['y_shape']}, mxscale_shape: {result['mxscale_shape']}")
        print(f"  y_packed: {len(result['y_packed'])} bytes, first 8: {['0x%02x'%b for b in result['y_packed'][:8]]}")
        print(f"  mxscale: {list(result['mxscale_flat'])}")
        print(f"  scales_per_row: {result['scales_per_row']}")

        entry = {k: v for k, v in result.items()
                 if k not in ("x_bits", "y_packed", "mxscale_flat")}
        entry["case_dir"] = case_dir
        manifest.append(entry)

    # Save manifest
    manifest_path = os.path.join(cases_dir, "manifest.json")
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"\nManifest saved to {manifest_path}")
    print(f"\nTotal {len(cases)} cases generated.")

if __name__ == '__main__':
    main()
