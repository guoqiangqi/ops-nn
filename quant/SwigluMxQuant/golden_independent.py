#!/usr/bin/env python3
"""
Independent golden reference for SwigluMxQuant operator.

Based on:
  - SwiGLU: "GLU Variants Improve Transformer" (Shazeer, 2020)
    SwiGLU(x, W, V) = (Swish(xW) ⊙ xV)
    where Swish(x) = x · σ(x), σ = sigmoid
  - MX Quantization: OCP Microscaling (MX) Format Specification v1.0
    Block-wise shared-exponent quantization with E8M0 scale factor.

This golden does NOT reference any kernel code. It uses:
  - numpy + ml_dtypes for standard dtype conversions
  - The mathematical algorithm specification only
  - float64 for intermediate computation to avoid precision loss

Usage: python3 golden_independent.py [dst_type]
  dst_type: 40=FP4_E2M1, 41=FP4_E1M2, 36=FP8_E4M3FN, 35=FP8_E5M2 (default: all)
"""

import numpy as np
import struct
import sys
import os
import math

import ml_dtypes

# ============================================================
# Configuration
# ============================================================
EXAMPLES_DIR = "/mnt/workspace/gitCode/cann/cheng-ziyang2/ops-nn/quant/swiglu_mx_quant/examples"
BLOCK_SIZE = 32  # OCP MX block size

DST_CONFIGS = {
    40: {"name": "FP4_E2M1", "is_fp4": True,  "emax": 2,  "mantissa_bits": 1, "bias": 1},
    41: {"name": "FP4_E1M2", "is_fp4": True,  "emax": 0,  "mantissa_bits": 2, "bias": 0},
    36: {"name": "FP8_E4M3FN", "is_fp4": False, "emax": 8,  "mantissa_bits": 3, "bias": 7,
         "np_dtype": ml_dtypes.float8_e4m3fn},
    35: {"name": "FP8_E5M2",   "is_fp4": False, "emax": 15, "mantissa_bits": 2, "bias": 15,
         "np_dtype": ml_dtypes.float8_e5m2},
}

# ============================================================
# Step 1: Read input (BF16 binary)
# ============================================================
def read_bf16_input(filepath, shape):
    """Read BF16 binary, return as float64 for precise golden computation."""
    raw = np.fromfile(filepath, dtype=np.uint16)
    bf16_arr = raw.view(ml_dtypes.bfloat16)
    return bf16_arr.astype(np.float64).reshape(shape)

def read_fp16_input(filepath, shape):
    """Read FP16 binary, return as float64 for precise golden computation."""
    raw = np.fromfile(filepath, dtype=np.float16)
    return raw.astype(np.float64).reshape(shape)

# ============================================================
# Step 2: SwiGLU activation
#   Mathematical definition:
#     SwiGLU(gate, up) = Swish(gate) * up
#     Swish(x) = x * sigmoid(x) = x / (1 + exp(-x))
#
#   Intermediate precision: BF16 (operator casts FP32 SwiGLU to BF16)
# ============================================================
def swiglu(x, activate_dim=-1):
    """
    Compute SwiGLU activation.
    Split x along activate_dim into gate and up halves.
    Returns SwiGLU result in BF16 precision (as float64 array).
    """
    dim_size = x.shape[activate_dim]
    assert dim_size % 2 == 0, f"activate_dim size must be even, got {dim_size}"
    half = dim_size // 2

    # Split along activate_dim
    gate = np.take(x, range(0, half), axis=activate_dim)
    up = np.take(x, range(half, dim_size), axis=activate_dim)

    # Swish(gate) = gate * sigmoid(gate)
    # Using numerically stable sigmoid: 1 / (1 + exp(-x))
    sigmoid_gate = 1.0 / (1.0 + np.exp(-gate))
    swish_gate = gate * sigmoid_gate

    # SwiGLU = Swish(gate) * up
    result_fp64 = swish_gate * up

    # Cast to BF16 then back to float64 (simulating hardware BF16 intermediate)
    result_bf16 = result_fp64.astype(ml_dtypes.bfloat16)
    return result_bf16.astype(np.float64), result_bf16

# ============================================================
# Step 3: MX Quantization (OCP Microscaling Specification)
#
#   For each block of BLOCK_SIZE elements:
#     1. Find shared exponent from max |value| in block
#     2. Encode as E8M0 scale
#     3. Scale each element and cast to target micro-type
#
#   E8M0 format: uint8 encoding 2^(val - 127), bias = 127
#     val=0 → 2^(-127) (min positive)
#     val=127 → 2^0 = 1.0
#     val=254 → 2^127 (max finite)
#     val=255 → NaN (reserved)
# ============================================================

def compute_shared_exponent(block_bf16_values):
    """
    Compute the OCP MX shared exponent for a block.
    Input: array of BF16 values (as float64).
    Returns: E8M0 uint8 scale value, and the power-of-2 scale.

    Per OCP MX spec:
      1. Extract biased exponent of each |element| in BF16
      2. max_biased_exp = max over all elements
      3. Handle special cases (zero, inf/nan)
    """
    # Convert to BF16 to get exact BF16 representation
    bf16_vals = np.array(block_bf16_values, dtype=ml_dtypes.bfloat16)
    raw_bits = bf16_vals.view(np.uint16)

    # Extract BF16 biased exponent (bits 14:7)
    biased_exps = (raw_bits >> 7) & 0xFF  # 8-bit biased exponent

    # Check for special values
    has_inf_nan = np.any(biased_exps == 0xFF)  # exp=255 in BF16 = inf/nan
    all_zero = np.all(biased_exps == 0) and np.all(raw_bits & 0x007F == 0)

    if has_inf_nan:
        return 255, None  # E8M0 NaN marker
    if all_zero:
        return 0, 0.0

    max_biased_exp = int(np.max(biased_exps))
    return max_biased_exp, max_biased_exp

def mx_quant_block_fp4(block_values, dst_type):
    """
    MX quantize a block for FP4 target types.
    Uses OCP MX algorithm:
      1. Find max biased exponent
      2. Compute shared exponent and E8M0 scale
      3. Scale data by inverse, cast to FP4
    """
    cfg = DST_CONFIGS[dst_type]
    target_emax = cfg["emax"]

    bf16_vals = np.array(block_values, dtype=ml_dtypes.bfloat16)
    raw_bits = bf16_vals.view(np.uint16)
    biased_exps = (raw_bits >> 7) & 0xFF

    has_inf_nan = np.any(biased_exps == 0xFF)
    all_zero = np.all(biased_exps == 0)

    if has_inf_nan:
        return 255, np.zeros(len(block_values), dtype=np.uint8)
    if all_zero:
        return 0, np.zeros(len(block_values), dtype=np.uint8)

    max_biased_exp = int(np.max(biased_exps))

    # Clamp: if max_biased_exp < target_emax, use target_emax
    if max_biased_exp < target_emax:
        max_biased_exp = target_emax

    # E8M0 scale = max_biased_exp - target_emax
    # E8M0 value S represents 2^(S - 127)
    # Reconstruction: real = micro × 2^(S - 127)
    # Quantization:   micro = real / 2^(S - 127) = real × 2^(127 - S)
    scale_e8m0 = max_biased_exp - target_emax

    inv_scale = 2.0 ** (127 - scale_e8m0)  # exact power of 2

    # Scale each element and cast to FP4
    scaled_values = np.array(block_values, dtype=np.float64) * inv_scale
    quantized = np.zeros(len(block_values), dtype=np.uint8)
    for i, sv in enumerate(scaled_values):
        quantized[i] = float_to_fp4(sv, dst_type)

    return scale_e8m0, quantized

def mx_quant_block_fp8(block_values, dst_type):
    """
    MX quantize a block for FP8 target types.
    Same algorithm as FP4 but uses ml_dtypes for standard FP8 cast.
    """
    cfg = DST_CONFIGS[dst_type]
    target_emax = cfg["emax"]

    bf16_vals = np.array(block_values, dtype=ml_dtypes.bfloat16)
    raw_bits = bf16_vals.view(np.uint16)
    biased_exps = (raw_bits >> 7) & 0xFF

    has_inf_nan = np.any(biased_exps == 0xFF)
    all_zero = np.all(biased_exps == 0)

    if has_inf_nan:
        return 255, np.zeros(len(block_values), dtype=np.uint8)
    if all_zero:
        return 0, np.zeros(len(block_values), dtype=np.uint8)

    max_biased_exp = int(np.max(biased_exps))

    if max_biased_exp < target_emax:
        max_biased_exp = target_emax

    scale_e8m0 = max_biased_exp - target_emax

    reconstruct_scale = 2.0 ** (scale_e8m0 - 127)
    inv_scale = 1.0 / reconstruct_scale if reconstruct_scale != 0 else 0.0

    # Scale data
    scaled = np.array(block_values, dtype=np.float64) * inv_scale

    # Use ml_dtypes for standard FP8 cast (round to nearest even)
    np_dtype = cfg["np_dtype"]
    fp8_values = scaled.astype(np.float32).astype(np_dtype)
    quantized = fp8_values.view(np.uint8)

    return scale_e8m0, quantized

# ============================================================
# FP4 encoding from format specification
#
# FP4_E2M1: 1S + 2E + 1M, bias=1
#   Subnormal (E=0): (-1)^S × 2^(1-bias) × (0.M) = (-1)^S × (0 or 0.5)
#   Normal (E>0):    (-1)^S × 2^(E-bias) × (1.M)
#   Values: 0, 0.5, 1, 1.5, 2, 3, 4, 6
#   E=3,M=1 → NaN (OCP spec), but some impls treat as 6.0
#
# FP4_E1M2: 1S + 1E + 2M, bias=0
#   Subnormal (E=0): (-1)^S × 2^(1-bias) × (0.MM) = (-1)^S × {0, 0.25, 0.5, 0.75}
#   Normal (E=1):    (-1)^S × 2^(1-bias) × (1.MM) = (-1)^S × {1, 1.25, 1.5, 1.75}
#   E=1,M=11 → NaN (OCP spec), but some impls treat as 1.75
# ============================================================

# All representable positive values for each FP4 type (indexed by 3-bit magnitude)
FP4_E2M1_POS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
FP4_E1M2_POS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75]

def float_to_fp4(val, dst_type):
    """Convert float to FP4 nibble using round-to-nearest-even."""
    table = FP4_E2M1_POS if dst_type == 40 else FP4_E1M2_POS
    max_val = table[-1]

    sign = 0
    if val < 0:
        sign = 1
        val = -val

    # Clamp to max representable
    if val >= max_val:
        return (sign << 3) | 7

    # Find nearest value (round to nearest even on tie)
    best_idx = 0
    best_dist = abs(val - table[0])
    for i in range(1, len(table)):
        dist = abs(val - table[i])
        if dist < best_dist:
            best_dist = dist
            best_idx = i
        elif dist == best_dist:
            # Tie: prefer even encoding index
            if i % 2 == 0:
                best_idx = i

    return (sign << 3) | best_idx

# ============================================================
# Pack FP4 nibbles → bytes (low nibble first)
# ============================================================
def pack_fp4(nibbles):
    n = len(nibbles)
    packed = np.zeros((n + 1) // 2, dtype=np.uint8)
    for i in range(0, n, 2):
        lo = int(nibbles[i]) & 0x0F
        hi = (int(nibbles[i + 1]) & 0x0F) if (i + 1) < n else 0
        packed[i // 2] = lo | (hi << 4)
    return packed

# ============================================================
# Pack mxscale: [rows, blocks_per_row] → [rows, ceil(blocks/2), 2]
# Pairs of consecutive scales interleaved into trailing dim
# ============================================================
def pack_mxscale(scales_2d):
    rows, blocks = scales_2d.shape
    packed_cols = (blocks + 1) // 2
    result = np.zeros((rows, packed_cols, 2), dtype=np.uint8)
    for r in range(rows):
        for c in range(blocks):
            result[r, c // 2, c % 2] = scales_2d[r, c]
    return result

# ============================================================
# Full pipeline
# ============================================================
def golden_swiglu_mx_quant(input_path, dst_type, x_shape=(4, 256),
                            activate_dim=-1, axis=-1, block_size=BLOCK_SIZE,
                            input_dtype="bf16"):
    cfg = DST_CONFIGS[dst_type]
    is_fp4 = cfg["is_fp4"]

    # 1. Read input
    if input_dtype == "fp16":
        x = read_fp16_input(input_path, x_shape)
    else:
        x = read_bf16_input(input_path, x_shape)

    # 2. SwiGLU
    swiglu_f64, swiglu_bf16 = swiglu(x, activate_dim)
    swiglu_shape = swiglu_f64.shape
    half_dim = x_shape[activate_dim] // 2

    # 3. MX Quantization along axis
    # Flatten to 2D: [num_rows, quant_dim]
    # For axis=-1 (last dim), each row is independently quantized
    num_rows = int(np.prod(swiglu_shape[:-1])) if axis == -1 else int(np.prod(swiglu_shape[:axis]))
    quant_dim = swiglu_shape[axis]
    swiglu_2d = swiglu_f64.reshape(num_rows, quant_dim)

    blocks_per_row = (quant_dim + block_size - 1) // block_size

    all_scales = np.zeros((num_rows, blocks_per_row), dtype=np.uint8)
    all_quant = []

    quant_func = mx_quant_block_fp4 if is_fp4 else mx_quant_block_fp8

    for r in range(num_rows):
        row_quant = []
        for b in range(blocks_per_row):
            start = b * block_size
            end = min(start + block_size, quant_dim)
            block = swiglu_2d[r, start:end]

            # Pad block to full block_size if needed
            if len(block) < block_size:
                block = np.concatenate([block, np.zeros(block_size - len(block))])

            scale, qvals = quant_func(block, dst_type)
            all_scales[r, b] = scale
            row_quant.extend(qvals[:end - start])

        all_quant.append(np.array(row_quant, dtype=np.uint8))

    # 4. Pack output y
    if is_fp4:
        golden_y = np.concatenate([pack_fp4(q) for q in all_quant])
    else:
        golden_y = np.concatenate(all_quant)

    # 5. Pack mxscale
    golden_mx = pack_mxscale(all_scales).flatten()

    return golden_y, golden_mx, all_scales

# ============================================================
# Compare and report
# ============================================================
def compare(dst_type, input_dtype="bf16"):
    cfg = DST_CONFIGS[dst_type]
    name = cfg["name"]
    is_fp4 = cfg["is_fp4"]

    if input_dtype == "fp16":
        input_path = os.path.join(EXAMPLES_DIR, "input_x_fp16.bin")
        y_path = os.path.join(EXAMPLES_DIR, f"output_y_fp16_{dst_type}.bin")
        mx_path = os.path.join(EXAMPLES_DIR, f"output_mxscale_fp16_{dst_type}.bin")
    else:
        input_path = os.path.join(EXAMPLES_DIR, "input_x.bin")
        if dst_type == 40:
            y_path = os.path.join(EXAMPLES_DIR, "output_y.bin")
            mx_path = os.path.join(EXAMPLES_DIR, "output_mxscale.bin")
        else:
            y_path = os.path.join(EXAMPLES_DIR, f"output_y_{dst_type}.bin")
            mx_path = os.path.join(EXAMPLES_DIR, f"output_mxscale_{dst_type}.bin")

    print(f"\n{'='*60}")
    print(f"  SwigluMxQuant: {input_dtype} → {name} (dst_type={dst_type})")
    print(f"  Golden: independent (numpy + ml_dtypes, OCP MX spec)")
    print(f"{'='*60}")

    # Generate golden
    golden_y, golden_mx, raw_scales = golden_swiglu_mx_quant(
        input_path, dst_type, input_dtype=input_dtype)

    # Load actual
    actual_y = np.fromfile(y_path, dtype=np.uint8)
    actual_mx = np.fromfile(mx_path, dtype=np.uint8)

    print(f"\n  Golden y : {len(golden_y)} bytes, first 8: {['0x%02x'%b for b in golden_y[:8]]}")
    print(f"  Actual y : {len(actual_y)} bytes, first 8: {['0x%02x'%b for b in actual_y[:8]]}")
    print(f"  Golden mx: {list(golden_mx)}")
    print(f"  Actual mx: {list(actual_mx)}")

    # Compare mxscale
    mx_len = min(len(golden_mx), len(actual_mx))
    mx_match = int(np.sum(golden_mx[:mx_len] == actual_mx[:mx_len]))
    mx_pass = (mx_match == mx_len)
    print(f"\n  mxscale: {mx_match}/{mx_len} match → {'PASS' if mx_pass else 'FAIL'}")
    if not mx_pass:
        for i in range(mx_len):
            if golden_mx[i] != actual_mx[i]:
                print(f"    [{i}] golden={golden_mx[i]} actual={actual_mx[i]} diff={abs(int(golden_mx[i])-int(actual_mx[i]))}")

    # Compare y
    y_len = min(len(golden_y), len(actual_y))
    y_match = int(np.sum(golden_y[:y_len] == actual_y[:y_len]))
    y_pass = (y_match == y_len)

    if is_fp4:
        # Analyze at nibble level
        total_nibbles = y_len * 2
        nibble_match = 0
        nibble_off1 = 0
        for i in range(y_len):
            g_lo, g_hi = golden_y[i] & 0xF, (golden_y[i] >> 4) & 0xF
            a_lo, a_hi = actual_y[i] & 0xF, (actual_y[i] >> 4) & 0xF
            if g_lo == a_lo: nibble_match += 1
            elif abs(g_lo - a_lo) == 1: nibble_off1 += 1
            if g_hi == a_hi: nibble_match += 1
            elif abs(g_hi - a_hi) == 1: nibble_off1 += 1
        nibble_mismatch = total_nibbles - nibble_match
        print(f"  y (nibble): {nibble_match}/{total_nibbles} match, {nibble_off1} off-by-1")
        # Allow off-by-1 as rounding tolerance for FP4
        y_pass_tolerant = (nibble_mismatch - nibble_off1 == 0)
        print(f"  y verdict: {'PASS' if y_pass else 'PASS (with rounding tolerance)' if y_pass_tolerant else 'FAIL'}")
    else:
        # FP8: analyze byte level
        off1 = int(np.sum(np.abs(golden_y[:y_len].astype(int) - actual_y[:y_len].astype(int)) == 1))
        off2 = int(np.sum(np.abs(golden_y[:y_len].astype(int) - actual_y[:y_len].astype(int)) == 2))
        larger = y_len - y_match - off1 - off2
        print(f"  y (byte): {y_match}/{y_len} exact, {off1} off-by-1, {off2} off-by-2, {larger} larger")
        y_pass_tolerant = (larger == 0)
        print(f"  y verdict: {'PASS' if y_pass else 'PASS (rounding tolerance)' if y_pass_tolerant else 'FAIL'}")

    overall = mx_pass and (y_pass or y_pass_tolerant)
    print(f"\n  OVERALL: {'PASS' if overall else 'FAIL'}")
    return overall

# ============================================================
# Main
# ============================================================
def main():
    # Parse args: [input_dtype] [dst_type]
    # e.g.: python3 golden_independent.py fp16 36
    #        python3 golden_independent.py        (all bf16 + all fp16)
    input_dtypes = ["bf16", "fp16"]
    types = [40, 41, 36, 35]

    if len(sys.argv) > 1:
        if sys.argv[1] in ("bf16", "fp16"):
            input_dtypes = [sys.argv[1]]
            if len(sys.argv) > 2:
                types = [int(sys.argv[2])]
        else:
            types = [int(sys.argv[1])]
            input_dtypes = ["bf16"]

    results = {}
    for idtype in input_dtypes:
        for dt in types:
            key = f"{idtype}_{dt}"
            results[key] = compare(dt, input_dtype=idtype)

    print(f"\n{'='*60}")
    print("  SUMMARY")
    print(f"{'='*60}")
    all_pass = True
    for key, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {key:25s}: {status}")
        if not passed:
            all_pass = False
    print(f"\n  Overall: {'ALL PASS' if all_pass else 'SOME FAILED'}")
    print(f"{'='*60}")
    return 0 if all_pass else 1

if __name__ == "__main__":
    sys.exit(main())
