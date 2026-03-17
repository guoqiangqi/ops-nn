#!/usr/bin/env python3
"""
Golden reference for SwigluMxQuant operator.

Test case: bf16 [2, 128] -> SwiGLU(activate_dim=-1, swiglu_mode=0) -> MX Quant(axis=-1, dst_type=FP4_E2M1)
  - After SwiGLU: [2, 64]
  - blocks_per_row = ceil(64/32) = 2
  - mxscale shape: [2, ceil(64/32)=2] -> [2, (2+1)//2=1] -> [2, 1, 2] = 4 bytes
  - y: fp4_e2m1 [2, 64] -> packed 64 bytes total (32 bytes/row)
"""

import numpy as np
import struct
import sys
import os

# ============================================================
# BF16 utilities
# ============================================================

def float_to_bf16_bits(val):
    """Convert float32 to bf16 bits (uint16), round-to-nearest-even."""
    bits = struct.unpack('<I', struct.pack('<f', val))[0]
    # Handle special values
    if np.isnan(val):
        return 0x7FC0  # BF16 NaN
    if np.isinf(val):
        return 0x7F80 if val > 0 else 0xFF80
    round_bit = 1 << 15
    lsb = (bits >> 16) & 1
    bits += round_bit - (1 if lsb == 0 else 0)
    return (bits >> 16) & 0xFFFF


def bf16_bits_to_float(bits):
    """Convert bf16 bits (uint16) to float32."""
    fp32_bits = int(bits) << 16
    return struct.unpack('<f', struct.pack('<I', fp32_bits & 0xFFFFFFFF))[0]


def float_to_bf16_trunc_bits(val):
    """Convert float32 to bf16 bits with truncation (no rounding), matching CAST_TRUNC."""
    bits = struct.unpack('<I', struct.pack('<f', val))[0]
    return (bits >> 16) & 0xFFFF


def bf16_mul(a_bits, b_bits):
    """Multiply two bf16 values (as uint16 bits), return bf16 bits (truncation)."""
    a_f = bf16_bits_to_float(a_bits)
    b_f = bf16_bits_to_float(b_bits)
    result = a_f * b_f
    return float_to_bf16_trunc_bits(result)


# ============================================================
# FP4_E2M1 encoding
# ============================================================

# FP4_E2M1: 1 sign + 2 exponent + 1 mantissa, bias = 1
# Representable positive values:
FP4_E2M1_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def float_to_fp4_e2m1_rint(val):
    """Convert float to FP4_E2M1 nibble (4 bits) using round-to-nearest-even."""
    sign = 0
    if val < 0:
        sign = 1
        val = -val

    # Saturate to max representable value
    if val > 6.0:
        return (sign << 3) | 7  # ±6.0

    # Find nearest FP4_E2M1 value using round-to-nearest-even
    best_idx = 0
    best_dist = abs(val - FP4_E2M1_VALUES[0])
    for i in range(1, len(FP4_E2M1_VALUES)):
        dist = abs(val - FP4_E2M1_VALUES[i])
        if dist < best_dist:
            best_dist = dist
            best_idx = i
        elif dist == best_dist:
            # Tie-breaking: round to even mantissa (even index)
            if i % 2 == 0:
                best_idx = i

    nibble = (sign << 3) | best_idx
    return nibble & 0x0F


# ============================================================
# MX Quantization constants
# ============================================================

BF16_EXP_MASK = 0x7F80
BF16_EXP_BIAS_FIELD = 0x7F00  # bias=127 in BF16 exponent field position
SHR_NUM_FOR_BF16 = 7
FP4_E2M1_BF16_MAX_EXP = 0x0100  # E2M1 emax=2 -> biased=129=0x81 -> field=0x0100
MAX_EXP_FOR_FP8 = 0x00FF
BF16_NAN_VAL = 0x7F81
SPECIAL_EXP_THRESHOLD = 0x0040
BLOCK_SIZE = 32


# ============================================================
# Input generation (matching C++ test)
# ============================================================

def generate_bf16_input(shape, seed=42):
    """Generate bf16 input data matching C++ srand(42)/rand() sequence."""
    # Use numpy to approximate C's rand() with seed=42
    # Note: for exact match with C rand(), we'd need to use ctypes.
    # For golden reference we generate our own deterministic data.
    rng = np.random.RandomState(seed)
    total = int(np.prod(shape))
    float_vals = rng.uniform(-1.0, 1.0, total).astype(np.float32)
    bf16_vals = np.array([float_to_bf16_bits(v) for v in float_vals], dtype=np.uint16)
    return bf16_vals.reshape(shape), float_vals.reshape(shape)


# ============================================================
# SwiGLU computation (swiglu_mode=0, activate_left=0)
# ============================================================

def swiglu_fp32(gate_bf16, up_bf16):
    """
    Compute SwiGLU in FP32 domain: SiLU(gate) * up = gate/(1+exp(-gate)) * up
    Input: bf16 bits arrays. Output: bf16 bits array (truncation cast).
    """
    n = len(gate_bf16)
    result_bf16 = np.zeros(n, dtype=np.uint16)

    for i in range(n):
        gate_f32 = bf16_bits_to_float(gate_bf16[i])
        up_f32 = bf16_bits_to_float(up_bf16[i])

        # SiLU(gate) = gate / (1 + exp(-gate))
        neg_gate = gate_f32 * (-1.0)
        exp_neg = float(np.exp(np.float32(neg_gate)))  # FP32 exp
        denom = exp_neg + 1.0
        silu = gate_f32 / denom
        swiglu = silu * up_f32

        # Cast FP32 -> BF16 with truncation (matching kernel CAST_TRUNC)
        result_bf16[i] = float_to_bf16_trunc_bits(swiglu)

    return result_bf16


# ============================================================
# MX Quantization
# ============================================================

def mx_quant_block(data_bf16, f4_emax=FP4_E2M1_BF16_MAX_EXP):
    """
    MX quantize a block of 32 BF16 elements (OCP scale_alg=0).
    Returns: (scale_e8m0: uint8, quantized_nibbles: uint8 array)
    """
    n = len(data_bf16)
    assert n == BLOCK_SIZE, f"Block size must be {BLOCK_SIZE}, got {n}"

    # Step 1: Extract BF16 exponents, find max
    exponents = np.array([int(b) & BF16_EXP_MASK for b in data_bf16], dtype=np.uint16)
    max_exp = int(np.max(exponents))

    # Special cases
    is_inf = (max_exp == BF16_EXP_MASK)
    is_zero = (max_exp == 0)

    if is_inf:
        scale_e8m0 = 0xFF
        quantized = np.zeros(n, dtype=np.uint8)
        return scale_e8m0, quantized

    if is_zero:
        scale_e8m0 = 0
        quantized = np.zeros(n, dtype=np.uint8)
        return scale_e8m0, quantized

    # Step 2: Clamp maxExp >= f4Emax
    if max_exp < f4_emax:
        max_exp = f4_emax

    # Step 3: Compute shared exponent and scale
    shared_exp = max_exp - f4_emax
    scale_e8m0 = (shared_exp >> SHR_NUM_FOR_BF16) & 0xFF

    # Step 4: Compute halfScale (inverse scale as BF16 exponent field)
    half_scale_bits = BF16_EXP_BIAS_FIELD - shared_exp
    if shared_exp == BF16_EXP_BIAS_FIELD:
        half_scale_bits = SPECIAL_EXP_THRESHOLD

    # Step 5: Quantize each element
    quantized = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        scaled_bits = bf16_mul(data_bf16[i], half_scale_bits)
        scaled_float = bf16_bits_to_float(scaled_bits)
        quantized[i] = float_to_fp4_e2m1_rint(scaled_float)

    return scale_e8m0, quantized


def mx_quant_row(row_bf16, block_size=BLOCK_SIZE):
    """MX quantize a row of BF16 elements."""
    n = len(row_bf16)
    num_blocks = (n + block_size - 1) // block_size
    scales = []
    quant_nibbles = []

    for b in range(num_blocks):
        start = b * block_size
        end = min(start + block_size, n)
        block = row_bf16[start:end]

        # Pad if needed
        if len(block) < block_size:
            pad = np.zeros(block_size - len(block), dtype=np.uint16)
            block = np.concatenate([block, pad])

        scale, quant = mx_quant_block(block)
        scales.append(scale)
        quant_nibbles.extend(quant[:end - start])

    return np.array(scales, dtype=np.uint8), np.array(quant_nibbles, dtype=np.uint8)


# ============================================================
# FP4 packing
# ============================================================

def pack_fp4_nibbles(nibbles):
    """Pack FP4 nibbles into bytes. Two nibbles per byte, low nibble first."""
    n = len(nibbles)
    packed = np.zeros((n + 1) // 2, dtype=np.uint8)
    for i in range(0, n, 2):
        low = nibbles[i] & 0x0F
        high = (nibbles[i + 1] & 0x0F) if (i + 1) < n else 0
        packed[i // 2] = low | (high << 4)
    return packed


# ============================================================
# mxscale packing: [rows, blocks_per_row] -> [rows, ceil(blocks/2), 2]
# ============================================================

def pack_mxscale(all_scales, num_rows, blocks_per_row):
    """Pack scales into [num_rows, ceil(blocks_per_row/2), 2]."""
    packed_cols = (blocks_per_row + 1) // 2
    result = np.zeros((num_rows, packed_cols, 2), dtype=np.uint8)

    for r in range(num_rows):
        for c in range(blocks_per_row):
            pair_idx = c // 2
            slot = c % 2
            result[r, pair_idx, slot] = all_scales[r][c]

    return result


# ============================================================
# Main
# ============================================================

def main():
    # Test parameters (small shape)
    x_shape = (2, 128)
    activate_dim = -1  # last dim
    axis = -1          # last dim
    dst_type = 40      # FP4_E2M1
    block_size = 32
    swiglu_mode = 0
    activate_left = False

    half_dim = x_shape[1] // 2  # 64
    num_rows = x_shape[0]       # 2
    blocks_per_row = (half_dim + block_size - 1) // block_size  # 2

    # mxscale shape: [2, ceil(64/32)=2] -> [2, (2+1)//2=1] -> [2, 1, 2]
    mxscale_packed_cols = (blocks_per_row + 1) // 2
    mxscale_shape = (num_rows, mxscale_packed_cols, 2)

    print("=" * 60)
    print("SwigluMxQuant Golden Reference")
    print("=" * 60)
    print(f"Input: bf16 {list(x_shape)}")
    print(f"activate_dim={activate_dim}, axis={axis}, swiglu_mode={swiglu_mode}")
    print(f"activate_left={activate_left}, dst_type={dst_type} (FP4_E2M1)")
    print(f"After SwiGLU: [{num_rows}, {half_dim}]")
    print(f"blocks_per_row={blocks_per_row}, mxscale_shape={list(mxscale_shape)}")
    print()

    # Step 1: Generate input
    print("[Step 1] Generating input data (numpy seed=42)...")
    x_bf16, x_float = generate_bf16_input(x_shape, seed=42)
    print(f"  x_bf16 shape: {x_bf16.shape}")
    print(f"  x float[0, :5]: {[f'{v:.4f}' for v in x_float[0, :5]]}")

    # Save input binary for cannsim test
    examples_dir = os.path.dirname(os.path.abspath(__file__))
    input_bin_path = os.path.join(examples_dir, "input_x.bin")
    x_bf16.flatten().tofile(input_bin_path)
    print(f"  Saved input to {input_bin_path}")

    # Step 2: SwiGLU (swiglu_mode=0, activate_left=False)
    print("\n[Step 2] Computing SwiGLU (mode=0, activate_left=False)...")
    gate = x_bf16[:, :half_dim]   # [2, 64]
    up = x_bf16[:, half_dim:]     # [2, 64]
    print(f"  Gate shape: {gate.shape}, Up shape: {up.shape}")
    print(f"  Gate[0,:3] as float: {[f'{bf16_bits_to_float(v):.4f}' for v in gate[0, :3]]}")
    print(f"  Up[0,:3] as float: {[f'{bf16_bits_to_float(v):.4f}' for v in up[0, :3]]}")

    swiglu_result = np.zeros((num_rows, half_dim), dtype=np.uint16)
    for r in range(num_rows):
        swiglu_result[r] = swiglu_fp32(gate[r], up[r])

    print(f"  SwiGLU[0,:5] as float: {[f'{bf16_bits_to_float(v):.6f}' for v in swiglu_result[0, :5]]}")

    # Step 3: MX Quantization
    print("\n[Step 3] MX Quantization (OCP, block_size=32)...")
    all_scales = []
    all_quant = []
    for r in range(num_rows):
        scales, quant = mx_quant_row(swiglu_result[r], block_size)
        all_scales.append(scales)
        all_quant.append(quant)
        print(f"  Row {r}: scales={list(scales)} (e8m0), first 5 nibbles={list(quant[:5])}")

    # Step 4: Pack FP4 output
    print("\n[Step 4] Packing FP4 output...")
    golden_y_list = []
    for r in range(num_rows):
        packed = pack_fp4_nibbles(all_quant[r])
        golden_y_list.append(packed)

    golden_y = np.concatenate(golden_y_list)
    print(f"  Golden y: {len(golden_y)} bytes")
    print(f"  First 8 bytes: {['0x%02x' % b for b in golden_y[:8]]}")

    # Step 5: Pack mxscale
    print("\n[Step 5] Packing mxscale...")
    golden_mxscale = pack_mxscale(all_scales, num_rows, blocks_per_row)
    golden_mxscale_flat = golden_mxscale.flatten()
    print(f"  Golden mxscale shape: {golden_mxscale.shape}")
    print(f"  Golden mxscale flat: {list(golden_mxscale_flat)}")

    # Save golden outputs
    golden_y_path = os.path.join(examples_dir, "golden_y.bin")
    golden_mxscale_path = os.path.join(examples_dir, "golden_mxscale.bin")
    golden_y.tofile(golden_y_path)
    golden_mxscale_flat.tofile(golden_mxscale_path)
    print(f"\n  Saved golden_y.bin ({len(golden_y)} bytes)")
    print(f"  Saved golden_mxscale.bin ({len(golden_mxscale_flat)} bytes)")

    # Step 6: Compare with cannsim output if available
    print("\n" + "=" * 60)
    output_y_file = os.path.join(examples_dir, "output_y.bin")
    output_mxscale_file = os.path.join(examples_dir, "output_mxscale.bin")

    if not os.path.exists(output_y_file):
        print("No cannsim output found. Run the operator first, then re-run this script to compare.")
        print("=" * 60)
        return 0

    print("COMPARING with cannsim output...")

    with open(output_y_file, 'rb') as f:
        actual_y = np.frombuffer(f.read(), dtype=np.uint8)
    with open(output_mxscale_file, 'rb') as f:
        actual_mxscale = np.frombuffer(f.read(), dtype=np.uint8)

    # Compare y
    y_total = min(len(golden_y), len(actual_y))
    y_mismatches = []
    for i in range(y_total):
        if golden_y[i] != actual_y[i]:
            y_mismatches.append((i, golden_y[i], actual_y[i]))

    print(f"\n### Output y (fp4_e2m1 packed)")
    print(f"  Golden bytes: {len(golden_y)}, Actual bytes: {len(actual_y)}")
    print(f"  Matching: {y_total - len(y_mismatches)}/{y_total}")
    y_pass = (len(y_mismatches) == 0 and len(golden_y) == len(actual_y))
    print(f"  Status: {'PASS' if y_pass else 'FAIL'}")
    if y_mismatches:
        for idx, g, a in y_mismatches[:20]:
            print(f"    byte[{idx}]: golden=0x{g:02x} actual=0x{a:02x} "
                  f"(lo: {g&0xf} vs {a&0xf}, hi: {(g>>4)&0xf} vs {(a>>4)&0xf})")

    # Compare mxscale
    scale_total = min(len(golden_mxscale_flat), len(actual_mxscale))
    scale_mismatches = []
    for i in range(scale_total):
        if golden_mxscale_flat[i] != actual_mxscale[i]:
            scale_mismatches.append((i, golden_mxscale_flat[i], actual_mxscale[i]))

    print(f"\n### Output mxscale (fp8_e8m0)")
    print(f"  Golden: {list(golden_mxscale_flat)}")
    print(f"  Actual: {list(actual_mxscale[:scale_total])}")
    print(f"  Matching: {scale_total - len(scale_mismatches)}/{scale_total}")
    scale_pass = (len(scale_mismatches) == 0 and len(golden_mxscale_flat) == len(actual_mxscale))
    print(f"  Status: {'PASS' if scale_pass else 'FAIL'}")

    overall = y_pass and scale_pass
    print(f"\n{'='*60}")
    print(f"OVERALL: {'PASS' if overall else 'FAIL'}")
    print(f"{'='*60}")
    return 0 if overall else 1


if __name__ == '__main__':
    sys.exit(main())
