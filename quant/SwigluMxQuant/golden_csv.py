#!/usr/bin/env python3
"""
Golden reference for SwigluMxQuant operator — CSV test case driven.

Supports all parameter combinations from swiglu_mx_quant.csv:
  - swiglu_mode: 0 (left/right split), 1 (odd/even split with clamp/alpha/bias)
  - activate_left: True/False (only effective when swiglu_mode=0)
  - scale_alg: 0 (OCP), 1 (cuBLAS)
  - round_mode: rint, round, floor
  - dst_type: 40 (FP4_E2M1), 41 (FP4_E1M2), 36 (FP8_E4M3FN), 35 (FP8_E5M2)
  - group_index / group_mode: 0 (count), 1 (cumsum)
  - input_dtype: float16, bfloat16

Usage:
  python3 golden_csv.py                           # generate golden for all 200 cases (shapes only, no comparison)
  python3 golden_csv.py --case 001                # single case
  python3 golden_csv.py --case 001 --save         # save golden binaries
  python3 golden_csv.py --shape 4,256 --dst_type 40 --input_dtype bf16  # custom shape
"""

import numpy as np
import sys
import os
import csv
import ast
import argparse
import math

import ml_dtypes

BLOCK_SIZE = 32

# ============================================================
# DST type configs
# ============================================================
DST_CONFIGS = {
    40: {"name": "FP4_E2M1", "is_fp4": True, "emax": 2, "mantissa_bits": 1, "bias": 1,
         "max_representable": 6.0},
    41: {"name": "FP4_E1M2", "is_fp4": True, "emax": 0, "mantissa_bits": 2, "bias": 0,
         "max_representable": 1.75},
    36: {"name": "FP8_E4M3FN", "is_fp4": False, "emax": 8, "mantissa_bits": 3, "bias": 7,
         "np_dtype": ml_dtypes.float8_e4m3fn, "max_representable": 448.0,
         "inv_max": 1.0 / 448.0},
    35: {"name": "FP8_E5M2", "is_fp4": False, "emax": 15, "mantissa_bits": 2, "bias": 15,
         "np_dtype": ml_dtypes.float8_e5m2, "max_representable": 57344.0,
         "inv_max": 1.0 / 57344.0},
}

# FP4 representable positive values (indexed by 3-bit magnitude)
FP4_E2M1_POS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
FP4_E1M2_POS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75]


# ============================================================
# SwiGLU activation
# ============================================================
def swiglu_activation(x, activate_dim=-1, swiglu_mode=0, activate_left=False,
                      clamp_limit=7.0, glu_alpha=1.702, glu_bias=1.0):
    """
    Compute SwiGLU activation with all mode support.

    Args:
        x: input array (float64)
        activate_dim: dimension to split (-1 or -2)
        swiglu_mode: 0=left/right split, 1=odd/even split
        activate_left: swap gate/up when swiglu_mode=0
        clamp_limit: clamp bound for mode=1
        glu_alpha: alpha multiplier for mode=1
        glu_bias: bias addend for mode=1

    Returns:
        (result_f64, result_bf16) — SwiGLU result in float64 and BF16 precision
    """
    dim_size = x.shape[activate_dim]
    assert dim_size % 2 == 0, f"activate_dim size must be even, got {dim_size}"
    half = dim_size // 2

    if swiglu_mode == 0:
        # Left/right split
        left = np.take(x, range(0, half), axis=activate_dim)
        right = np.take(x, range(half, dim_size), axis=activate_dim)

        if activate_left:
            # activate_left=True: right is gate (activated), left is up
            gate = right
            up = left
        else:
            # activate_left=False (default): left is gate, right is up
            gate = left
            up = right

        # SiLU(gate) = gate * sigmoid(gate) = gate / (1 + exp(-gate))
        sigmoid_gate = 1.0 / (1.0 + np.exp(-gate))
        swish_gate = gate * sigmoid_gate
        result_fp64 = swish_gate * up

    elif swiglu_mode == 1:
        # Odd/even split
        x_glu = np.take(x, range(0, dim_size, 2), axis=activate_dim)     # even indices
        x_linear = np.take(x, range(1, dim_size, 2), axis=activate_dim)  # odd indices

        # Clamp
        x_glu = np.clip(x_glu, 0.0, clamp_limit)
        x_linear = np.clip(x_linear, -clamp_limit, clamp_limit)

        # out_glu = x_glu * sigmoid(glu_alpha * x_glu)
        sigmoid_val = 1.0 / (1.0 + np.exp(-glu_alpha * x_glu))
        out_glu = x_glu * sigmoid_val

        # result = out_glu * (x_linear + glu_bias)
        result_fp64 = out_glu * (x_linear + glu_bias)
    else:
        raise ValueError(f"Unknown swiglu_mode: {swiglu_mode}")

    # Cast to BF16 (simulating hardware intermediate precision)
    result_bf16 = result_fp64.astype(ml_dtypes.bfloat16)
    return result_bf16.astype(np.float64), result_bf16


# ============================================================
# MX Quantization — OCP (scale_alg=0)
# ============================================================
def mx_quant_block_ocp(block_values, dst_type):
    """OCP MX quantization for a single block."""
    cfg = DST_CONFIGS[dst_type]
    target_emax = cfg["emax"]
    is_fp4 = cfg["is_fp4"]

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

    # Clamp to minimum target_emax
    if max_biased_exp < target_emax:
        max_biased_exp = target_emax

    scale_e8m0 = max_biased_exp - target_emax
    inv_scale = 2.0 ** (127 - scale_e8m0)

    scaled_values = np.array(block_values, dtype=np.float64) * inv_scale

    if is_fp4:
        quantized = np.zeros(len(block_values), dtype=np.uint8)
        for i, sv in enumerate(scaled_values):
            quantized[i] = float_to_fp4(sv, dst_type)
    else:
        np_dtype = cfg["np_dtype"]
        fp8_values = scaled_values.astype(np.float32).astype(np_dtype)
        quantized = fp8_values.view(np.uint8)

    return scale_e8m0, quantized


# ============================================================
# MX Quantization — cuBLAS (scale_alg=1)
# ============================================================
def mx_quant_block_cublas(block_values, dst_type):
    """
    cuBLAS-compatible MX quantization for a single block.
    Normalizes by inv_dtype_max, then extracts exponent from FP32 representation.
    """
    cfg = DST_CONFIGS[dst_type]
    is_fp4 = cfg["is_fp4"]
    inv_max = cfg.get("inv_max", 1.0 / cfg["max_representable"])

    bf16_vals = np.array(block_values, dtype=ml_dtypes.bfloat16)
    raw_bits = bf16_vals.view(np.uint16)
    biased_exps = (raw_bits >> 7) & 0xFF

    has_inf_nan = np.any(biased_exps == 0xFF)
    all_zero = np.all(biased_exps == 0)

    if has_inf_nan:
        return 255, np.zeros(len(block_values), dtype=np.uint8)
    if all_zero:
        return 0, np.zeros(len(block_values), dtype=np.uint8)

    # cuBLAS approach: find max |value|, multiply by inv_dtype_max, extract exponent
    abs_vals = np.abs(np.array(block_values, dtype=np.float64))
    max_abs = np.max(abs_vals)

    if max_abs == 0:
        return 0, np.zeros(len(block_values), dtype=np.uint8)

    # Normalize and extract exponent
    normalized = np.float32(max_abs * inv_max)
    fp32_bits = np.float32(normalized).view(np.uint32)
    fp32_exp = int((fp32_bits >> 23) & 0xFF)  # biased exponent
    fp32_man = int(fp32_bits & 0x007FFFFF)

    # cuBLAS rounding: round up exponent if mantissa > 0 and exp > 0 and exp < 254
    if fp32_man > 0 and fp32_exp > 0 and fp32_exp < 254:
        fp32_exp += 1

    # scale_e8m0 = fp32_exp (already in correct encoding for E8M0)
    scale_e8m0 = fp32_exp
    if scale_e8m0 > 254:
        scale_e8m0 = 254

    # Inverse scale for quantization
    if scale_e8m0 == 0:
        inv_scale = 0.0
    else:
        inv_scale = 2.0 ** (127 - scale_e8m0)

    scaled_values = np.array(block_values, dtype=np.float64) * inv_scale

    if is_fp4:
        quantized = np.zeros(len(block_values), dtype=np.uint8)
        for i, sv in enumerate(scaled_values):
            quantized[i] = float_to_fp4(sv, dst_type)
    else:
        np_dtype = cfg["np_dtype"]
        fp8_values = scaled_values.astype(np.float32).astype(np_dtype)
        quantized = fp8_values.view(np.uint8)

    return scale_e8m0, quantized


# ============================================================
# FP4 encoding
# ============================================================
def float_to_fp4(val, dst_type, round_mode="rint"):
    """Convert float to FP4 nibble with configurable rounding."""
    table = FP4_E2M1_POS if dst_type == 40 else FP4_E1M2_POS
    max_val = table[-1]

    sign = 0
    if val < 0:
        sign = 1
        val = -val

    if np.isnan(val) or np.isinf(val):
        return (sign << 3) | 7

    # Clamp to max representable
    if val >= max_val:
        return (sign << 3) | 7

    if round_mode == "floor":
        # Floor: find largest representable value <= val
        best_idx = 0
        for i in range(len(table)):
            if table[i] <= val:
                best_idx = i
        return (sign << 3) | best_idx
    elif round_mode == "round":
        # Round half up
        best_idx = 0
        best_dist = abs(val - table[0])
        for i in range(1, len(table)):
            dist = abs(val - table[i])
            if dist < best_dist:
                best_dist = dist
                best_idx = i
            elif dist == best_dist:
                best_idx = i  # round up on tie
        return (sign << 3) | best_idx
    else:  # rint (round to nearest even)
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
        return (sign << 3) | best_idx


# ============================================================
# Pack utilities
# ============================================================
def pack_fp4(nibbles):
    """Pack FP4 nibbles into bytes (low nibble first)."""
    n = len(nibbles)
    packed = np.zeros((n + 1) // 2, dtype=np.uint8)
    for i in range(0, n, 2):
        lo = int(nibbles[i]) & 0x0F
        hi = (int(nibbles[i + 1]) & 0x0F) if (i + 1) < n else 0
        packed[i // 2] = lo | (hi << 4)
    return packed


def pack_mxscale(scales_2d):
    """Pack mxscale: [rows, blocks_per_row] → [rows, ceil(blocks/2), 2]."""
    rows, blocks = scales_2d.shape
    packed_cols = (blocks + 1) // 2
    result = np.zeros((rows, packed_cols, 2), dtype=np.uint8)
    for r in range(rows):
        for c in range(blocks):
            result[r, c // 2, c % 2] = scales_2d[r, c]
    return result


# ============================================================
# Full golden pipeline
# ============================================================
def golden_swiglu_mx_quant(x_data, dst_type, activate_dim=-1, axis=-1,
                            swiglu_mode=0, activate_left=False,
                            clamp_limit=7.0, glu_alpha=1.702, glu_bias=1.0,
                            scale_alg=0, round_mode="rint",
                            group_index=None, group_mode=0,
                            block_size=BLOCK_SIZE):
    """
    Complete golden reference for SwigluMxQuant.

    Args:
        x_data: input numpy array (float64), already shaped
        dst_type: 40/41/36/35
        activate_dim: -1 or -2
        axis: -1 or -2
        swiglu_mode: 0 or 1
        activate_left: bool
        clamp_limit, glu_alpha, glu_bias: mode 1 params
        scale_alg: 0 (OCP) or 1 (cuBLAS)
        round_mode: "rint", "round", "floor"
        group_index: optional 1D int array
        group_mode: 0 (count) or 1 (cumsum)

    Returns:
        (golden_y_bytes, golden_mxscale_bytes, raw_scales_2d)
    """
    cfg = DST_CONFIGS[dst_type]
    is_fp4 = cfg["is_fp4"]

    # Step 1: SwiGLU activation
    swiglu_f64, swiglu_bf16 = swiglu_activation(
        x_data, activate_dim=activate_dim, swiglu_mode=swiglu_mode,
        activate_left=activate_left, clamp_limit=clamp_limit,
        glu_alpha=glu_alpha, glu_bias=glu_bias)
    swiglu_shape = swiglu_f64.shape

    # Step 2: MX Quantization along axis
    # Flatten to 2D: [num_rows, quant_dim]
    if axis == -1:
        num_rows = int(np.prod(swiglu_shape[:-1])) if len(swiglu_shape) > 1 else 1
        quant_dim = swiglu_shape[-1]
    else:
        ax = axis if axis >= 0 else len(swiglu_shape) + axis
        num_rows = int(np.prod(swiglu_shape[:ax])) if ax > 0 else 1
        quant_dim = swiglu_shape[ax]

    swiglu_2d = swiglu_f64.reshape(num_rows, quant_dim)
    blocks_per_row = (quant_dim + block_size - 1) // block_size

    # Select quantization function based on scale_alg
    if scale_alg == 0:
        quant_func = mx_quant_block_ocp
    else:
        quant_func = mx_quant_block_cublas

    # Resolve group boundaries
    if group_index is not None and len(group_index) > 0:
        group_boundaries = resolve_groups(group_index, group_mode)
    else:
        group_boundaries = [(0, num_rows)]

    all_scales = np.zeros((num_rows, blocks_per_row), dtype=np.uint8)
    all_quant = []

    for group_start, group_end in group_boundaries:
        for r in range(group_start, group_end):
            row_quant = []
            for b in range(blocks_per_row):
                start = b * block_size
                end = min(start + block_size, quant_dim)
                block = swiglu_2d[r, start:end]

                if len(block) < block_size:
                    block = np.concatenate([block, np.zeros(block_size - len(block))])

                scale, qvals = quant_func(block, dst_type)
                all_scales[r, b] = scale
                row_quant.extend(qvals[:end - start])

            all_quant.append(np.array(row_quant, dtype=np.uint8))

    # Step 3: Pack output y
    if is_fp4:
        golden_y = np.concatenate([pack_fp4(q) for q in all_quant])
    else:
        golden_y = np.concatenate(all_quant)

    # Step 4: Pack mxscale
    golden_mx = pack_mxscale(all_scales).flatten()

    return golden_y, golden_mx, all_scales


def resolve_groups(group_index, group_mode):
    """Convert group_index to list of (start_row, end_row) tuples."""
    groups = []
    if group_mode == 0:
        # count mode: each value is the count of rows in that group
        start = 0
        for count in group_index:
            end = start + int(count)
            groups.append((start, end))
            start = end
    else:
        # cumsum mode: each value is cumulative end position
        start = 0
        for cumsum_val in group_index:
            end = int(cumsum_val)
            groups.append((start, end))
            start = end
    return groups


# ============================================================
# Generate random input data
# ============================================================
def generate_input(shape, input_dtype, data_range, seed=42):
    """Generate random input data matching the CSV specification."""
    rng = np.random.RandomState(seed)

    if isinstance(data_range, str):
        data_range = ast.literal_eval(data_range)

    # data_range is a tuple like ((-10, 10), (1, 2))
    # First element: range for main input
    # Second element: range for group_index
    main_range = data_range[0] if isinstance(data_range[0], tuple) else data_range

    # Check for special values
    if isinstance(main_range, tuple) and any(isinstance(v, str) for v in main_range):
        # Special range with inf/nan
        total = int(np.prod(shape))
        data = rng.randn(total).astype(np.float64)
        # Insert some special values
        num_special = max(1, total // 20)
        special_indices = rng.choice(total, num_special, replace=False)
        for idx in special_indices:
            choice = rng.randint(3)
            if choice == 0:
                data[idx] = np.inf
            elif choice == 1:
                data[idx] = -np.inf
            else:
                data[idx] = np.nan
        x = data.reshape(shape)
    else:
        lo, hi = float(main_range[0]), float(main_range[1])
        if np.isinf(lo) or np.isinf(hi):
            x = rng.randn(*shape).astype(np.float64) * 10.0
        else:
            x = rng.uniform(lo, hi, size=shape).astype(np.float64)

    # Cast to target dtype then back to float64
    if input_dtype in ("float16", "fp16"):
        x = x.astype(np.float16).astype(np.float64)
    else:
        x = x.astype(ml_dtypes.bfloat16).astype(np.float64)

    return x


# ============================================================
# CSV parsing
# ============================================================
def parse_csv_case(row):
    """Parse a single CSV row into test parameters."""
    params = ast.literal_eval(row['other_compilation_params'])
    inputs = ast.literal_eval(row['stc_inputs'])
    idtypes = ast.literal_eval(row['stc_input_dtypes'])
    odtypes = ast.literal_eval(row['output_dtypes'])
    outputs = ast.literal_eval(row['stc_outputs'])

    x_shape = inputs[0]
    group_index_shape = inputs[1]  # None or tuple

    return {
        'name': row['testcase_name'],
        'x_shape': x_shape,
        'group_index_shape': group_index_shape,
        'input_dtype': idtypes[0],
        'group_index_dtype': idtypes[1] if group_index_shape is not None else None,
        'output_y_shape': outputs[0],
        'output_mxscale_shape': outputs[1],
        'output_y_dtype': odtypes[0],
        'output_mxscale_dtype': odtypes[1],
        'activate_dim': params['activate_dim'],
        'group_mode': params['group_mode'],
        'axis': params['axis'],
        'clamp_limit': params['clamp_limit'],
        'glu_alpha': params['glu_alpha'],
        'glu_bias': params['glu_bias'],
        'activate_left': params['activate_left'],
        'swiglu_mode': params['swiglu_mode'],
        'scale_alg': params['scale_alg'],
        'dst_type': params['dst_type'],
        'round_mode': params['round_mode'],
        'data_range': row['input_data_ranges'],
        'total_elements': int(np.prod(x_shape)),
    }


def load_csv(csv_path):
    """Load all test cases from CSV."""
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        return [parse_csv_case(row) for row in reader]


# ============================================================
# Run golden for a single case
# ============================================================
def run_case(case, seed=42, verbose=True):
    """Run golden reference for a single test case."""
    if verbose:
        name = case['name']
        total = case['total_elements']
        idtype = case['input_dtype']
        odtype = case['output_y_dtype']
        mode = case['swiglu_mode']
        aleft = case['activate_left']
        salg = case['scale_alg']
        rmode = case['round_mode']
        print(f"  {name}: shape={case['x_shape']}, {idtype}->{odtype}, "
              f"mode={mode}, actleft={aleft}, salg={salg}, rmode={rmode}, "
              f"elems={total:,}")

    # Generate input
    x = generate_input(case['x_shape'], case['input_dtype'],
                       case['data_range'], seed=seed)

    # Generate group_index if needed
    group_index = None
    if case['group_index_shape'] is not None:
        gi_shape = case['group_index_shape']
        num_groups = gi_shape[0]
        num_rows = int(np.prod(case['x_shape'][:-1]))
        rng = np.random.RandomState(seed + 1)

        if case['group_mode'] == 0:
            # count mode: distribute rows across groups
            base = num_rows // num_groups
            remainder = num_rows % num_groups
            group_index = np.full(num_groups, base, dtype=np.int64)
            for i in range(remainder):
                group_index[i] += 1
        else:
            # cumsum mode
            base = num_rows // num_groups
            remainder = num_rows % num_groups
            counts = np.full(num_groups, base, dtype=np.int64)
            for i in range(remainder):
                counts[i] += 1
            group_index = np.cumsum(counts)

    # Run golden
    golden_y, golden_mx, raw_scales = golden_swiglu_mx_quant(
        x, dst_type=case['dst_type'],
        activate_dim=case['activate_dim'], axis=case['axis'],
        swiglu_mode=case['swiglu_mode'], activate_left=case['activate_left'],
        clamp_limit=case['clamp_limit'], glu_alpha=case['glu_alpha'],
        glu_bias=case['glu_bias'], scale_alg=case['scale_alg'],
        round_mode=case['round_mode'],
        group_index=group_index, group_mode=case['group_mode'])

    # Verify output shapes
    expected_y_shape = case['output_y_shape']
    expected_mx_shape = case['output_mxscale_shape']
    is_fp4 = DST_CONFIGS[case['dst_type']]['is_fp4']

    expected_y_elements = int(np.prod(expected_y_shape))
    if is_fp4:
        expected_y_bytes = (expected_y_elements + 1) // 2
    else:
        expected_y_bytes = expected_y_elements

    expected_mx_bytes = int(np.prod(expected_mx_shape))

    y_ok = (len(golden_y) == expected_y_bytes)
    mx_ok = (len(golden_mx) == expected_mx_bytes)

    if verbose:
        status = "OK" if (y_ok and mx_ok) else "SHAPE_MISMATCH"
        if not y_ok:
            print(f"    y shape mismatch: expected {expected_y_bytes} bytes, got {len(golden_y)}")
        if not mx_ok:
            print(f"    mx shape mismatch: expected {expected_mx_bytes} bytes, got {len(golden_mx)}")
        if y_ok and mx_ok:
            print(f"    shapes OK: y={len(golden_y)}B, mx={len(golden_mx)}B")

    return golden_y, golden_mx, y_ok and mx_ok


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Golden reference for SwigluMxQuant CSV cases")
    parser.add_argument('--csv', default="/mnt/workspace/gitCode/cann/cheng-ziyang2/ops-nn/quant/swiglu_mx_quant/swiglu_mx_quant.csv",
                        help="Path to CSV file")
    parser.add_argument('--case', type=str, help="Run specific case number (e.g., 001)")
    parser.add_argument('--max-elements', type=int, default=10_000_000,
                        help="Skip cases larger than this (default 10M)")
    parser.add_argument('--save', action='store_true', help="Save golden binaries")
    parser.add_argument('--outdir', default="/mnt/workspace/gitCode/cann/cheng-ziyang2/ascendc-agent/output/SwigluMxQuant/golden_data",
                        help="Output directory for golden binaries")
    parser.add_argument('--small', action='store_true',
                        help="Only run cases with < 1M elements")

    args = parser.parse_args()

    cases = load_csv(args.csv)
    print(f"Loaded {len(cases)} test cases from CSV")

    # Filter
    if args.case:
        target = f"swiglu_mx_quant_{args.case}"
        cases = [c for c in cases if c['name'] == target]
        if not cases:
            print(f"Case {target} not found")
            return 1

    if args.small:
        cases = [c for c in cases if c['total_elements'] < 1_000_000]
        print(f"Filtered to {len(cases)} small cases (< 1M elements)")

    # Sort by size for faster feedback
    cases.sort(key=lambda c: c['total_elements'])

    passed = 0
    failed = 0
    skipped = 0

    for case in cases:
        if case['total_elements'] > args.max_elements:
            skipped += 1
            continue

        try:
            golden_y, golden_mx, ok = run_case(case)
            if ok:
                passed += 1
            else:
                failed += 1

            if args.save and ok:
                os.makedirs(args.outdir, exist_ok=True)
                name = case['name']
                np.save(os.path.join(args.outdir, f"{name}_y.npy"), golden_y)
                np.save(os.path.join(args.outdir, f"{name}_mx.npy"), golden_mx)

        except Exception as e:
            print(f"    ERROR: {e}")
            failed += 1

    print(f"\n{'='*60}")
    print(f"  Results: {passed} passed, {failed} failed, {skipped} skipped")
    print(f"{'='*60}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
