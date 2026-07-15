#!/usr/bin/env python3
"""
Generate whitebox test cases for smooth_l1_loss_grad_v2 operator.

Output: V1 CSV format compatible with opstest/tbetoolkits.
Reference format: opstest/vector_st/david/three_group/smooth_l1_loss_grad_v2.csv

Usage:
    python3 generate_whitebox_csv.py
"""

import ast
import csv
import math
import os
import random
import sys

# ── Configuration ──────────────────────────────────────────────────────────

OP_TYPE = "smooth_l1_loss_grad_v2"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_CSV = os.path.join(SCRIPT_DIR, "smooth_l1_loss_grad_v2_whitebox.csv")
NUM_CASES = 400
MAX_OUTPUT_ELEMENTS = 15_000_000
SEED = 42

# dtype → probability
DTYPE_PROBS = [
    ("float32", 0.4),
    ("float16", 0.3),
    ("bfloat16", 0.3),
]

# reduction → probability
REDUCTION_PROBS = [
    ("none", 0.4),
    ("sum", 0.3),
    ("mean", 0.3),
]

# sigma scenarios
SIGMA_SMALL_PROB = 0.3   # sigma ∈ (0, 1e-6)
# sigma ∈ (1e-5, 5) for the remaining 0.7

# dout scalar probability
SCALAR_DOUT_PROB = 0.4

# Per-dtype precision
PRECISION = {
    "float32":  {"absolute_precision": 0.0001, "precision_tolerances": "((0.0001, 0.0001),)"},
    "float16":  {"absolute_precision": 0.001,  "precision_tolerances": "((0.001, 0.001),)"},
    "bfloat16": {"absolute_precision": 0.005,  "precision_tolerances": "((0.005, 0.005),)"},
}

# Data ranges for float32 / bfloat16
FLOAT32_RANGES = [
    (-1.1755e-38, 1.1755e-38),
    (-1.0, 1.0),
    (-10.0, 10.0),
    (-4096.0, 4096.0),
    (-16777216.0, 16777216.0),
    (-3.4028234e+38, 3.4028234e+38),
    (float("-inf"), float("inf"), float("nan"), -0.0),  # special: + nan, -0
]
FLOAT32_RANGE_WEIGHTS = [0.1, 0.2, 0.2, 0.2, 0.1, 0.1, 0.1]

# Data ranges for float16
FLOAT16_RANGES = [
    (-6.10352e-05, 6.10352e-05),
    (-1.0, 1.0),
    (-10.0, 10.0),
    (-512.0, 512.0),
    (-8192.0, 8192.0),
    (-65504.0, 65504.0),
    (float("-inf"), float("inf"), float("nan"), -0.0),  # special: + nan, -0
]
FLOAT16_RANGE_WEIGHTS = [0.1, 0.2, 0.2, 0.2, 0.1, 0.1, 0.1]

# CSV columns (exact order from reference)
CSV_COLUMNS = [
    "testcase_name", "op_name",
    "dyn_inputs", "stc_inputs", "dyn_ori_inputs", "stc_ori_inputs",
    "dyn_outputs", "dyn_ori_outputs", "stc_outputs", "stc_ori_outputs",
    "dyn_input_dtypes", "stc_input_dtypes", "output_dtypes",
    "dyn_input_ranges", "dyn_output_ranges",
    "other_compilation_params", "other_runtime_params",
    "dyn_input_formats", "dyn_input_ori_formats",
    "output_formats", "output_ori_formats",
    "stc_input_formats", "stc_input_ori_formats",
    "stc_op_name", "const_input_indexes",
    "stc_input_as_list_distribution", "dyn_input_as_list_distribution",
    "input_data_ranges", "shape_check",
    "absolute_precision",
    "dump_input_data_name", "dump_output_data_name",
    "precision_tolerances", "strict_precision_mode",
    "is_enabled",
    "output_inplace_indexes", "output_shape_unknown_indexes",
    "manual_input_data_binaries", "manual_output_data_binaries",
    "manual_dyn_build_config", "manual_stc_build_config",
    "soc_series",
]


# ── Helpers ────────────────────────────────────────────────────────────────

def weighted_choice(items):
    """items: list of (value, weight) tuples. Returns a single value."""
    values, weights = zip(*items)
    return random.choices(values, weights=weights, k=1)[0]


def format_py_tuple(elements):
    """Format a list of string elements as a Python tuple literal: (), (x,), (x, y)."""
    if not elements:
        return "()"
    if len(elements) == 1:
        return f"({elements[0]},)"
    return "(" + ", ".join(elements) + ")"


def shape_to_dyn_str(shape):
    """Convert shape tuple to dynamic CSV representation (all -1)."""
    if not shape:  # 0D scalar
        return "()"
    parts = ["-1"] * len(shape)
    if len(parts) == 1:
        return f"({parts[0]},)"
    return "(" + ", ".join(parts) + ")"


def shape_to_stc_str(shape):
    """Convert shape tuple to static concrete CSV representation."""
    if not shape:  # 0D scalar → (1,) in stc
        return "(1,)"
    parts = [str(d) for d in shape]
    if len(parts) == 1:
        return f"({parts[0]},)"
    return "(" + ", ".join(parts) + ")"


def shapes_to_dyn_str(shapes):
    """Format list of shapes as dyn tuple string."""
    return format_py_tuple([shape_to_dyn_str(s) for s in shapes])


def shapes_to_stc_str(shapes):
    """Format list of shapes as stc tuple string."""
    return format_py_tuple([shape_to_stc_str(s) for s in shapes])


def dtypes_to_str(dtype, count):
    """Format dtypes tuple string, e.g. ('float32', 'float32', 'float32')."""
    items = [f"'{dtype}'"] * count
    return format_py_tuple(items)


def formats_to_str(count):
    """Format formats tuple string, e.g. ('ND', 'ND', 'ND')."""
    items = ["'ND'"] * count
    return format_py_tuple(items)


def float_to_str(v):
    """Convert a float to a CSV-safe representation, handling special values."""
    if math.isnan(v):
        return "float('nan')"
    if math.isinf(v):
        if v > 0:
            return "float('inf')"
        else:
            return "float('-inf')"
    # -0.0 handling: regular repr gives '-0.0'
    return repr(v)


def range_to_str(r):
    """Convert a range tuple to CSV representation."""
    return format_py_tuple([float_to_str(v) for v in r])


def input_ranges_to_str(ranges):
    """Convert list of range tuples to CSV input_data_ranges string."""
    return format_py_tuple([range_to_str(r) for r in ranges])


# ── Shape generation (broadcast-compatible) ────────────────────────────────

MIN_OUTPUT_ELEMENTS = 30

SHAPE_POWER = 0.1   # <1 biases toward larger shapes; 1.0 = log-uniform


def _factorize(n):
    """Return list of prime factors of n (e.g. 12 → [2, 2, 3])."""
    factors = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors.append(d)
            n //= d
        d += 1
    if n > 1:
        factors.append(n)
    return factors


def _split_dim(val):
    """Find a divisor d of val, return (d, val//d). Falls back to (1, val) for primes."""
    for d in range(2, int(math.sqrt(val)) + 1):
        if val % d == 0:
            return (d, val // d)
    return (1, val)


def generate_output_shape():
    """
    Generate a random output shape with log-uniform total elements.

    1. Pick total element count via weighted log sampling (favors larger shapes).
    2. Factor-decompose and randomly distribute prime factors across ndim bins.
    3. Split over-sized dims to fill in 1-slots, reducing excessive broadcast dims.
    """
    ndim = random.randint(1, 8)
    u = random.random() ** SHAPE_POWER
    target = int(math.exp(math.log(MIN_OUTPUT_ELEMENTS) + u * (math.log(MAX_OUTPUT_ELEMENTS) - math.log(MIN_OUTPUT_ELEMENTS))))
    target = max(1, min(target, MAX_OUTPUT_ELEMENTS))

    if ndim == 1:
        return (target,), target

    factors = _factorize(target)

    # Pad with 1s when prime factors are fewer than ndim
    while len(factors) < ndim:
        factors.append(1)

    # Randomly assign each prime factor to a dimension bin
    shape = [1] * ndim
    for f in factors:
        shape[random.randint(0, ndim - 1)] *= f

    # Split large dims to fill 1-slots — reduces excessive broadcast dims
    for _ in range(ndim):
        if shape.count(1) == 0:
            break
        max_idx = max(range(ndim), key=lambda i: shape[i])
        if shape[max_idx] <= 1:
            break
        a, b = _split_dim(shape[max_idx])
        if a == 1:  # prime — can't split
            break
        shape[max_idx] = a
        # Put b in a 1-slot
        for j in range(ndim):
            if shape[j] == 1:
                shape[j] = b
                break

    random.shuffle(shape)
    return tuple(shape), target


def generate_input_shapes(output_shape, scalar_dout):
    """
    Generate 3 input shapes that broadcast to output_shape.
    Broadcasting follows numpy/PyTorch right-alignment rules.

    At least one input must have the full output ndim with all actual dim
    values, guaranteeing the broadcast result equals output_shape.
    """
    out_ndim = len(output_shape)
    shapes = []

    # Pick an anchor input that carries the full output dimensionality
    anchor_idx = random.randint(0, 2)
    if scalar_dout and anchor_idx == 2:
        anchor_idx = 0

    for idx in range(3):
        if idx == 2 and scalar_dout:
            shapes.append(())
            continue

        if idx == anchor_idx:
            # Anchor: full ndim, exact output values (no broadcast dims)
            shapes.append(output_shape)
        else:
            # Choose number of dims for this input (1 .. out_ndim)
            inp_ndim = random.randint(1, out_ndim)

            # Right-align with output
            aligned_out = output_shape[out_ndim - inp_ndim:]

            inp_shape = []
            for out_dim in aligned_out:
                if random.random() < 0.35 and out_dim > 1:
                    inp_shape.append(1)  # broadcast
                else:
                    inp_shape.append(out_dim)

            shapes.append(tuple(inp_shape))

    return shapes


# ── Case generation ────────────────────────────────────────────────────────

def generate_case(case_idx):
    """Generate a single test case row dict."""
    random_state = random.getstate()  # not strictly needed, for reproducibility

    # 1. dtype
    dtype = weighted_choice(DTYPE_PROBS)

    # 2. reduction
    reduction = weighted_choice(REDUCTION_PROBS)

    # 3. sigma
    if random.random() < SIGMA_SMALL_PROB:
        sigma = random.uniform(1e-9, 1e-6)  # strictly > 0
        # avoid exactly 0 which would make the case degenerate
        sigma = max(sigma, 1e-10)
    else:
        sigma = random.uniform(1e-5, 5.0)

    # 4. scalar dout
    is_scalar_dout = random.random() < SCALAR_DOUT_PROB

    # 5. shapes
    output_shape, _ = generate_output_shape()
    input_shapes = generate_input_shapes(output_shape, is_scalar_dout)

    # 6. data ranges (per-input, independent random selection)
    if dtype in ("float32", "bfloat16"):
        ranges_pool = FLOAT32_RANGES
        range_weights = FLOAT32_RANGE_WEIGHTS
    else:
        ranges_pool = FLOAT16_RANGES
        range_weights = FLOAT16_RANGE_WEIGHTS

    selected_ranges = [
        weighted_choice(list(zip(ranges_pool, range_weights)))
        for _ in range(3)
    ]

    # 7. precision
    prec = PRECISION[dtype]

    # 8. formats
    input_format_str = formats_to_str(3)
    output_format_str = formats_to_str(1)

    # 9. dtypes
    dtype_str = dtypes_to_str(dtype, 3)
    output_dtype_str = dtypes_to_str(dtype, 1)

    # 10. compilation params
    sigma_str = float_to_str(sigma)
    other_comp = f"{{'sigma': {sigma_str}, 'reduction': '{reduction}'}}"

    # 11. shapes in CSV format
    dyn_inputs_str = shapes_to_dyn_str(input_shapes)
    stc_inputs_str = shapes_to_stc_str(input_shapes)
    dyn_outputs_str = shapes_to_dyn_str([output_shape])
    stc_outputs_str = shapes_to_stc_str([output_shape])

    # 12. input_data_ranges
    input_ranges_str = input_ranges_to_str(selected_ranges)

    # 13. test case name
    name = f"{OP_TYPE}_whitebox_case_{case_idx:03d}"

    return {
        "testcase_name": name,
        "op_name": OP_TYPE,
        "dyn_inputs": dyn_inputs_str,
        "stc_inputs": stc_inputs_str,
        "dyn_ori_inputs": dyn_inputs_str,
        "stc_ori_inputs": stc_inputs_str,
        "dyn_outputs": dyn_outputs_str,
        "dyn_ori_outputs": dyn_outputs_str,
        "stc_outputs": stc_outputs_str,
        "stc_ori_outputs": stc_outputs_str,
        "dyn_input_dtypes": dtype_str,
        "stc_input_dtypes": dtype_str,
        "output_dtypes": output_dtype_str,
        "dyn_input_ranges": "",
        "dyn_output_ranges": "",
        "other_compilation_params": other_comp,
        "other_runtime_params": other_comp,
        "dyn_input_formats": input_format_str,
        "dyn_input_ori_formats": input_format_str,
        "output_formats": output_format_str,
        "output_ori_formats": output_format_str,
        "stc_input_formats": input_format_str,
        "stc_input_ori_formats": input_format_str,
        "stc_op_name": "",
        "const_input_indexes": "()",
        "stc_input_as_list_distribution": "",
        "dyn_input_as_list_distribution": "",
        "input_data_ranges": input_ranges_str,
        "shape_check": "",
        "absolute_precision": prec["absolute_precision"],
        "dump_input_data_name": "",
        "dump_output_data_name": "",
        "precision_tolerances": prec["precision_tolerances"],
        "strict_precision_mode": "",
        "is_enabled": 1,
        "output_inplace_indexes": "",
        "output_shape_unknown_indexes": "",
        "manual_input_data_binaries": "",
        "manual_output_data_binaries": "",
        "manual_dyn_build_config": "",
        "manual_stc_build_config": "",
        "soc_series": "",
    }


# ── Statistics ─────────────────────────────────────────────────────────────

def print_stats(cases):
    """Print distribution statistics for generated cases."""
    n = len(cases)

    dtype_counts = {}
    red_counts = {}
    sigma_small = 0
    scalar_dout = 0
    ndim_counts = {}
    range_counts = {}

    for case in cases:
        # dtype
        dt = case["dyn_input_dtypes"].split("'")[1]
        dtype_counts[dt] = dtype_counts.get(dt, 0) + 1

        # reduction
        oc = case["other_compilation_params"]
        for red in ["none", "sum", "mean"]:
            if f"'{red}'" in oc:
                red_counts[red] = red_counts.get(red, 0) + 1
                break

        # sigma small
        d = ast.literal_eval(oc)
        if d["sigma"] < 1e-6:
            sigma_small += 1

        # scalar dout
        if "()" in case["dyn_inputs"]:
            scalar_dout += 1

        # ndim (from output shape) — parse with ast.literal_eval
        stc_out = case["stc_outputs"]
        parsed = ast.literal_eval(stc_out)
        inner_shape = parsed[0]  # e.g., (128, 256) or (128,)
        ndim = len(inner_shape)
        ndim_counts[ndim] = ndim_counts.get(ndim, 0) + 1

    print(f"=== Statistics for {n} cases ===")
    print(f"\ndtype distribution:")
    for k, v in sorted(dtype_counts.items()):
        print(f"  {k}: {v} ({100*v/n:.1f}%)")

    print(f"\nreduction distribution:")
    for k, v in sorted(red_counts.items()):
        print(f"  {k}: {v} ({100*v/n:.1f}%)")

    print(f"\nsigma scenarios:")
    print(f"  (0, 1e-6): {sigma_small} ({100*sigma_small/n:.1f}%)")

    print(f"\nscalar dout:")
    print(f"  scalar: {scalar_dout} ({100*scalar_dout/n:.1f}%)")
    print(f"  tensor: {n - scalar_dout} ({100*(n-scalar_dout)/n:.1f}%)")

    print(f"\noutput ndim distribution:")
    for k in sorted(ndim_counts):
        v = ndim_counts[k]
        print(f"  {k}D: {v} ({100*v/n:.1f}%)")


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    random.seed(SEED)
    print(f"Generating {NUM_CASES} whitebox test cases...")

    cases = [generate_case(i) for i in range(NUM_CASES)]

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(cases)

    print(f"Done. Output: {OUTPUT_CSV}")
    print_stats(cases)


if __name__ == "__main__":
    main()
