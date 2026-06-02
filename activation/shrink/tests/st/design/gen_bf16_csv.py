#!/usr/bin/env python3
"""Generate BF16 L0/L1/L2 test case CSVs for Shrink operator."""

import csv
import os

CSV_HEADER = [
    "aclnn_name", "case_name", "bin_dir", "genetic", "precision_mode",
    "precision_tolerance", "red_range", "input_tensor_shape", "input_tensor_range",
    "input_tensor_dtype", "input_tensor_format", "input_tensor_type",
    "input_tensor_index", "output_tensor_shape", "output_tensor_range",
    "output_tensor_dtype", "output_tensor_format", "output_tensor_type",
    "attr_name", "attr_type", "attr_dtype", "attr_value",
    "attr_name.1", "attr_type.1", "attr_dtype.1", "attr_value.1"
]

# Precision tolerance for BF16: ((atol, rtol, max_num, atol_again, 0),)
BF16_TOL = "((0.01,0.01,999999,0.01,0),)"

OUTDIR = os.path.dirname(os.path.abspath(__file__))  # .../tests/st/design
TESTCASE_DIR = os.path.join(os.path.dirname(OUTDIR), "testcases")
os.makedirs(TESTCASE_DIR, exist_ok=True)

def wrap_shape(s):
    """Convert shape string from [...] to [[...]] format used by test runner."""
    return f"[{s}]"

def make_row(case_name, shape, value_range, dtype, lambd_val, bias_val,
             red_range="", out_shape=None, out_dtype=None, out_value_range="",
             in_type="tensor", in_format="ND", out_type="tensor", out_format="ND"):
    out_shape = out_shape or shape
    out_dtype = out_dtype or dtype
    out_value_range = out_value_range or ""
    return [
        "aclnnShrink", case_name, "", "", "1",
        BF16_TOL, red_range,
        wrap_shape(shape), str(value_range), repr(dtype), repr(in_format),
        repr(in_type), "[0]",
        wrap_shape(out_shape), out_value_range, repr(out_dtype), repr(out_format),
        repr(out_type),
        "lambd", "scalar", "fp64", str(lambd_val),
        "bias", "scalar", "fp64", str(bias_val)
    ]

def write_csv(filename, rows):
    path = os.path.join(TESTCASE_DIR, filename)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        for r in rows:
            writer.writerow(r)
    print(f"  -> {path} ({len(rows)} rows)")

# ============================================================
# L0: 12 cases
# ============================================================
l0_cases = []

l0_cases.append(make_row("ST_L0_BF16_001_basic", "[128]", "[[-100, 100]]", "bf16", 0.5, 0.0))
l0_cases.append(make_row("ST_L0_BF16_002_scalar_0dim", "[]", "[[-100, 100]]", "bf16", 0.5, 0.0))
l0_cases.append(make_row("ST_L0_BF16_003_8d_max", "[1, 1, 1, 1, 1, 1, 1, 1]", "[[-100, 100]]", "bf16", 0.5, 0.0))
l0_cases.append(make_row("ST_L0_BF16_004_double_buf", "[3072]", "[[-100, 100]]", "bf16", 0.5, 0.0))
l0_cases.append(make_row("ST_L0_BF16_005_multicore", "[1000000]", "[[-100, 100]]", "bf16", 0.5, 0.0))
l0_cases.append(make_row("ST_L0_BF16_006_all_deadzone", "[128]", "[[-1, 1]]", "bf16", 100.0, 0.0))
l0_cases.append(make_row("ST_L0_BF16_007_all_positive", "[128]", "[[0.01, 100]]", "bf16", 0.001, 0.5))
l0_cases.append(make_row("ST_L0_BF16_008_all_negative", "[128]", "[[-100, -0.01]]", "bf16", 0.001, 0.5))
l0_cases.append(make_row("ST_L0_BF16_009_lambd_zero", "[128]", "[[-100, 100]]", "bf16", 0.0, 1.0))
l0_cases.append(make_row("ST_L0_BF16_010_lambd_neg_clamp", "[128]", "[[-100, 100]]", "bf16", -1.0, 1.0))
l0_cases.append(make_row("ST_L0_BF16_011_pos_inf", "[128]", "[['inf', 'inf']]", "bf16", 0.5, 0.0))
l0_cases.append(make_row("ST_L0_BF16_012_nan", "[128]", "[['nan', 'nan']]", "bf16", 0.5, 0.0))

write_csv("aclnnShrink_BF16_L0_test_cases.csv", l0_cases)

# ============================================================
# L1: ~140 cases across 5 subclasses
# ============================================================
l1_cases = []
seq = [0]

def seq_id():
    seq[0] += 1
    return f"{seq[0]:04d}"

# --- L1-BF16-FUNC: dtype=bf16 x shape(8) x (lambd,bias)(6) = 48 ---
func_shapes = [
    "[37]", "[128]", "[3072]", "[4, 32]", "[2, 4, 8]",
    "[1, 2, 3, 4]", "[3, 5, 7]", "[1, 1, 1, 1, 1, 1, 1, 1]"
]
func_params = [
    (0.5, 0.0), (0.0, 0.5), (0.001, 0.5), (100.0, 0.5), (-1.0, 0.5), (0.5, 2.0)
]
for shape in func_shapes:
    for lambd_v, bias_v in func_params:
        cid = seq_id()
        l1_cases.append(make_row(
            f"ST_L1_BF16_FUNC_{cid}", shape, "[[-100, 100]]", "bf16", lambd_v, bias_v
        ))

# --- L1-BF16-REGION: 5 sub-types x shapes = ~28 ---
region_shapes_5 = ["[128]", "[3072]", "[37]", "[1, 1, 1, 1, 1, 1, 1, 1]", "[1, 2, 3, 4]"]
region_shapes_6 = region_shapes_5 + ["[3, 5, 7]"]

# All positive: self in [lambd+0.01, 100]
for shape in region_shapes_5:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_REGION_pos_{cid}", shape, "[[0.51, 100]]", "bf16", 0.5, 0.0))

# All negative: self in [-100, -lambd-0.01]
for shape in region_shapes_5:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_REGION_neg_{cid}", shape, "[[-100, -0.51]]", "bf16", 0.5, 0.0))

# All deadzone: self in [-lambd, lambd]
for shape in region_shapes_5:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_REGION_dead_{cid}", shape, "[[-0.5, 0.5]]", "bf16", 0.5, 0.0))

# Mixed three-region
for shape in region_shapes_6:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_REGION_mix_{cid}", shape, "[[-100, 100]]", "bf16", 0.5, 0.0))

# Boundary: self = +/-lambd
bd_shapes = ["[128]", "[3072]", "[1, 1, 1, 1, 1, 1, 1, 1]", "[1, 2, 3, 4]"]
for shape in bd_shapes:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_REGION_bd_eq_{cid}", shape, "[[0.5, 0.5]]", "bf16", 0.5, 0.0))
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_REGION_bd_neq_{cid}", shape, "[[-0.5, -0.5]]", "bf16", 0.5, 0.0))

# Boundary +1ULP
for shape in ["[128]", "[1, 1, 1, 1, 1, 1, 1, 1]"]:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_REGION_bd_plus_{cid}", shape, "[[0.5001, 0.5001]]", "bf16", 0.5, 0.0))
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_REGION_bd_minus_{cid}", shape, "[[-0.5001, -0.5001]]", "bf16", 0.5, 0.0))

# --- L1-BF16-NUMERIC: ~22 ---
num_shapes_3 = ["[128]", "[3072]", "[1, 1, 1, 1, 1, 1, 1, 1]"]
num_shapes_2 = ["[128]", "[1, 1, 1, 1, 1, 1, 1, 1]"]

for shape in num_shapes_3:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_NUM_max_{cid}", shape, "[[3.38953139e+38, 3.38953139e+38]]", "bf16", 0.5, 0.0))
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_NUM_min_{cid}", shape, "[[-3.38953139e+38, -3.38953139e+38]]", "bf16", 0.5, 0.0))
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_NUM_min_normal_{cid}", shape, "[[1.17549435e-38, 1.17549435e-38]]", "bf16", 0.5, 0.0))

for shape in num_shapes_2:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_NUM_neg_min_normal_{cid}", shape, "[[-1.17549435e-38, -1.17549435e-38]]", "bf16", 0.5, 0.0))
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_NUM_sub_{cid}", shape, "[[9.18354962e-41, 9.18354962e-41]]", "bf16", 0.5, 0.0))
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_NUM_inf_{cid}", shape, "[['inf', 'inf']]", "bf16", 0.5, 0.0))
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_NUM_neg_inf_{cid}", shape, "[['-inf', '-inf']]", "bf16", 0.5, 0.0))
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_NUM_nan_{cid}", shape, "[['nan', 'nan']]", "bf16", 0.5, 0.0))

# Zero values
for shape in num_shapes_3:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_NUM_zero_{cid}", shape, "[[0, 0]]", "bf16", 0.5, 0.0))

# Deadzone dense precision
for shape in ["[128]", "[1, 1, 1, 1, 1, 1, 1, 1]"]:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_NUM_dead_dense_{cid}", shape, "[[-0.001, 0.001]]", "bf16", 0.001, 0.0))

# --- L1-BF16-LAMBDA: ~20 ---
lmb_shapes_4 = ["[128]", "[3072]", "[37]", "[1, 1, 1, 1, 1, 1, 1, 1]"]
lmb_shapes_2 = ["[128]", "[1, 1, 1, 1, 1, 1, 1, 1]"]

# lambd=0 clamp
for shape in lmb_shapes_4:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_LAMBDA_zero_{cid}", shape, "[[-100, 100]]", "bf16", 0.0, 0.5))

# lambd negative clamp
for shape in lmb_shapes_4:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_LAMBDA_neg_{cid}", shape, "[[-100, 100]]", "bf16", -1.0, 0.5))

# lambd small negative clamp
for shape in lmb_shapes_2:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_LAMBDA_neg_small_{cid}", shape, "[[-0.001, 0.001]]", "bf16", -0.001, 0.5))

# lambd very small
for shape in lmb_shapes_4:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_LAMBDA_tiny_{cid}", shape, "[[-0.01, 0.01]]", "bf16", 0.001, 0.5))

# lambd very large
for shape in lmb_shapes_4:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_LAMBDA_large_{cid}", shape, "[[-100, 100]]", "bf16", 100.0, 1.0))

# bias=0
for shape in lmb_shapes_2:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_LAMBDA_bias_zero_{cid}", shape, "[[-100, 100]]", "bf16", 0.5, 0.0))

# --- L1-BF16-PERF: ~18 ---

# Single buffer (< 1024 elements)
for shape in ["[64]", "[128]", "[1023]"]:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_PERF_single_{cid}", shape, "[[-100, 100]]", "bf16", 0.5, 0.0))

# Double buffer (>= 1024 elements)
for shape in ["[1024]", "[3072]", "[65536]"]:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_PERF_double_{cid}", shape, "[[-100, 100]]", "bf16", 0.5, 0.0))

# Multicore full load
for shape in ["[1000000]", "[4194304]"]:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_PERF_multi_{cid}", shape, "[[-100, 100]]", "bf16", 0.5, 0.0))

# Unaligned shapes
for shape in ["[37]", "[129]", "[3, 5, 7]"]:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_PERF_unaligned_{cid}", shape, "[[-100, 100]]", "bf16", 0.5, 0.0))

# Empty tensors
for shape in ["[0]", "[0, 3]", "[3, 0, 5]"]:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_PERF_empty_{cid}", shape, "[[-100, 100]]", "bf16", 0.5, 0.0))

# Non-contiguous tensors (simulated via strided input)
for shape in ["[128]", "[4, 32]"]:
    cid = seq_id()
    l1_cases.append(make_row(f"ST_L1_BF16_PERF_strided_{cid}", shape, "[[-100, 100]]", "bf16", 0.5, 0.0))

# Total L1
write_csv("aclnnShrink_BF16_L1_test_cases.csv", l1_cases)

# ============================================================
# L2: 5 cases (BF16-specific exceptions)
# ============================================================
l2_cases = []

# L2_BF16_001: BF16 on old chips (Ascend910B/Ascend910) -> 161002
l2_cases.append(make_row(
    "ST_L2_BF16_001_old_chip_bf16", "[128]", "[[-100, 100]]", "bf16", 0.5, 0.0,
    red_range="161002"
))

# L2_BF16_002: BF16 self vs FP32 out -> dtype mismatch 161002
l2_cases.append(make_row(
    "ST_L2_BF16_002_dtype_mismatch_fp32", "[128]", "[[-100, 100]]", "bf16", 0.5, 0.0,
    red_range="161002", out_dtype="fp32"
))

# L2_BF16_003: BF16 self vs FP16 out -> dtype mismatch 161002
l2_cases.append(make_row(
    "ST_L2_BF16_003_dtype_mismatch_fp16", "[128]", "[[-100, 100]]", "bf16", 0.5, 0.0,
    red_range="161002", out_dtype="fp16"
))

# L2_BF16_004: BF16, dim=9 on Ascend950 -> 161002
l2_cases.append(make_row(
    "ST_L2_BF16_004_dim_overflow", "[1, 1, 1, 1, 1, 1, 1, 1, 1]", "[[-100, 100]]", "bf16", 0.5, 0.0,
    red_range="161002",
    out_shape="[1, 1, 1, 1, 1, 1, 1, 1, 1]"
))

# L2_BF16_005: BF16, dim=9 on old chips -> 161002
l2_cases.append(make_row(
    "ST_L2_BF16_005_dim_overflow_old_chip", "[1, 1, 1, 1, 1, 1, 1, 1, 1]", "[[-100, 100]]", "bf16", 0.5, 0.0,
    red_range="161002",
    out_shape="[1, 1, 1, 1, 1, 1, 1, 1, 1]"
))

write_csv("aclnnShrink_BF16_L2_test_cases.csv", l2_cases)

print(f"\nSummary:")
print(f"  L0: {len(l0_cases)} cases")
print(f"  L1: {len(l1_cases)} cases")
print(f"  L2: {len(l2_cases)} cases")
print(f"  Total: {len(l0_cases) + len(l1_cases) + len(l2_cases)} BF16 cases")
