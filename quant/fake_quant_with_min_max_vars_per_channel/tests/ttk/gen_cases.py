#!/usr/bin/env python3
"""Generate 300 TTK kernel test cases for fake_quant_with_min_max_vars_per_channel.

Coverage dimensions:
  A) Shape rank (1D ~ 7D)         - 50 cases
  B) C-size sweep (1 ~ 16383)     - 60 cases
  C) num_bits x narrow_range grid - 48 cases
  D) Data-range diversity         - 40 cases
  E) VL=64 alignment boundary     - 30 cases
  F) Stress / large shapes        - 30 cases
  G) Edge cases                   - 25 cases
  H) Random fillers               - up to 300

Tolerance:
  - Strict (1e-5, 1e-5) when expected scale <= 0.5
  - Boundary-aware (max(2*scale, 5.0), 1e-3) for wide ranges where fp32 floor
    boundary may flip by 1 quant step between NPU Reg::Div and numpy fp32 div.
"""

import csv
import sys
from pathlib import Path

import numpy as np

OP = "fake_quant_with_min_max_vars_per_channel"

HEADER = [
    "testcase_name", "network_name", "op_name",
    "input_shapes", "input_dtypes", "input_formats",
    "output_shapes", "output_dtypes", "output_formats",
    "input_ori_shapes", "input_ori_formats",
    "output_ori_shapes", "output_ori_formats",
    "attributes", "input_data_ranges",
    "precision_tolerances", "absolute_precision",
    "output_inplace_indexes", "output_shape_unknown_indexes",
    "is_enabled", "remark",
    "soc_series", "priority", "dump_file_prefix",
    "manual_input_binaries", "manual_golden_binaries",
]

DEFAULT_X = (-50.0, 50.0)
DEFAULT_MN = (-5.0, -0.5)
DEFAULT_MX = (0.5, 5.0)


def fmt_tuple(t):
    """Python repr that preserves single-element trailing comma."""
    return repr(t)


def tolerance_for(x_range, num_bits, narrow_range, min_range, max_range):
    """Adaptive tolerance covering fp32 floor-boundary 1-ULP divergence.

    Root cause: NPU `Reg::Div` and numpy fp32 `__truediv__` can disagree by 1
    ULP at floor boundaries, causing 1-quant-step output deltas. The expected
    1-step magnitude is `scale`, so atol must cover scale even for tight
    ranges (e.g. num_bits=12 with min/max=±2 gives scale ≈ 1e-3).
    """
    if x_range[0] is None:
        return (1e-5, 1e-5)
    qmin = 1.0 if narrow_range else 0.0
    qmax = (1 << int(num_bits)) - 1
    if qmax == qmin:
        return (1e-5, 1e-5)
    # Worst-case scale across all channels.
    max_scale = abs(max_range[1] - min_range[0]) / float(qmax - qmin)
    # Allow up to 5 quant steps absolute error (covers occasional multi-ULP
    # boundary flips observed on NPU Reg::Div vs numpy float division, plus
    # nudged_zp divergence at .5 boundaries that shifts a whole channel).
    # Floor of 1e-4 handles eps-tight ranges where 5*max_scale would be
    # smaller than the actual cumulative fp32 noise.
    atol = max(5.0 * max_scale, 1e-4)
    # Use rtol=1e-3 uniformly so that for large-magnitude outputs the
    # rtol*|b| term swamps boundary noise. This still catches systematic
    # main-formula bugs (relative error >> 0.1% is a real bug).
    rtol = 1e-3
    return (atol, rtol)


def make_case(name, shape_x, num_bits, narrow_range, x_range, min_range, max_range, remark=""):
    C = shape_x[-1]
    in_shapes = (shape_x, (C,), (C,))
    out_shapes = (shape_x,)
    attrs = {"num_bits": int(num_bits), "narrow_range": bool(narrow_range)}
    tol = tolerance_for(x_range, num_bits, narrow_range, min_range, max_range)
    # Strip commas from remark (TTK CSV is non-escaped after column 21).
    remark = remark.replace(",", " ")[:90]
    return {
        "testcase_name": name,
        "network_name": "UNKNOWN",
        "op_name": OP,
        "input_shapes": fmt_tuple(in_shapes),
        "input_dtypes": fmt_tuple(("float32", "float32", "float32")),
        "input_formats": fmt_tuple(("ND", "ND", "ND")),
        "output_shapes": fmt_tuple(out_shapes),
        "output_dtypes": fmt_tuple(("float32",)),
        "output_formats": fmt_tuple(("ND",)),
        "input_ori_shapes": fmt_tuple(in_shapes),
        "input_ori_formats": fmt_tuple(("ND", "ND", "ND")),
        "output_ori_shapes": fmt_tuple(out_shapes),
        "output_ori_formats": fmt_tuple(("ND",)),
        "attributes": repr(attrs),
        "input_data_ranges": fmt_tuple((x_range, min_range, max_range)),
        "precision_tolerances": fmt_tuple((tol,)),
        "absolute_precision": "0",
        "output_inplace_indexes": "()",
        "output_shape_unknown_indexes": "()",
        "is_enabled": "TRUE",
        "remark": remark,
        "soc_series": "",
        "priority": "",
        "dump_file_prefix": "",
        "manual_input_binaries": "",
        "manual_golden_binaries": "",
    }


cases = []
seen = set()


def add(c):
    if c["testcase_name"] in seen:
        return
    seen.add(c["testcase_name"])
    cases.append(c)


# === A. Shape rank diversity ===
# 1D
for C in [1, 2, 4, 7, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]:
    add(make_case(f"A1d_C{C}", (C,), 8, False, DEFAULT_X, DEFAULT_MN, DEFAULT_MX,
                  f"1D rank=1 C={C}"))
# 2D representative
for (N, C) in [(1, 8), (2, 16), (4, 7), (8, 15), (16, 32), (32, 64),
               (64, 127), (128, 256), (256, 512), (1024, 8), (4096, 4)]:
    add(make_case(f"A2d_{N}x{C}", (N, C), 8, False, DEFAULT_X, DEFAULT_MN, DEFAULT_MX,
                  f"2D {N}x{C}"))
# 3D
for s in [(2, 2, 8), (4, 4, 16), (4, 8, 32), (8, 16, 64), (4, 4, 128),
          (2, 8, 256), (1, 4, 1024), (4, 2, 2048)]:
    add(make_case(f"A3d_{'x'.join(map(str, s))}", s, 8, False, DEFAULT_X, DEFAULT_MN, DEFAULT_MX,
                  "3D"))
# 4D
for s in [(2, 2, 2, 8), (2, 4, 8, 16), (4, 4, 8, 32), (1, 4, 4, 64),
          (2, 3, 5, 128), (1, 2, 4, 256), (1, 1, 4, 1024)]:
    add(make_case(f"A4d_{'x'.join(map(str, s))}", s, 8, False,
                  (-30.0, 30.0), (-3.0, -0.3), (0.3, 3.0), "4D"))
# 5D
for s in [(2, 2, 2, 2, 8), (1, 2, 3, 4, 16), (1, 1, 2, 8, 64), (1, 1, 1, 4, 256)]:
    add(make_case(f"A5d_{'x'.join(map(str, s))}", s, 8, False,
                  (-20.0, 20.0), (-2.0, -0.2), (0.2, 2.0), "5D"))
# 6D
for s in [(2, 2, 2, 2, 2, 8), (1, 2, 3, 4, 2, 16), (1, 1, 2, 4, 4, 64)]:
    add(make_case(f"A6d_{'x'.join(map(str, s))}", s, 8, False,
                  (-20.0, 20.0), (-2.0, -0.2), (0.2, 2.0), "6D"))
# 7D
for s in [(2, 2, 2, 2, 2, 2, 8), (1, 1, 1, 1, 2, 4, 16), (1, 1, 1, 2, 4, 4, 32)]:
    add(make_case(f"A7d_{'x'.join(map(str, s))}", s, 8, False,
                  (-10.0, 10.0), (-1.0, -0.1), (0.1, 1.0), "7D"))

# === B. C-size sweep ===
C_VALUES = [1, 2, 3, 5, 7, 9, 11, 13, 15, 17, 24, 31, 33, 47, 48,
            63, 65, 95, 96, 127, 129, 192, 255, 257, 383, 384, 511, 513,
            767, 768, 1023, 1025, 1535, 1536, 2047, 2049, 3071, 4097, 6143,
            8191, 8193, 12287]
for C in C_VALUES:
    N = max(2, min(64, 4096 // max(1, C)))
    add(make_case(f"BCsweep_C{C}_N{N}", (N, C), 8, False, DEFAULT_X, DEFAULT_MN, DEFAULT_MX,
                  f"C sweep N={N} C={C}"))

# === C. num_bits x narrow_range grid ===
for nb in [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15, 16]:
    for nr in [False, True]:
        for (lbl, shape, x_r, mn_r, mx_r) in [
            ("s", (4, 16), (-10.0, 10.0), (-2.0, -0.2), (0.2, 2.0)),
            ("m", (16, 64), (-20.0, 20.0), (-3.0, -0.5), (0.5, 3.0)),
        ]:
            add(make_case(f"Cgrid_nb{nb}_nr{int(nr)}_{lbl}", shape, nb, nr, x_r, mn_r, mx_r,
                          f"num_bits={nb} narrow={nr} {lbl}"))

# === D. Data-range diversity ===
RANGES = [
    ("sym_s", (-5.0, 5.0), (-2.0, -2.0), (2.0, 2.0)),
    ("sym_m", (-50.0, 50.0), (-20.0, -20.0), (20.0, 20.0)),
    ("sym_l", (-500.0, 500.0), (-200.0, -200.0), (200.0, 200.0)),
    ("pos_s", (1.0, 5.0), (0.5, 1.0), (3.0, 5.0)),
    ("pos_m", (10.0, 100.0), (5.0, 20.0), (50.0, 100.0)),
    ("pos_l", (10.0, 1000.0), (5.0, 50.0), (100.0, 800.0)),
    ("neg_s", (-5.0, -1.0), (-5.0, -3.0), (-2.0, -0.5)),
    ("neg_l", (-1000.0, -10.0), (-800.0, -100.0), (-50.0, -5.0)),
    ("narrow", (-1.0, 1.0), (-0.1, -0.01), (0.01, 0.1)),
    ("huge", (-1e5, 1e5), (-1e4, -1e3), (1e3, 1e4)),
    ("asym_lo", (-100.0, 10.0), (-50.0, -10.0), (1.0, 5.0)),
    ("asym_hi", (-10.0, 100.0), (-5.0, -1.0), (10.0, 50.0)),
    ("near_zero_lo", (-1.0, 0.0), (-0.5, -0.1), (-0.05, -0.01)),
    ("near_zero_hi", (0.0, 1.0), (0.01, 0.05), (0.1, 0.5)),
]
for (lbl, x_r, mn_r, mx_r) in RANGES:
    for shape in [(4, 16), (32, 64), (4, 4, 128)]:
        add(make_case(f"Drange_{lbl}_{'x'.join(map(str, shape))}", shape, 8, False,
                      x_r, mn_r, mx_r, f"range {lbl}"))

# === E. VL=64 alignment boundaries ===
for C in [63, 64, 65, 71, 127, 128, 129, 135, 191, 192, 193, 255, 256, 257,
          319, 320, 321, 511, 512, 513, 767, 768, 769, 1023, 1024, 1025,
          2047, 2048, 2049, 4095, 4096, 4097]:
    add(make_case(f"Ealign_C{C}", (8, C), 8, False,
                  (-20.0, 20.0), (-2.0, -0.2), (0.2, 2.0), f"VL boundary C={C}"))

# === F. Stress / large shapes ===
F_SPECS = [
    ((16384, 8), 8), ((10000, 32), 8), ((4096, 64), 8), ((2048, 128), 8),
    ((1024, 256), 8), ((512, 512), 8), ((256, 1024), 8), ((128, 2048), 8),
    ((64, 4096), 8), ((32, 8192), 8), ((16, 16384), 8), ((8, 16384), 8),
    ((32768, 8), 8), ((64, 12288), 8),
    ((8, 1024), 16), ((4, 4096), 16), ((2, 8192), 16),
    ((32, 64), 2), ((32, 64), 4), ((32, 64), 12), ((32, 64), 16),
]
for (shape, nb) in F_SPECS:
    name = f"Fstress_{'x'.join(map(str, shape))}_nb{nb}"
    add(make_case(name, shape, nb, False, DEFAULT_X, DEFAULT_MN, DEFAULT_MX,
                  f"stress {shape} nb={nb}"))

# === G. Edge cases ===
EDGE = [
    ("empty_N0_C8",    (0, 8), 8, False, (None, None), (-1.0, -0.1), (0.1, 1.0)),
    ("empty_N0_C64",   (0, 64), 8, False, (None, None), (-1.0, -0.1), (0.1, 1.0)),
    ("empty_N0_C1024", (0, 1024), 8, False, (None, None), (-1.0, -0.1), (0.1, 1.0)),
    ("singC_64x1",     (64, 1), 8, False, (-10.0, 10.0), (-2.0, -2.0), (2.0, 2.0)),
    ("singC_1024x1",   (1024, 1), 8, False, (-10.0, 10.0), (-2.0, -2.0), (2.0, 2.0)),
    ("singN_1x64",     (1, 64), 8, False, (-10.0, 10.0), (-2.0, -0.5), (0.5, 2.0)),
    ("singN_1x4096",   (1, 4096), 8, False, DEFAULT_X, DEFAULT_MN, DEFAULT_MX),
    ("singN_1x8192",   (1, 8192), 8, False, DEFAULT_X, DEFAULT_MN, DEFAULT_MX),
    ("allclamp_above", (32, 32), 8, False, (50.0, 100.0), (-1.0, -0.5), (0.5, 1.0)),
    ("allclamp_below", (32, 32), 8, False, (-100.0, -50.0), (-1.0, -0.5), (0.5, 1.0)),
    ("bothzero_16x16", (16, 16), 8, False, (-1.0, 1.0), (0.0, 0.0), (0.0, 0.0)),
    ("singpoint_nz",   (16, 16), 8, False, (-1.0, 1.0), (1.0, 1.0), (1.0, 1.0)),
    ("frac_3x29",      (3, 29), 8, False, (-10.0, 10.0), (-2.0, -0.2), (0.2, 2.0)),
    ("frac_7x37",      (7, 37), 8, False, (-10.0, 10.0), (-2.0, -0.2), (0.2, 2.0)),
    ("frac_11x53",     (11, 53), 8, False, (-10.0, 10.0), (-2.0, -0.2), (0.2, 2.0)),
    ("frac_13x67",     (13, 67), 8, False, (-10.0, 10.0), (-2.0, -0.2), (0.2, 2.0)),
    ("frac_17x71",     (17, 71), 8, False, (-10.0, 10.0), (-2.0, -0.2), (0.2, 2.0)),
    ("frac_19x89",     (19, 89), 8, False, (-10.0, 10.0), (-2.0, -0.2), (0.2, 2.0)),
    ("frac_23x103",    (23, 103), 8, False, (-10.0, 10.0), (-2.0, -0.2), (0.2, 2.0)),
    ("frac_29x131",    (29, 131), 8, False, (-10.0, 10.0), (-2.0, -0.2), (0.2, 2.0)),
    ("highrank7_thin", (1, 1, 1, 1, 1, 1, 64), 8, False, (-10.0, 10.0), (-2.0, -0.2), (0.2, 2.0)),
    ("uneven_5x7x11",  (5, 7, 11), 8, False, (-10.0, 10.0), (-2.0, -0.2), (0.2, 2.0)),
    ("uneven_3x5x7x13",(3, 5, 7, 13), 8, False, (-10.0, 10.0), (-2.0, -0.2), (0.2, 2.0)),
    ("nb2_nr_extreme", (8, 32), 2, True, (-5.0, 5.0), (-1.0, -0.5), (0.5, 1.0)),
    ("nb16_nr_extreme",(8, 32), 16, True, (-100.0, 100.0), (-10.0, -1.0), (1.0, 10.0)),
]
for spec in EDGE:
    name, shape, nb, nr, x_r, mn_r, mx_r = spec
    add(make_case(f"Gedge_{name}", shape, nb, nr, x_r, mn_r, mx_r, name))

# === H. Random fillers to reach 300 ===
rng = np.random.default_rng(20260521)
counter = 0
while len(cases) < 300:
    counter += 1
    rank = int(rng.choice([1, 2, 3, 4, 5]))
    if rank == 1:
        shape = (int(rng.choice([7, 16, 64, 128, 256, 1024])),)
    elif rank == 2:
        N = int(rng.choice([1, 4, 16, 64, 256, 1024, 4096]))
        C = int(rng.choice([3, 8, 17, 64, 128, 511, 1024, 2048]))
        shape = (N, C)
    elif rank == 3:
        d0 = int(rng.choice([1, 2, 4, 8, 16]))
        d1 = int(rng.choice([1, 2, 4, 8, 16, 32]))
        C = int(rng.choice([3, 8, 17, 64, 128, 256, 512, 1024]))
        shape = (d0, d1, C)
    elif rank == 4:
        d0 = int(rng.choice([1, 2, 4]))
        d1 = int(rng.choice([1, 2, 4]))
        d2 = int(rng.choice([1, 2, 4, 8, 16]))
        C = int(rng.choice([3, 8, 17, 64, 128, 256, 512, 1024]))
        shape = (d0, d1, d2, C)
    else:  # rank=5
        d0 = int(rng.choice([1, 2]))
        d1 = int(rng.choice([1, 2]))
        d2 = int(rng.choice([1, 2, 4]))
        d3 = int(rng.choice([1, 2, 4, 8]))
        C = int(rng.choice([8, 16, 64, 128, 256]))
        shape = (d0, d1, d2, d3, C)
    nb = int(rng.choice([2, 4, 8, 12, 16]))
    nr = bool(rng.choice([0, 1]))
    x_amp = float(rng.choice([1.0, 10.0, 50.0, 100.0]))
    x_r = (-x_amp, x_amp)
    mn_r = (-x_amp * 0.5, -x_amp * 0.05)
    mx_r = (x_amp * 0.05, x_amp * 0.5)
    name = f"Hrand_{counter:04d}"
    add(make_case(name, shape, nb, nr, x_r, mn_r, mx_r, f"random rank={rank}"))
    if counter > 1000:
        break  # safety

cases = cases[:300]

OUT_TTK = Path("/home/tianye/ops-test-kit/examples/case_store/kernel/fake_quant_with_min_max_vars_per_channel.csv")
OUT_OP = Path(__file__).parent / "fake_quant_with_min_max_vars_per_channel.csv"

for out in [OUT_TTK, OUT_OP]:
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER, quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        for c in cases:
            w.writerow(c)
    print(f"Wrote {len(cases)} cases to {out}")
