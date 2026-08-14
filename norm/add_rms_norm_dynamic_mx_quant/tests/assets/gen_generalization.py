#!/usr/bin/env python3
"""Generate kernel_cases.csv and aclnn_cases.csv for add_rms_norm_dynamic_mx_quant.

Coverage:
  - x0: present / absent (2)
  - beta: present / absent (2)
  - output_rstd: False / True (2)
  - dst_type: 40(FP4_E2M1), 41(FP4_E1M2), 36(FP8_E4M3FN), 35(FP8_E5M2) (4)
  - scale_alg: 0 for all; 1 for FP8 only
  Total: 24 attribute combos

Tiling-key coverage (8 total):
  FULL_LOAD × FP8 × HAS_X0_FALSE  (small shape, fp8, no x0)
  FULL_LOAD × FP8 × HAS_X0_TRUE   (small shape, fp8, with x0)
  FULL_LOAD × FP4 × HAS_X0_FALSE  (small shape, fp4, no x0)
  FULL_LOAD × FP4 × HAS_X0_TRUE   (small shape, fp4, with x0)
  SPLIT_R  × FP8 × HAS_X0_FALSE   (large shape, fp8, no x0)
  SPLIT_R  × FP8 × HAS_X0_TRUE    (large shape, fp8, with x0)
  SPLIT_R  × FP4 × HAS_X0_FALSE   (large shape, fp4, no x0)
  SPLIT_R  × FP4 × HAS_X0_TRUE    (large shape, fp4, with x0)

Dtype variants:
  - fp16 x + fp16 gamma (primary)
  - bf16 x + bf16 gamma
  - fp16 x + fp32 gamma
"""

import csv
import os
import math

OUTPUT_DIR = os.path.dirname(os.path.realpath(__file__))

MX_BLOCK_SIZE = 32
ALIGN_NUM = 2

DST_TYPE_MAP = {
    40: ("float4_e2m1",   0.0009765625),
    41: ("float4_e1m2",   0.0078125),
    36: ("float8_e4m3fn", 0.125),
    35: ("float8_e5m2",   0.25),
}


def ceil_div(a, b):
    return (a + b - 1) // b


def mxscale_shape(batch_dims, R):
    blocks = ceil_div(R, MX_BLOCK_SIZE)
    last = ceil_div(blocks, ALIGN_NUM)
    return tuple(list(batch_dims) + [last, 2])


def rstd_shape(batch_dims, gamma_dims):
    return tuple(list(batch_dims) + [1] * len(gamma_dims))


def fmt_tuple(t):
    if t is None:
        return "None"
    items = []
    for item in t:
        if item is None:
            items.append("None")
        elif isinstance(item, tuple):
            items.append(fmt_tuple(item))
        elif isinstance(item, str):
            items.append(f"'{item}'")
        elif isinstance(item, bool):
            items.append(str(item))
        elif isinstance(item, float):
            if item == int(item) and abs(item) < 1e15:
                items.append(f"{item}")
            else:
                items.append(repr(item))
        else:
            items.append(str(item))
    if len(items) == 1:
        return "(" + items[0] + ",)"
    return "(" + ",".join(items) + ")"


def fmt_attrs_kernel(attrs):
    parts = []
    for k, v in attrs.items():
        if isinstance(v, str):
            parts.append(f"'{k}':'{v}'")
        elif isinstance(v, bool):
            parts.append(f"'{k}':{str(v)}")
        elif isinstance(v, float):
            parts.append(f"'{k}':{v}")
        else:
            parts.append(f"'{k}':{v}")
    return "{" + ",".join(parts) + "}"


def fmt_attrs_aclnn(attrs):
    camel = {"scale_alg": "scaleAlg", "round_mode": "roundMode",
             "dst_type": "dstType", "output_rstd": "outputRstd"}
    parts = []
    for k, v in attrs.items():
        ck = camel.get(k, k)
        if isinstance(v, str):
            parts.append(f"'{ck}':'{v}'")
        elif isinstance(v, bool):
            parts.append(f"'{ck}':{str(v)}")
        elif isinstance(v, float):
            parts.append(f"'{ck}':{v}")
        else:
            parts.append(f"'{ck}':{v}")
    return "{" + ",".join(parts) + "}"


def data_range_val(present):
    return "(-1,1)" if present else "None"


def tol_for_y(dst_type):
    return DST_TYPE_MAP[dst_type][1]


class Case:
    def __init__(self, name, shape, x_dtype, gamma_dtype,
                 has_x0, has_beta, output_rstd, dst_type, scale_alg=0,
                 round_mode="rint", epsilon=1e-6):
        self.name = name
        self.shape = shape
        self.x_dtype = x_dtype
        self.gamma_dtype = gamma_dtype
        self.has_x0 = has_x0
        self.has_beta = has_beta
        self.output_rstd = output_rstd
        self.dst_type = dst_type
        self.scale_alg = scale_alg
        self.round_mode = round_mode
        self.epsilon = epsilon
        self.R = shape[-1]
        self.batch_dims = shape[:-1]
        self.gamma_dims = (self.R,)
        self.y_dtype_str = DST_TYPE_MAP[dst_type][0]
        self.y_tol = DST_TYPE_MAP[dst_type][1]

    def attrs(self):
        return {
            "epsilon": self.epsilon,
            "scale_alg": self.scale_alg,
            "round_mode": self.round_mode,
            "dst_type": self.dst_type,
            "output_rstd": self.output_rstd,
        }

    def kernel_input_shapes(self):
        x_s = self.shape
        g_s = self.gamma_dims
        beta_s = self.gamma_dims if self.has_beta else None
        x0_s = self.shape if self.has_x0 else None
        return (x_s, x_s, g_s, beta_s, x0_s)

    def kernel_input_dtypes(self):
        x_d = self.x_dtype
        g_d = self.gamma_dtype
        beta_d = self.gamma_dtype if self.has_beta else None
        x0_d = self.x_dtype if self.has_x0 else None
        return (x_d, x_d, g_d, beta_d, x0_d)

    def output_shapes(self):
        y_s = self.shape
        x_s = self.shape
        mx_s = mxscale_shape(self.batch_dims, self.R)
        rstd_s = rstd_shape(self.batch_dims, self.gamma_dims)
        return (y_s, x_s, mx_s, rstd_s)

    def output_dtypes(self):
        return (self.y_dtype_str, self.x_dtype, "float8_e8m0", "float32")


def generate_cases():
    cases = []
    idx = 0

    # === FULL_LOAD: all 24 attribute combos, shape (4, 64) ===
    shape_fl = (4, 64)
    for has_x0 in [False, True]:
        for has_beta in [False, True]:
            for output_rstd in [False, True]:
                for dst_type in [40, 41, 36, 35]:
                    for scale_alg in ([0, 1] if dst_type in (35, 36) else [0]):
                        cases.append(Case(
                            f"armxq_fl_x0{int(has_x0)}_beta{int(has_beta)}_rstd{int(output_rstd)}_dt{dst_type}_alg{scale_alg}",
                            shape_fl, "float16", "float16",
                            has_x0, has_beta, output_rstd, dst_type, scale_alg,
                        ))
                        idx += 1

    # === Dtype variants (subset of combos) ===
    for has_x0 in [False, True]:
        for x_dt, g_dt in [("bfloat16", "bfloat16"), ("float16", "float32")]:
            for dst_type in [36, 40]:
                cases.append(Case(
                    f"armxq_fl_dtype_{x_dt}_{g_dt}_x0{int(has_x0)}_dt{dst_type}",
                    shape_fl, x_dt, g_dt,
                    has_x0, has_beta=True, output_rstd=True, dst_type=dst_type,
                ))
                idx += 1

    # === SPLIT_R: large shape (2, 16384), 4 tiling key combos ===
    shape_sr = (2, 16384)
    for has_x0 in [False, True]:
        for dst_type in [36, 40]:
            cases.append(Case(
                f"armxq_sr_x0{int(has_x0)}_dt{dst_type}",
                shape_sr, "float16", "float16",
                has_x0, has_beta=True, output_rstd=True, dst_type=dst_type, scale_alg=0,
            ))
            idx += 1

    # === Shape variety ===
    cases.append(Case(
        "armxq_fl_1d_x0false_dt40",
        (64,), "float16", "float16",
        has_x0=False, has_beta=False, output_rstd=False, dst_type=40,
    ))
    cases.append(Case(
        "armxq_fl_3d_x0true_dt36",
        (2, 4, 64), "float16", "float16",
        has_x0=True, has_beta=True, output_rstd=True, dst_type=36,
    ))

    return cases


def write_kernel_csv(cases, path):
    headers = [
        "testcase_name", "op_name", "input_shapes", "input_dtypes",
        "output_shapes", "output_dtypes", "attributes",
        "input_data_ranges", "precision_tolerances", "absolute_precision",
    ]

    rows = []
    for c in cases:
        in_shapes = c.kernel_input_shapes()
        in_dtypes = c.kernel_input_dtypes()
        out_shapes = c.output_shapes()
        out_dtypes = c.output_dtypes()
        attrs = c.attrs()

        in_ranges = []
        for i in range(5):
            if i == 3 and not c.has_beta:
                in_ranges.append(None)
            elif i == 4 and not c.has_x0:
                in_ranges.append(None)
            else:
                in_ranges.append((-1.0, 1.0))
        in_ranges = tuple(in_ranges)

        y_tol = c.y_tol
        x_tol = 0.001
        mx_tol = 0.25
        rstd_tol = 0.005 if c.R >= 16384 else 0.0001
        tols = (y_tol, x_tol, mx_tol, rstd_tol)

        row = {
            "testcase_name": c.name,
            "op_name": "add_rms_norm_dynamic_mx_quant",
            "input_shapes": fmt_tuple(in_shapes),
            "input_dtypes": fmt_tuple(in_dtypes),
            "output_shapes": fmt_tuple(out_shapes),
            "output_dtypes": fmt_tuple(out_dtypes),
            "attributes": fmt_attrs_kernel(attrs),
            "input_data_ranges": fmt_tuple(in_ranges),
            "precision_tolerances": fmt_tuple(tols),
            "absolute_precision": y_tol,
        }
        rows.append(row)

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"  kernel_cases.csv: {len(rows)} cases -> {path}")


def write_aclnn_csv(cases, path):
    headers = [
        "testcase_name", "api_name", "tensor_view_shapes", "tensor_dtypes",
        "attributes", "output_tensor_indexes",
        "input_data_ranges", "precision_tolerances", "absolute_precision",
    ]

    rows = []
    for c in cases:
        is_v2 = c.has_x0
        api_name = "aclnnAddRmsNormDynamicMxQuantV2" if is_v2 else "aclnnAddRmsNormDynamicMxQuant"

        in_shapes = list(c.kernel_input_shapes())
        in_dtypes = list(c.kernel_input_dtypes())

        if not is_v2:
            in_shapes = in_shapes[:4]
            in_dtypes = in_dtypes[:4]
        else:
            in_shapes = in_shapes[:5]
            in_dtypes = in_dtypes[:5]

        out_shapes = list(c.output_shapes())
        out_dtypes = list(c.output_dtypes())

        all_shapes = in_shapes + out_shapes
        all_dtypes = in_dtypes + out_dtypes

        n_inputs = len(in_shapes)
        output_indexes = tuple(range(n_inputs, n_inputs + 4))

        in_ranges = []
        for i in range(n_inputs):
            if i == 3 and not c.has_beta:
                in_ranges.append(None)
            elif i == 4 and not c.has_x0:
                in_ranges.append(None)
            else:
                in_ranges.append((-1.0, 1.0))
        out_ranges = [None] * 4
        all_ranges = in_ranges + out_ranges

        y_tol = c.y_tol
        x_tol = 0.001
        mx_tol = 0.25
        rstd_tol = 0.005 if c.R >= 16384 else 0.0001
        tols = (y_tol, x_tol, mx_tol, rstd_tol)

        row = {
            "testcase_name": c.name,
            "api_name": api_name,
            "tensor_view_shapes": fmt_tuple(tuple(all_shapes)),
            "tensor_dtypes": fmt_tuple(tuple(all_dtypes)),
            "attributes": fmt_attrs_aclnn(c.attrs()),
            "output_tensor_indexes": fmt_tuple(output_indexes),
            "input_data_ranges": fmt_tuple(tuple(all_ranges)),
            "precision_tolerances": fmt_tuple(tols),
            "absolute_precision": y_tol,
        }
        rows.append(row)

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"  aclnn_cases.csv: {len(rows)} cases -> {path}")


def print_coverage(cases):
    print(f"\n=== Coverage Report ({len(cases)} cases) ===")

    attr_combos = set()
    for c in cases:
        attr_combos.add((c.has_x0, c.has_beta, c.output_rstd, c.dst_type, c.scale_alg))
    print(f"Attribute combos: {len(attr_combos)} / 24")

    tiling_keys = set()
    for c in cases:
        mode = "SPLIT_R" if c.R >= 16384 else "FULL_LOAD"
        ytype = "FP4" if c.dst_type in (40, 41) else "FP8"
        has_x0 = "TRUE" if c.has_x0 else "FALSE"
        tiling_keys.add((mode, ytype, has_x0))
    print(f"Tiling keys: {len(tiling_keys)} / 8")
    for tk in sorted(tiling_keys):
        print(f"  {tk}")

    print(f"x0: present={sum(1 for c in cases if c.has_x0)}, absent={sum(1 for c in cases if not c.has_x0)}")
    print(f"beta: present={sum(1 for c in cases if c.has_beta)}, absent={sum(1 for c in cases if not c.has_beta)}")
    print(f"output_rstd: true={sum(1 for c in cases if c.output_rstd)}, false={sum(1 for c in cases if not c.output_rstd)}")
    for dt in [40, 41, 36, 35]:
        print(f"  dst_type={dt}: {sum(1 for c in cases if c.dst_type == dt)} cases")


if __name__ == "__main__":
    cases = generate_cases()
    print_coverage(cases)
    print("\n=== Writing CSVs ===")
    write_kernel_csv(cases, os.path.join(OUTPUT_DIR, "kernel_cases.csv"))
    write_aclnn_csv(cases, os.path.join(OUTPUT_DIR, "aclnn_cases.csv"))
    print("\nDone!")
