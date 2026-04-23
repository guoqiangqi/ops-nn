#!/usr/bin/env python3
"""Generate cannsim test cases from the TTK CSV file.

Parses rms_norm_s_dynamic_mx_quant.csv and produces one case directory per row,
mirroring the CSV shape/dtype exactly. Each case dir contains:
  - test_meta.txt
  - input_x_fp32.bin
  - input_gamma_fp32.bin
  - input_smooth_scale_fp32.bin (if smooth)
"""
import ast
import csv
import os
import shutil
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.normpath(os.path.join(
    HERE, "..", "ttk_test", "rms_norm_s_dynamic_mx_quant.csv"))
CASES_DIR = os.path.join(HERE, "cases_csv")

DTYPE_MAP = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}
DST_TYPE_NAMES = {36: "fp8_e4m3fn", 35: "fp8_e5m2"}


def parse_tuple_field(s):
    # Python-literal tuple like "([1, 2, 32], [32], None)"
    return ast.literal_eval(s)


def parse_attrs(s):
    return ast.literal_eval(s)


def to_case_name(testcase_name):
    return testcase_name.replace("RmsNormSDmq_", "")


def strip_none(t):
    return [x for x in t if x is not None]


def generate_case(row, idx):
    name = to_case_name(row["testcase_name"])
    case_dir = os.path.join(CASES_DIR, name)
    os.makedirs(case_dir, exist_ok=True)

    shapes = parse_tuple_field(row["stc_inputs"])  # (x_shape, gamma_shape, ss_shape_or_None)
    dtypes = parse_tuple_field(row["stc_input_dtypes"])  # ('bfloat16', 'bfloat16', None or 'bfloat16')
    attrs = parse_attrs(row["other_compilation_params"])

    x_shape = shapes[0]
    gamma_shape = shapes[1]
    ss_shape = shapes[2]  # may be None

    x_dtype = DTYPE_MAP[dtypes[0]]
    gamma_dtype = DTYPE_MAP[dtypes[1]]

    use_smooth = 1 if ss_shape is not None else 0

    dst_type = int(attrs["dst_type"])
    scale_alg = int(attrs["scale_alg"])
    round_mode = attrs.get("round_mode", "rint")

    if len(x_shape) == 3:
        rows, head_num, head_dim = x_shape
    elif len(x_shape) == 2:
        rows, head_num, head_dim = x_shape[0], 0, 0
    else:
        raise ValueError(f"Unexpected x shape: {x_shape}")

    cols = head_num * head_dim if head_num else x_shape[-1]

    # Deterministic RNG per case (reproducible)
    seed = (hash(name) & 0xFFFFFFFF)
    rng = np.random.RandomState(seed)

    # x ~ range (-1, 1) per CSV precision data range
    x_fp32 = (rng.randn(*x_shape).astype(np.float32) * 0.5).clip(-1, 1)
    # gamma ~ (0.5, 1.5)
    gamma_fp32 = (rng.randn(*gamma_shape).astype(np.float32) * 0.2 + 1.0).clip(0.5, 1.5)

    x_fp32.astype(np.float32).tofile(os.path.join(case_dir, "input_x_fp32.bin"))
    gamma_fp32.astype(np.float32).tofile(os.path.join(case_dir, "input_gamma_fp32.bin"))

    if use_smooth:
        ss_fp32 = (rng.randn(*ss_shape).astype(np.float32) * 0.2 + 1.0).clip(0.5, 1.5)
        ss_fp32.astype(np.float32).tofile(os.path.join(case_dir, "input_smooth_scale_fp32.bin"))

    meta = {
        "rows": rows,
        "cols": cols,
        "head_num": head_num,
        "head_dim": head_dim,
        "dst_type": dst_type,
        "input_dtype": x_dtype,
        "gamma_dtype": gamma_dtype,
        "quant_alg": scale_alg,
        "use_smooth_scale": use_smooth,
        "round_mode": round_mode,
    }
    with open(os.path.join(case_dir, "test_meta.txt"), "w") as f:
        for k, v in meta.items():
            f.write(f"{k}={v}\n")

    print(f"  [{idx:02d}] {name}: x={tuple(x_shape)} {x_dtype}, gamma={gamma_dtype}, "
          f"dst={DST_TYPE_NAMES.get(dst_type, dst_type)}, alg={scale_alg}, smooth={use_smooth}")


def main():
    if os.path.exists(CASES_DIR):
        shutil.rmtree(CASES_DIR)
    os.makedirs(CASES_DIR)

    with open(CSV_PATH) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"Generating {len(rows)} CSV-driven cases in {CASES_DIR}/")
    for i, row in enumerate(rows):
        generate_case(row, i)
    print(f"\nDone. {len(rows)} cases.")


if __name__ == "__main__":
    main()
