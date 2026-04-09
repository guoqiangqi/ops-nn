#!/usr/bin/env python3
"""Generate cannsim test cases for RmsNormSDynamicMxQuant.

For each case, creates a directory with:
  - test_meta.txt   (all parameters, including gamma_dtype)
  - input_x_fp32.bin
  - input_gamma_fp32.bin
  - input_smooth_scale_fp32.bin  (if smooth_scale enabled)

Golden script reads input_x_fp32.bin directly, no ambiguity.
"""
import os
import numpy as np

CASES_DIR = os.path.dirname(os.path.abspath(__file__)) + "/cases"

# ============================================================
# Test case definitions — small shapes only
# ============================================================
CASES = [
    # (name, rows, head_num, head_dim, input_dtype, gamma_dtype, dst_type, scale_alg, smooth)
    # --- OCP, small shape, all dtype combos ---
    ("bf16_bf16_e4m3_ocp",   1, 2, 64, "bf16", "bf16", 36, 0, False),
    ("bf16_bf16_e5m2_ocp",   1, 2, 64, "bf16", "bf16", 35, 0, False),
    ("bf16_fp32_e4m3_ocp",   1, 2, 64, "bf16", "fp32", 36, 0, False),
    ("bf16_fp32_e5m2_ocp",   1, 2, 64, "bf16", "fp32", 35, 0, False),
    ("fp16_fp16_e4m3_ocp",   1, 2, 64, "fp16", "fp16", 36, 0, False),
    ("fp16_fp16_e5m2_ocp",   1, 2, 64, "fp16", "fp16", 35, 0, False),
    ("fp16_fp32_e4m3_ocp",   1, 2, 64, "fp16", "fp32", 36, 0, False),
    ("fp16_fp32_e5m2_ocp",   1, 2, 64, "fp16", "fp32", 35, 0, False),
    # --- cuBLAS ---
    ("bf16_bf16_e4m3_cublas", 1, 2, 64, "bf16", "bf16", 36, 1, False),
    ("fp16_fp16_e4m3_cublas", 1, 2, 64, "fp16", "fp16", 36, 1, False),
    # --- smooth_scale ---
    ("bf16_fp32_e4m3_smooth", 1, 2, 64, "bf16", "fp32", 36, 0, True),
    ("fp16_fp32_e4m3_smooth", 1, 2, 64, "fp16", "fp32", 36, 0, True),
]


def generate_case(name, rows, head_num, head_dim, input_dtype, gamma_dtype,
                  dst_type, scale_alg, smooth):
    case_dir = os.path.join(CASES_DIR, name)
    os.makedirs(case_dir, exist_ok=True)

    # Deterministic random seed per case
    seed = hash(name) & 0xFFFFFFFF
    rng = np.random.RandomState(seed)

    cols = head_num * head_dim

    # Generate fp32 inputs (golden reads these directly)
    x_fp32 = (rng.randn(rows, head_num, head_dim) * 0.5).astype(np.float32)
    gamma_fp32 = (rng.randn(head_dim) * 0.3 + 1.0).astype(np.float32)

    x_fp32.tofile(os.path.join(case_dir, "input_x_fp32.bin"))
    gamma_fp32.tofile(os.path.join(case_dir, "input_gamma_fp32.bin"))

    if smooth:
        ss_fp32 = (rng.randn(head_num, head_dim) * 0.2 + 1.0).astype(np.float32)
        ss_fp32.tofile(os.path.join(case_dir, "input_smooth_scale_fp32.bin"))

    # Write test_meta.txt — ALL parameters, no ambiguity
    meta = {
        "rows": rows,
        "cols": cols,
        "head_num": head_num,
        "head_dim": head_dim,
        "dst_type": dst_type,
        "input_dtype": input_dtype,
        "gamma_dtype": gamma_dtype,
        "quant_alg": scale_alg,
        "use_smooth_scale": 1 if smooth else 0,
        "round_mode": "rint",
    }
    with open(os.path.join(case_dir, "test_meta.txt"), "w") as f:
        for k, v in meta.items():
            f.write(f"{k}={v}\n")

    print(f"  {name}: x=({rows},{head_num},{head_dim}) {input_dtype}, "
          f"gamma={gamma_dtype}, dst={dst_type}, alg={scale_alg}, smooth={smooth}")


def main():
    os.makedirs(CASES_DIR, exist_ok=True)
    print(f"Generating {len(CASES)} test cases in {CASES_DIR}/\n")
    for case in CASES:
        generate_case(*case)
    print(f"\nDone. {len(CASES)} cases generated.")


if __name__ == "__main__":
    main()
