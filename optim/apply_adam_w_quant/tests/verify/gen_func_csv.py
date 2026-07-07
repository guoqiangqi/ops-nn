#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 apply_adam_w_quant arch35 功能泛化 CSV(全部 block_num 为 21 整数倍,规避 A2 固有尾块 OOB)。
fp32/fp16 两 dtype(bf16 需 torch/ml_dtypes,本环境无,跳过并记录不可达)。
覆盖:不同 block 数(21/42/63/84/210)、不同二维 shape、不同 attr 组合。"""
import csv
import sys

HEADER = ["testcase_name", "network_name", "op_name", "input_shapes", "input_dtypes",
          "input_formats", "output_shapes", "output_dtypes", "output_formats", "attributes",
          "input_data_ranges", "precision_tolerances", "absolute_precision",
          "output_inplace_indexes", "is_enabled", "priority"]

# (rows, cols) 使得 rows*cols/256 = block_num 为 21 整数倍
SHAPES = [
    (21, 256),    # 21 blocks
    (42, 256),    # 42
    (63, 256),    # 63
    (84, 256),    # 84
    (21, 512),    # 42
    (42, 512),    # 84
    (210, 256),   # 210
    (105, 512),   # 210
]
# fp32 tol 1e-4, fp16 tol 1e-3
DTYPES = [
    ("float32", "((0.0001, 0.0001),)", "0.0001"),
    ("float16", "((0.001, 0.001),)", "0.001"),
]
# 不同 attr 组合(lr/beta1/beta2/weight_decay/eps/gnorm_scale)
ATTRS = [
    {"lr": 0.1, "beta1": 0.9, "beta2": 0.999, "weight_decay": 0.01, "eps": 1e-8, "gnorm_scale": 1.0},
    {"lr": 0.001, "beta1": 0.8, "beta2": 0.99, "weight_decay": 0.0, "eps": 1e-6, "gnorm_scale": 0.5},
]


def main():
    out = sys.argv[1]
    rows = []
    for dt, ptol, atol in DTYPES:
        for (r, c) in SHAPES:
            nblk = r * c // 256
            for ai, attr in enumerate(ATTRS):
                name = f"awq_{dt}_{r}x{c}_blk{nblk}_a{ai}"
                ishapes = (f"(({r}, {c}), ({r}, {c}), ({r}, {c}), ({r}, {c}), (256,), (256,), "
                           f"({nblk},), ({nblk},), (1,))")
                idtypes = f"('{dt}', '{dt}', 'uint8', 'uint8', 'float32', 'float32', 'float32', 'float32', 'int64')"
                ifmts = "('ND', 'ND', 'ND', 'ND', 'ND', 'ND', 'ND', 'ND', 'ND')"
                oshapes = f"(({r}, {c}), ({r}, {c}), ({r}, {c}), ({nblk},), ({nblk},))"
                odtypes = f"('{dt}', 'uint8', 'uint8', 'float32', 'float32')"
                ofmts = "('ND', 'ND', 'ND', 'ND', 'ND')"
                attr_s = ("{" + f"'lr': {attr['lr']}, 'beta1': {attr['beta1']}, 'beta2': {attr['beta2']}, "
                          f"'weight_decay': {attr['weight_decay']}, 'eps': {attr['eps']}, "
                          f"'gnorm_scale': {attr['gnorm_scale']}, 'quant_mode': 'BLOCKWISE', 'block_size': 256" + "}")
                ranges = "((-1, 1), (-1, 1), (0, 255), (0, 255), (-1, 1), (0, 1), (0.1, 2), (0.1, 2), (1, 1))"
                rows.append([name, "arch35_func", "apply_adam_w_quant", ishapes, idtypes, ifmts,
                             oshapes, odtypes, ofmts, attr_s, ranges, ptol, atol, "(0, 2, 3, 6, 7)", "True", "0"])
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    print(f"generated {len(rows)} cases -> {out}")


if __name__ == "__main__":
    main()
