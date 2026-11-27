#!/usr/bin/env python3
"""生成 DynamicBlockMxQuant 泛化 ST 用例（覆盖所有 dtype/算法组合、形状与值域）。"""
import csv, math, os

OUT = "/home/p00940163/2612DynamicBlockMxQuant/ops-nn/quant/dynamic_block_mx_quant/tests/st/arch35/ttk_kernel_dynamic_block_mx_quant_general.csv"
HEADER = ["testcase_name","op_name","input_dtypes","input_ori_shapes","output_ori_shapes",
          "input_ori_formats","output_ori_formats","attributes","input_shapes","output_dtypes",
          "output_shapes","input_formats","output_formats","input_data_ranges",
          "precision_tolerances","absolute_precision","soc_series"]

DT_STR = {"float16": "float16", "bfloat16": "bfloat16", "float32": "float32"}
Y_STR  = {40: "float4_e2m1", 41: "float4_e1m2", 35: "float8_e5m2", 36: "float8_e4m3fn"}
FP4_DST = (40, 41)
FP8_DST = (35, 36)

def scale_shapes(shape):
    """返回 (y_shape, scale1_shape, scale2_shape)"""
    y = tuple(shape)
    m, n = shape[-2], shape[-1]
    s1 = tuple(shape[:-1]) + (math.ceil(n / 64), 2)
    s2 = tuple(shape[:-2]) + (math.ceil(m / 64),) + (n, 2)
    return y, s1, s2

# ---------------- 形状池 ----------------
SHAPES = [
    # (shape, 标签)
    ((1, 2),      "nanoshape"),        # 极小：1x2
    ((1, 32),     "nano32"),
    ((2, 32),     "tiny"),
    ((5, 6),      "tiny_oddN"),
    ((32, 32),    "block1"),
    ((33, 34),    "tiny_unaligned"),
    ((64, 64),    "aligned_1x1blk"),
    ((65, 66),    "unaligned_2x3blk"),
    ((127, 128),  "unaligned_127"),
    ((128, 256),  "aligned_2x4"),
    ((129, 258),  "unaligned_129"),
    ((200, 96),   "unaligned_200x96"),
    ((256, 512),  "medium"),
    ((257, 514),  "medium_unaligned"),
    ((512, 640),  "large_multi"),
    ((513, 642),  "large_unaligned"),
    ((1024, 1024),"large_square"),
    ((2048, 512), "large_wide"),
    ((512, 2048), "large_tall"),
    ((63, 64),    "row_lt_block"),
    ((64, 63),    "col_lt_block"),
    ((2, 64, 64),       "3d_batch"),
    ((3, 128, 256),     "3d_batch_medium"),
    ((4, 33, 130),      "3d_batch_unaligned"),
    ((2, 1, 32),        "3d_batch_nano"),
    ((2, 65, 66),       "3d_batch_unaligned2"),
    ((1024, 64),  "very_tall"),
    ((64, 1024),  "very_wide"),
]

# ---------------- 值域池 ----------------
RANGES = [
    ((-1.0, 1.0),            "normal_pm1"),
    ((-6.0, 6.0),            "normal_pm6"),
    ((-100.0, 100.0),        "normal_pm100"),
    ((0.0, 1.0),             "positive_only"),
    ((-1.0, 0.0),            "negative_only"),
    ((0.0, 0.0),             "all_zero"),
    ((-65504.0, 65504.0),    "fp16_max"),
    ((-1000.0, 1000.0),      "large_pm1000"),
    ((-1.0e10, 1.0e10),      "large_pm1e10"),
    ((-1.0e-38, 1.0e-38),    "tiny_subnormal"),
    ((-1.0e-5, 1.0e-5),      "tiny_pm1e-5"),
    ((-0.5, 0.5),            "small_pm05"),
]

# ---------------- 组合池 ----------------
COMBOS = []
for xdt in ("float16", "bfloat16", "float32"):
    for dst in (40, 41, 35, 36):
        COMBOS.append((xdt, dst, 0))          # alg=0：全部 dst
    for dst in (35, 36):
        COMBOS.append((xdt, dst, 1))          # alg=1：仅 FP8
    COMBOS.append((xdt, 40, 2))               # alg=2：仅 e2m1（额外带 dst_type_max）

FORBIDDEN = [(1, 22), (1, 23)]  # 预留

rows = []
idx = 0
for ci, (xdt, dst, alg) in enumerate(COMBOS):
    is_fp4 = dst in FP4_DST
    # 该组合可用的形状（fp4 要求 N 为偶数）与值域
    shapes = [(s, t) for (s, t) in SHAPES if (not is_fp4) or (s[-1] % 2 == 0)]
    # 每个组合覆盖的形状数：均匀轮转，保证不同组合覆盖不同形状
    n_shape = 14 if not is_fp4 else 15
    for k in range(n_shape):
        shape, shp_tag = shapes[(ci * 3 + k * 5) % len(shapes)]
        vr, rng_tag = RANGES[(ci * 7 + k * 3) % len(RANGES)]
        # fp16 表示不了 ±1e10 / ±1e-38，替换成其可表示的极端值，避免退化成 inf / 全 0
        if xdt == "float16":
            if rng_tag == "large_pm1e10":
                vr, rng_tag = (-60000.0, 60000.0), "fp16_large_pm60000"
            elif rng_tag == "tiny_subnormal":
                vr, rng_tag = (-1.0e-7, 1.0e-7), "fp16_tiny_subnormal"
        # round_mode：fp4 支持 rint/round/floor，fp8 仅 rint
        if is_fp4:
            round_mode = ["rint", "round", "floor"][k % 3]
        else:
            round_mode = "rint"
        attrs = {"round_mode": round_mode, "dst_type": dst, "scale_alg": alg, "dst_type_max": 0.0}
        extra = ""
        if alg == 2:
            dtm = [0.0, 6.0, 7.0][k % 3]
            attrs["dst_type_max"] = dtm
            extra = f"_dtm{str(dtm).replace('.','p')}"
        if alg == 1:
            # 约 1/3 的 alg=1 用例带 max_low_bound
            if k % 3 == 1:
                low = [0.001, 0.5, 1.0][(ci + k) % 3]
                attrs["max_low_bound"] = low
                extra = f"_lb{str(low).replace('.','p')}"
        idx += 1
        y, s1, s2 = scale_shapes(shape)
        name = f"dbmq_gen_{idx:03d}_{xdt}_to{Y_STR[dst]}_alg{alg}_{shp_tag}_{rng_tag}{extra}"
        rows.append({
            "testcase_name": name,
            "op_name": "dynamic_block_mx_quant",
            "input_dtypes": f"('{DT_STR[xdt]}',)",
            "input_ori_shapes": f"({shape},)",
            "output_ori_shapes": f"({y}, {s1}, {s2})",
            "input_ori_formats": "('ND',)",
            "output_ori_formats": "('ND','ND','ND')",
            "attributes": str(attrs),
            "input_shapes": f"({shape},)",
            "output_dtypes": f"('{Y_STR[dst]}', 'float8_e8m0', 'float8_e8m0')",
            "output_shapes": f"({y}, {s1}, {s2})",
            "input_formats": "('ND',)",
            "output_formats": "('ND','ND','ND')",
            "input_data_ranges": f"({vr},)",
            "precision_tolerances": "",
            "absolute_precision": "1e-08",
            "soc_series": "",
        })

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=HEADER)
    w.writeheader()
    w.writerows(rows)

print("组合数:", len(COMBOS), " 用例数:", len(rows))
# 统计
from collections import Counter
print("x dtype:", Counter(r["input_dtypes"] for r in rows))
print("dst    :", Counter(r["output_dtypes"].split(",")[0] for r in rows))
print("alg    :", Counter(str(r["attributes"]).split("'scale_alg': ")[1].split(",")[0] for r in rows))
print("round  :", Counter(str(r["attributes"]).split("'round_mode': '")[1].split("'")[0] for r in rows))
print("值域   :", Counter(r["input_data_ranges"] for r in rows))

# ---------------- 追加：关键点手工用例 ----------------
CRITICAL = [
    # (xdt, dst, alg, shape, range, round_mode, extra_attrs, tag)
    ("float16", 36, 1, (64, 64),   (0.0, 0.0),       "rint",  {"max_low_bound": 1.0},   "alg1_allzero_lowbound"),
    ("bfloat16",35, 1, (128, 256), (0.0, 0.0),       "rint",  {"max_low_bound": 0.5},   "alg1_allzero_lowbound"),
    ("float32", 36, 1, (64, 64),   (0.0, 0.0),       "rint",  {"max_low_bound": 0.0},   "alg1_allzero"),
    ("float32", 35, 1, (33, 130),  (-1e-38, 1e-38),  "rint",  {},                       "alg1_tiny_unaligned"),
    ("bfloat16",36, 1, (64, 66),   (-7.05e-38, 7.05e-38), "rint", {},                   "alg1_bf16subnormal"),
    ("float32", 40, 2, (64, 64),   (0.0, 0.0),       "rint",  {"dst_type_max": 6.0},    "alg2_allzero_dtm6"),
    ("float16", 40, 2, (32, 32),   (-6.0, 6.0),      "round", {"dst_type_max": 7.0},    "alg2_fp16_dtm7"),
    ("bfloat16",40, 2, (1024, 1024), (-30.0, 30.0),  "rint",  {"dst_type_max": 0.0},    "alg2_bf16_large"),
    ("float32", 40, 2, (2, 64, 64), (-1e10, 1e10),   "floor", {"dst_type_max": 7.0},    "alg2_fp32_3d_huge"),
    ("float32", 41, 0, (64, 64),   (-1.5, 1.5),      "round", {},                       "alg0_e1m2_fp32"),
    ("float16", 41, 0, (33, 34),   (-1.5, 1.5),      "floor", {},                       "alg0_e1m2_fp16_tiny"),
    ("float32", 35, 0, (1024, 1024), (-65500.0, 65500.0), "rint", {},                   "alg0_e5m2_fp32_large"),
    ("float32", 36, 0, (1, 2),     (-1.0, 1.0),      "rint",  {},                       "alg0_e4m3_fp32_nanoshape"),
    ("bfloat16",36, 0, (64, 1024), (-100.0, 100.0),  "rint",  {},                       "alg0_e4m3_bf16_wide"),
]
for i, (xdt, dst, alg, shape, vr, rm, extra, tag) in enumerate(CRITICAL):
    attrs = {"round_mode": rm, "dst_type": dst, "scale_alg": alg, "dst_type_max": 0.0}
    attrs.update(extra)
    y, s1, s2 = scale_shapes(shape)
    idx += 1
    rows.append({
        "testcase_name": f"dbmq_gen_{idx:03d}_crit_{tag}",
        "op_name": "dynamic_block_mx_quant",
        "input_dtypes": f"('{DT_STR[xdt]}',)",
        "input_ori_shapes": f"({shape},)",
        "output_ori_shapes": f"({y}, {s1}, {s2})",
        "input_ori_formats": "('ND',)",
        "output_ori_formats": "('ND','ND','ND')",
        "attributes": str(attrs),
        "input_shapes": f"({shape},)",
        "output_dtypes": f"('{Y_STR[dst]}', 'float8_e8m0', 'float8_e8m0')",
        "output_shapes": f"({y}, {s1}, {s2})",
        "input_formats": "('ND',)",
        "output_formats": "('ND','ND','ND')",
        "input_data_ranges": f"({vr},)",
        "precision_tolerances": "",
        "absolute_precision": "1e-08",
        "soc_series": "",
    })

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=HEADER)
    w.writeheader()
    w.writerows(rows)
print("最终用例数:", len(rows))
