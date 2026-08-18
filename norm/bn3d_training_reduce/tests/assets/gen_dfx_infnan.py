#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# 生成 BN3DTrainingReduce 的 inf / nan 传播 DFX 用例 CSV。
#
# ── 为什么需要这个文件 ───────────────────────────────────────────────────────
# CSV 的 input_data_ranges 走 ast.literal_eval，inf / nan 是裸标识符会报 malformed
# node，无法用区间表达，所以这批用例必须走 TTK 的「手工数据准备与回放」通路：
#   1) prepare : ttk kernel --no-prof --dump in,golden --dump-format bin
#                           --manual-data-dirs DIR
#   2) 覆写 DIR 下的 input bin 为 inf / -inf / nan 图案
#   3) 用本目录的 golden.py 在新输入上重算 golden 并覆写（真值不另造一套）
#   4) replay  : ttk kernel --manual-data-dirs DIR
#
# ── ★SHAPE 不是随便挑的：必须覆盖 Kahan 分块的两段★ ─────────────────────────
# 内核的分块 Kahan 把每行的 chunks 切成 numBlocks 块：
#     numBlocks = max(1, chunks / KAHAN_BLOCK_CHUNKS)      KAHAN_BLOCK_CHUNKS = 8
#     chunks    = ceil(R0 / VL_FP32)                       VL_FP32 = 64
# 代码结构是「块 0 剥出来写 + 块 1..numBlocks-1 循环」两段，**两段各有一份 Kahan
# 合并序列**。numBlocks == 1 时循环体一次都不执行，只有块 0 跑。
#
# 由此得出硬性要求：**inf/nan 用例必须同时有 numBlocks == 1 和 numBlocks >= 2 两类。**
#     numBlocks >= 2  ⇔  chunks >= 16  ⇔  R0 >= 961
#
# 这不是理论洁癖。历史上本算子的 16 条 inf/nan 用例 R0 只有 64 / 128 / 256，全部
# numBlocks == 1，于是「块 1..N-1 那段漏掉 SanitizeComp」的缺陷在 DFX 16/16 全绿的
# 情况下潜伏了下来：补偿量 c = (t - acc) - y 遇 ±inf 退化为 nan 并回灌，把整个通道
# 的输出污染成 nan。补上 R0 >= 961 的用例后，12 条里 9 条立刻复现（凡期望输出为
# ±inf 的全挂），修完 12/12 通过。
#
# 大 R0 那三条还分别打中三条不同的搬运/累加路径，缺一不可：
#   NCDHW  (2,3,8,16,16)       R0=2048   isSubR=0 且 nTile>=numN → ProcessChannelFused
#   NDC1HWC0 (2,3,2,16,16,16)  R0=4096   C0_PACKED 不走融合快路  → AccumulateRows 全载
#   NCDHW  (2,3,1,1,32768)     R0=32768  单行放不下 UB           → AccumulateRows sub-R
#
# ── 判据 ────────────────────────────────────────────────────────────────────
# 内核只做 fp32 Add / Mul，无 isnan / isinf 分支，行为契约就是 IEEE 754 默认传播：
#   全 +inf → sum=+inf, square_sum=+inf      全 -inf → sum=-inf, square_sum=+inf
#   全 nan  → 两者皆 nan                      ±inf 混合 → sum=nan, square_sum=+inf
# ⚠ nan != nan，|a-g| 恒为 nan，stat_rel_err 下永远判不出真假——**TTK 报 16/16 PASS
# 不构成证据**。真正的判定要按上面这张契约表逐元素核对真机输出。
import sys

HDR = (
    "testcase_name,op_name,input_shapes,input_dtypes,input_formats,output_shapes,output_dtypes,"
    "output_formats,attributes,input_data_ranges,precision_tolerances,priority"
)

PATTERNS = ["all_pinf", "all_ninf", "all_nan", "mix_inf"]

TOL = {
    "float32": "((0.0001220703125,0.00101),(0.0001220703125,0.00101))",
    "float16": "((0.0009765625,0.00201),(0.0009765625,0.00201))",
}

# (名字模板, storage format, shape, dtype)
# 前四条 numBlocks == 1（只跑块 0）；后三条 numBlocks >= 2（跑到块 1..N-1）。
CASES = [
    ("BN3DRed_dfxi_%s_NCDHW_fp32", "NCDHW", (2, 3, 4, 4, 8), "float32"),
    ("BN3DRed_dfxi_%s_NCDHW_fp16", "NCDHW", (2, 3, 4, 4, 8), "float16"),
    ("BN3DRed_dfxi_%s_NCHW_fp32", "NCHW", (2, 3, 8, 8), "float32"),
    ("BN3DRed_dfxi_%s_NDC1HWC0_fp32", "NDC1HWC0", (2, 3, 2, 4, 4, 16), "float32"),
    ("BN3DRed_dfxi_big_%s_NCDHW_fused_fp32", "NCDHW", (2, 3, 8, 16, 16), "float32"),
    (
        "BN3DRed_dfxi_big_%s_NDC1HWC0_full_fp32",
        "NDC1HWC0",
        (2, 3, 2, 16, 16, 16),
        "float32",
    ),
    ("BN3DRed_dfxi_big_%s_NCDHW_subr_fp32", "NCDHW", (2, 3, 1, 1, 32768), "float32"),
]

VL_FP32 = 64
KAHAN_BLOCK_CHUNKS = 8


def fmt_shape(s):
    body = ",".join(str(d) for d in s)
    return "(" + body + ",)" if len(s) == 1 else "(" + body + ")"


def out_shape(fmt, shape):
    """输出 shape 由 format 唯一确定，与 infershape 一致。"""
    if fmt == "NDC1HWC0":
        _, _, c1, _, _, c0 = shape
        return (1, 1, c1, 1, 1, c0)
    return (shape[1],)


def r0_of(fmt, shape):
    """单个 (r1, a) 的连续归约元素数。NDC1HWC0 为 H*W*C0，其余为 product(dim2:)。"""
    if fmt == "NDC1HWC0":
        _, _, _, h, w, c0 = shape
        return h * w * c0
    r0 = 1
    for d in shape[2:]:
        r0 *= d
    return r0


def num_blocks_of(r0):
    chunks = (r0 + VL_FP32 - 1) // VL_FP32
    return max(1, chunks // KAHAN_BLOCK_CHUNKS)


def row(tpl, fmt, shp, dt, pat):
    osh = out_shape(fmt, shp)
    return ",".join(
        [
            tpl % pat,
            "bn3d_training_reduce",
            '"(%s,)"' % fmt_shape(shp),
            "\"('%s',)\"" % dt,
            "\"('%s',)\"" % fmt,
            '"(%s,%s)"' % (fmt_shape(osh), fmt_shape(osh)),
            "\"('float32','float32')\"",
            "\"('%s','%s')\"" % (fmt, fmt),
            "{}",
            '"((-2,6),)"',
            '"%s"' % TOL[dt],
            "1",
        ]
    )


def build(path):
    lines = [HDR]
    for tpl, fmt, shp, dt in CASES:
        for pat in PATTERNS:
            lines.append(row(tpl, fmt, shp, dt, pat))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return len(lines) - 1


def selfcheck():
    """守住"两段都得覆盖"这条要求，别让后人把大 R0 用例删掉而不自知。"""
    small = [c for c in CASES if num_blocks_of(r0_of(c[1], c[2])) == 1]
    large = [c for c in CASES if num_blocks_of(r0_of(c[1], c[2])) >= 2]
    for tpl, fmt, shp, _ in CASES:
        r0 = r0_of(fmt, shp)
        print("  %-42s R0=%-7d numBlocks=%d" % (tpl % "*", r0, num_blocks_of(r0)))
    if not small or not large:
        print(
            "[FAIL] 必须同时覆盖 numBlocks==1 与 numBlocks>=2 两段"
            "（当前 %d / %d）" % (len(small), len(large))
        )
        return False
    print(
        "[OK] numBlocks==1 覆盖 %d 组，numBlocks>=2 覆盖 %d 组"
        % (len(small), len(large))
    )
    return True


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "dfx_infnan.csv"
    ok = selfcheck()
    n = build(out)
    print("生成 inf/nan DFX 用例 %d 条 -> %s" % (n, out))
    sys.exit(0 if ok else 1)
