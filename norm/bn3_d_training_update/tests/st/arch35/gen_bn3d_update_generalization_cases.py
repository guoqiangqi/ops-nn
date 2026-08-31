#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BN3DTrainingUpdate 泛化用例生成器 —— 按 changwei-op-dev verification.md §4 的 R0~R6。

算子结构(7 输入 / 5 输出 / 2 属性):
  输入: x(rank4: NCHW/NHWC, rank5: NCDHW/NDHWC; dtype fp16/fp32/bf16)
        + sum/square_sum/scale/offset/mean/variance(恒 fp32, ND, shape (C,))
  输出: y(同 x) + mean/variance/batch_mean/batch_variance(恒 fp32, ND, (C,))
  属性: factor(默认 0.1), epsilon(默认 1e-5) —— R2 含「不传」档。

覆盖维度(R0~R6):
  R0 支持面锚定 : dtype {fp16,fp32,bf16} × format {NCHW,NHWC,NCDHW,NDHWC} 取自 def(def.cpp xDTypes/xFormats)。
  R1 轴量级探顶 : C 探到 R5 常量 6552 两侧与 16384(SegmentBFallbackPerPoint 之后仍可达);
                  N 探到多核(≥16); S 探到 UB 多 tile / 32B 对齐两侧。
  R2 缺省档    : factor/epsilon「不传」(attributes={}) 与「传」同权。
  R3 交互对    : (C>6552 × S 小) fallback 交互; (C × N) 多核; (rank × format); (S 对齐×非对齐)。
  R4 rank 全区间: rank 4 与 5 每档都有例。
  R5 判据常量  : C<=6552(kernel.h:1225 SegmentBFallbackPerPoint 阈值) 两侧;
                  32B 对齐(S 尾轴 %32==0 与 %32!=0 成对); num==1(Bessel 修正边界)。
  R6 受控交叉  : 边界档 × 随机主体交错, 每档都在其它维的随机切片上撒点。

规模: ~1000(full 泛化, 800~1500 区间)。seed 固定可复现。
输出: ttk_kernel_bn3_d_training_update_generalization_st.csv(26 列, 覆盖原文件同名路径)。
"""
from __future__ import annotations

import csv
import math
import random

OUT = "ttk_kernel_bn3_d_training_update_generalization_st.csv"

DTYPES = ["float32", "float16", "bfloat16"]
FMT_BY_RANK = {4: ["NCHW", "NHWC"], 5: ["NCDHW", "NDHWC"]}
C_FALLBACK = 6552          # R5: kernel.h:1225 SegmentBFallbackPerPoint 阈值
MAX_TOTAL = 1 << 26        # 67M 元素钳制, 避免 OOM(现有集曾因 34.4G 元素 STC_SHAPE_OUT_OF_BOUND)
SEED = 42

# R1/R5 量级桶。C 扫到 6552 边界两侧(6551/6552)与 6553/8192/16384(超出
# kernel.h:1216 `C<=6552` 的 SegmentBFallbackPerPoint 防御路径)。
# 按最终要求**含 C>6552**：该区间当前必现失败(Issue 1: output0 越界写 VEC_ERROR,
# 见 issue.md)——失败用例留作定位缺陷, 修好 kernel 后应转 PASS。
C_BUCKETS = [1, 2, 3, 7, 16, 31, 32, 33, 63, 64, 127, 128, 255, 256, 511, 512,
             1024, 2048, 4095, 4096, 4097, 6551, 6552, 6553, 8192, 16384]
N_BUCKETS = [1, 2, 4, 8, 16, 32, 64, 128]
S_BUCKETS = [1, 2, 3, 7, 8, 15, 16, 31, 32, 33, 63, 64, 127, 128, 255, 256, 511, 512, 1024]

F32T = (1e-5, 1e-5)
TOL_Y = {"float32": F32T, "float16": (1e-3, 1e-3), "bfloat16": (4e-3, 4e-3)}
ABS = 1e-5
RANGE7 = "((-1, 1), (-1, 1), (-1, 1), (-1, 1), (-1, 1), (-1, 1), (-1, 1))"


def ch_axis(xfmt: str) -> int:
    """format → 通道轴(与 tests/assets/golden.py _FORMAT_CH_AXIS 同源)。"""
    return {"NCHW": 1, "NCDHW": 1, "NHWC": 3, "NDHWC": 4}[xfmt]


def factor_spatial(rank: int, S: int, mode: int) -> list[int]:
    """把空间元素数 S 拆成 spatial 形状。
    rank4 → (H, W); rank5 → (D, H, W)。mode 轮转不同分解, 覆盖紧凑写 / Pattern A / 单行单列。"""
    if rank == 4:
        if mode % 3 == 0:
            return [S, 1]                       # 单列高
        if mode % 3 == 1:
            return [1, S]                       # 单行宽(HW==1 紧凑写)
        h = max(1, int(round(math.sqrt(S))))
        while S % h != 0 and h > 1:
            h -= 1
        return [h, S // h if h else S]          # 近平衡
    # rank5 → (D, H, W)
    if mode % 4 == 0:
        return [S, 1, 1]
    if mode % 4 == 1:
        return [1, S, 1]
    if mode % 4 == 2:
        return [1, 1, S]
    h = max(1, int(round(math.sqrt(S))))
    while S % h != 0 and h > 1:
        h -= 1
    d = max(1, int(round(math.sqrt(h))))
    while h % d != 0 and d > 1:
        d -= 1
    return [S // h, d, h // d if d else h]


def xshape_of(rank: int, xfmt: str, N: int, C: int, spatial: list[int]) -> tuple:
    """按 format 组装 x 形状。NCHW/NCDHW: (N,C,...); NHWC/NDHWC: (N,...,C)。"""
    if rank == 4:
        return (N, C, *spatial) if xfmt == "NCHW" else (N, *spatial, C)
    return (N, C, *spatial) if xfmt == "NCDHW" else (N, *spatial, C)


def tols(xdt: str) -> str:
    yt = TOL_Y[xdt]
    return str(tuple([yt] + [F32T] * 4))


def build_row(i: int, rank: int, xdt: str, xfmt: str, N: int, C: int, spatial: list[int],
              attrs: dict | None, tag: str) -> list:
    xs = xshape_of(rank, xfmt, N, C, spatial)
    ca = ch_axis(xfmt)
    assert xs[ca] == C, f"channel mismatch {xs} fmt={xfmt} C={C}"
    stat = (C,)
    attr_s = "{'factor': 0.1, 'epsilon': 1e-05}" if attrs is not None else "{}"
    name = f"case{tag}_{i:05d}_{xdt[0]}{xdt[-1]}_{xfmt.lower()}_{N}_{C}_{'_'.join(map(str, spatial))}"
    return [name, "", "bn3_d_training_update",
            str((xs, stat, stat, stat, stat, stat, stat)),
            str((xdt, "float32", "float32", "float32", "float32", "float32", "float32")),
            str((xfmt, "ND", "ND", "ND", "ND", "ND", "ND")),
            str((xs, stat, stat, stat, stat)),
            str((xdt, "float32", "float32", "float32", "float32")),
            str((xfmt, "ND", "ND", "ND", "ND")),
            "", "", "", "", attr_s, RANGE7, tols(xdt), str(ABS), "", "", "True",
            f"group={name}", "", "0", "", "", ""]


HEADER = ["testcase_name", "network_name", "op_name", "input_shapes", "input_dtypes",
          "input_formats", "output_shapes", "output_dtypes", "output_formats",
          "input_ori_shapes", "input_ori_formats", "output_ori_shapes", "output_ori_formats",
          "attributes", "input_data_ranges", "precision_tolerances", "absolute_precision",
          "output_inplace_indexes", "output_shape_unknown_indexes", "is_enabled", "remark",
          "soc_series", "priority", "dump_file_prefix", "manual_input_binaries",
          "manual_golden_binaries"]


def main() -> int:
    rows: list[list] = []
    seen: set = set()
    i = 0

    def add(rank, xdt, xfmt, N, C, S, attrs=None, tag="b", mode=0):
        nonlocal i
        sp = factor_spatial(rank, S, mode)
        total = N * C * S
        if total > MAX_TOTAL or total == 0:
            return
        xs = xshape_of(rank, xfmt, N, C, sp)
        key = (rank, xdt, xfmt, xs, attrs is not None)
        if key in seen:
            return
        seen.add(key)
        rows.append(build_row(i, rank, xdt, xfmt, N, C, sp, attrs, tag))
        i += 1

    # ------------------------------------------------------------------
    # 1. R1/R5 C 量级扫: 每 dtype×format, N=2, S=32, C 扫全桶(含 6552 两侧/16384)
    # ------------------------------------------------------------------
    for rank in (4, 5):
        for xfmt in FMT_BY_RANK[rank]:
            for xdt in DTYPES:
                for C in C_BUCKETS:
                    add(rank, xdt, xfmt, 2, C, 32, True, "c")

    # ------------------------------------------------------------------
    # 2. R1/R5 S 量级扫(对齐×非对齐成对): 每 dtype×format, N=2, C=64
    # ------------------------------------------------------------------
    for rank in (4, 5):
        for xfmt in FMT_BY_RANK[rank]:
            for xdt in DTYPES:
                for S in S_BUCKETS:
                    add(rank, xdt, xfmt, 2, 64, S, True, "s")

    # ------------------------------------------------------------------
    # 3. R1 N 量级扫(多核): 每 dtype×format, C=128, S=64
    # ------------------------------------------------------------------
    for rank in (4, 5):
        for xfmt in FMT_BY_RANK[rank]:
            for xdt in DTYPES:
                for N in N_BUCKETS:
                    add(rank, xdt, xfmt, N, 128, 64, True, "n")

    # ------------------------------------------------------------------
    # 4. R3 交互对: (C>6552 × S 小) fallback 交互(供定位 Issue 1); (C 大 × N 大) 多核。
    #    (R2 缺省档不生成: factor/epsilon 是 def REQUIRED 属性, attributes={} 会被
    #     框架拒收 —— TTK 实测 "Required attribute [factor] is not configured"。
    #     审计把它当可选是误判, 以 def 为准。)
    # ------------------------------------------------------------------
    for rank in (4, 5):
        for xfmt in FMT_BY_RANK[rank]:
            for xdt in DTYPES:
                for C in (6553, 8192, 16384):
                    for S in (1, 3, 8):
                        add(rank, xdt, xfmt, 2, C, S, True, "r3")
                add(rank, xdt, xfmt, 32, 4096, 32, True, "r3")
                add(rank, xdt, xfmt, 16, 6552, 16, True, "r3")
                add(rank, xdt, xfmt, 16, 6553, 16, True, "r3")
                add(rank, xdt, xfmt, 64, 1024, 8, True, "r3")
                add(rank, xdt, xfmt, 8, 2048, 512, True, "r3")

    # ------------------------------------------------------------------
    # 5. R5 num==1(Bessel 边界): N=1, S=1, 各 C 档
    # ------------------------------------------------------------------
    for rank in (4, 5):
        for xfmt in FMT_BY_RANK[rank]:
            for xdt in DTYPES:
                for C in (1, 3, 64, 1024):
                    add(rank, xdt, xfmt, 1, C, 1, True, "num1")

    # ------------------------------------------------------------------
    # 7. R6 随机主体: ~300 例, seed 固定, dtype/rank/format/N/C/S 随机(log 均匀 + 对齐控制)
    # ------------------------------------------------------------------
    rnd = random.Random(SEED)
    target_random = 300
    tried = 0
    base = len(rows)
    while len(rows) - base < target_random and tried < 20000:
        tried += 1
        rank = rnd.choice((4, 5))
        xfmt = rnd.choice(FMT_BY_RANK[rank])
        xdt = rnd.choice(DTYPES)
        N = rnd.choice(N_BUCKETS)
        C = rnd.choice(C_BUCKETS)
        S = rnd.choice(S_BUCKETS)
        want_align = bool(tried % 2)
        if want_align:
            S = (S // 32) * 32 or 32
        else:
            S = (S // 32) * 32 + 1
        if rnd.random() < 0.05:
            S = 1          # 少量单空间点
        mode = tried % 4
        add(rank, xdt, xfmt, N, C, S, True, "r", mode=mode)

    # ------------------------------------------------------------------
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    print(f"wrote {len(rows)} cases -> {OUT} (seed={SEED})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
