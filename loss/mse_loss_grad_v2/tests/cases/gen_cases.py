#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Mselossgradv2 TTK 用例生成器（R0~R7 硬约束，verification.md §4.1/§4.2 落地）。

产物（写在本目录）：
  mselossgradv2_cases_full.csv   泛化 full 集（kernel 模式，~1000）
  mselossgradv2_geir_cases.csv   GEIR 独立通路集（≥50 + DFX）
  mselossgradv2_aclnn_cases.csv  aclnn 独立通路集（≥50 + DFX）
  mselossgradv2_perf_cases.csv   perf 集（~200）
  data/*.npy                     inf/nan/溢出 DFX 手工输入
  dfx_expect.json                DFX 用例预期判定（错误码/短路语义）

设计要点：
  R0 支持面锚定  dtype 只取 {fp16,fp32,bf16}（def ge::DT_* 权威），rank 0-8，format ND
  R1 轴量级探顶  轴取值覆盖 1..4e6 总量级；split 轴邻域（P=15872/16384 双候选）
  R2 缺省档      reduction 不传（走默认 mean）单独成档
  R3 交互对      dtype × rank × reduction × broadcast 画像式交叉（非 OFAT）
  R4 rank 全区间 0..8 每档有例；rank5-8 用非退化维（tilingKey 1），另配全 1 补位档（key0+delta）
  R5 判据覆盖    aITail==aI（整除）/ !=（带尾）/ 单 tile（k==0 全装下）两侧都有例
  R6 交叉        边界档与 dtype/rank 交叉，不止在默认切片撒点
  R7 派生量      aI 的 sub(<64)/exact(=VL)/tail；aO=1/多；coresTail 0/非0（tile 数模核数）
  独立性         kernel/geir/aclnn 三集 shape 族不相交（kernel 用 2 的幂邻域，
                 geir 用质数族 37/53/101/1031，aclnn 用 26/49/98 族）
"""
import csv
import json
import math
import os
import random

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

TAG = {"float32": "f32", "float16": "f16", "bfloat16": "bf16"}
DTYPES = ["float16", "float32", "bfloat16"]
REDS = ["none", "mean", "sum"]

# UB 派生边界双候选（UB=248KiB→P=15872；UB=256KiB→P=16384），两侧邻域都进目录
P_CAND = [15872, 16384]


def numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def bcast(ps, ls, ds):
    """三 shape 的 numpy broadcast 结果（不可广播返回 None）。"""
    try:
        return tuple(np.broadcast_shapes(ps, ls, ds))
    except ValueError:
        return None


def krow(name, ps, ls, ds, dt, red, remark, ranges="((-2,2),(-2,2),(-2,2))"):
    os_ = bcast(ps, ls, ds)
    assert os_ is not None, f"{name}: 不可广播 {ps} {ls} {ds}"
    attrs = "" if red is None else f"{{'reduction': '{red}'}}"
    return {
        "testcase_name": name,
        "op_name": "mselossgradv2",
        "input_shapes": f"({ps},{ls},{ds})".replace(" ", ""),
        "input_dtypes": f"('{dt}','{dt}','{dt}')",
        "input_formats": "('ND','ND','ND')",
        "output_shapes": f"({os_},)".replace(" ", ""),
        "output_dtypes": f"('{dt}',)",
        "output_formats": "('ND',)",
        "input_data_ranges": ranges,
        "attributes": attrs,
        "is_enabled": "True",
        "remark": remark,
    }


def krow_raw(name, ps, ls, ds, dt, red, remark, out_shape=None):
    """DFX 拒收用：不做 broadcast 断言，输出 desc 用声明值（拒收发生在 tiling/infershape）。"""
    os_ = out_shape if out_shape is not None else (ps or (1,))
    attrs = "" if red is None else f"{{'reduction': '{red}'}}"
    return {
        "testcase_name": name,
        "op_name": "mselossgradv2",
        "input_shapes": f"({ps},{ls},{ds})".replace(" ", ""),
        "input_dtypes": f"('{dt}','{dt}','{dt}')",
        "input_formats": "('ND','ND','ND')",
        "output_shapes": f"({os_},)".replace(" ", ""),
        "output_dtypes": f"('{dt}',)",
        "output_formats": "('ND',)",
        "input_data_ranges": "((-2,2),(-2,2),(-2,2))",
        "attributes": attrs,
        "is_enabled": "True",
        "remark": remark,
    }


def arow(name, ps, ls, ds, dt, red, remark, strides=None, offsets=None, storage=None):
    """aclnn 行：4 张量（predict,label,dout,out）+ reductionOptional 属性。"""
    os_ = bcast(ps, ls, ds)
    assert os_ is not None, f"{name}: 不可广播"
    attrs = "{}" if red is None else f"{{'reductionOptional': '{red}'}}"
    row = {
        "testcase_name": name,
        "api_name": "aclnnMselossgradv2",
        "tensor_view_shapes": f"({ps},{ls},{ds},{os_})".replace(" ", ""),
        "tensor_dtypes": f"('{dt}','{dt}','{dt}','{dt}')",
        "tensor_formats": "('ND','ND','ND','ND')",
        "input_data_ranges": "((-2,2),(-2,2),(-2,2))",
        "attributes": attrs,
        "is_enabled": "True",
        "remark": remark,
    }
    if strides:
        tri_s = (strides, strides, strides) if isinstance(strides, str) else strides
        tri_o = (offsets, offsets, offsets) if isinstance(offsets, int) else offsets
        tri_t = (storage, storage, storage) if isinstance(storage, str) else storage
        row["tensor_view_strides"] = "(" + ",".join("None" if s is None else s for s in tri_s) + ",None)"
        row["tensor_view_offsets"] = "(" + ",".join("None" if o is None else str(o) for o in tri_o) + ",None)"
        row["tensor_storage_shapes"] = "(" + ",".join("None" if t is None else t for t in tri_t) + ",None)"
    return row


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"{path}: {len(rows)} cases")


K_HEADER = ["testcase_name", "op_name", "input_shapes", "input_dtypes", "input_formats",
            "output_shapes", "output_dtypes", "output_formats", "input_data_ranges",
            "attributes", "is_enabled", "remark"]
A_HEADER = ["testcase_name", "api_name", "tensor_view_shapes", "tensor_dtypes", "tensor_formats",
            "tensor_view_strides", "tensor_view_offsets", "tensor_storage_shapes",
            "input_data_ranges", "attributes", "is_enabled", "remark"]

DFX_EXPECT = {}


def expect(name, kind, detail):
    DFX_EXPECT[name] = {"kind": kind, "expect": detail}


# ════════════════════════ 1. 泛化 full 集（kernel） ════════════════════════
def gen_full():
    rows = []
    idx = [0]

    def add(ps, ls, ds, dt, red, remark, name=None, ranges=None):
        idx[0] += 1
        nm = name or f"mseg_k_{idx[0]:04d}_{TAG[dt]}_{remark}"
        rows.append(krow(nm, ps, ls, ds, dt, red, remark, ranges or "((-2,2),(-2,2),(-2,2))"))
        return nm

    # ---- A1. 系统边界：dtype × reduction × 基础 shape 族（含缺省档 R2） ----
    base_shapes = [
        ((), (), ()),                       # rank0 全标量
        ((1,), (1,), (1,)),                 # 单元素
        ((7,), (7,), (7,)),                 # sub-VL（<64）
        ((63,), (63,), (63,)),              # VL-1
        ((64,), (64,), (64,)),              # =VL
        ((65,), (65,), (65,)),              # VL+1
        ((3, 5), (3, 5), (3, 5)),
        ((16, 16), (16, 16), (16, 16)),
        ((1, 100003), (1, 100003), (1, 100003)),  # 极端长宽比（行向量）
        ((100003, 1), (100003, 1), ()),           # 极端长宽比（列向量）+ 标量 dout
    ]
    for ps, ls, ds in base_shapes:
        for dt in DTYPES:
            for red in REDS:
                add(ps, ls, ds, dt, red, "base")
            add(ps, ls, ds, dt, None, "r2default")   # R2 缺省档

    # ---- R7 split 轴邻域（P 双候选，整除/带尾/单 tile） ----
    for P in P_CAND:
        for dt in DTYPES:
            for d in (P - 1, P, P + 1, 2 * P, 2 * P + 37):
                add((d,), (d,), (d,), dt, "mean", f"p{P}_1d")
            # inner=64 → aI=P/64
            aI = P // 64
            for m in (aI - 1, aI, aI + 1, 2 * aI, 2 * aI + 3):
                if m > 0:
                    add((m, 64), (m, 64), (m, 64), dt, "none", f"p{P}_i64")
            # 3D：inner=8*16=128
            aI3 = P // 128
            for m in (aI3, aI3 + 1, 3 * aI3 + 5):
                if m > 0:
                    add((4, m, 128), (4, m, 128), (4, m, 128), dt, "sum", f"p{P}_i128")
    # 全量装得下（k==0 单 tile 分支）：总量 < P 的多维
    for dt in DTYPES:
        add((97, 53), (97, 53), (97, 53), dt, "mean", "single_tile")
        add((31, 41, 12), (31, 41, 12), (31, 41, 12), dt, "none", "single_tile")
    # 超大（多 tile 多核 + RANK>5 软件外循环）
    big = [((1024, 1024), (1024, 1024), (1024, 1024)),
           ((65536, 16), (65536, 16), (65536, 16)),
           ((64, 64, 64, 64), (64, 64, 64, 64), (64, 64, 64, 64)),
           ((1024, 1024), (1024, 1024), ()),
           ((2048, 2048), (2048, 2048), (2048, 2048))]
    for ps, ls, ds in big:
        for dt in DTYPES:
            add(ps, ls, ds, dt, "mean", "big")
            add(ps, ls, ds, dt, "none", "big")

    # ---- A3. R4 rank 全区间（非退化→key1；全1补位→key0+delta） ----
    rank_shapes = [
        ((2, 3, 4, 5, 6), (2, 3, 4, 5, 6), (2, 3, 4, 5, 6)),            # rank5 key1
        ((2, 3, 4, 5, 6), (2, 3, 4, 5, 6), (2, 3, 4, 5, 1)),            # rank5 + 1尾维广播
        ((2, 2, 3, 3, 4, 4), (2, 2, 3, 3, 4, 4), (2, 2, 3, 3, 4, 4)),   # rank6
        ((7, 5, 3, 2, 2, 2, 2, 2), (7, 5, 3, 2, 2, 2, 2, 2), (7, 5, 3, 2, 2, 2, 2, 2)),  # rank8
        ((3, 4, 5, 6, 7, 8, 9, 10), (3, 4, 5, 6, 7, 8, 9, 10), (3, 4, 5, 6, 7, 8, 9, 10)),
        ((1, 1, 2, 3, 1, 1, 1, 1), (1, 1, 2, 3, 1, 1, 1, 1), (1, 1, 2, 3, 1, 1, 1, 1)),  # 全1补位→key0
        ((1, 1, 1, 1, 1, 1, 1, 5), (1, 1, 1, 1, 1, 1, 1, 5), (1, 1, 1, 1, 1, 1, 1, 5)),
        ((1, 2), (1, 2), (1, 2)),                                        # rank2
        ((1, 1, 1), (1, 1, 1), (1, 1, 1)),                               # 全1 rank3
    ]
    for ps, ls, ds in rank_shapes:
        for dt in DTYPES:
            for red in ("none", "mean", "sum"):
                add(ps, ls, ds, dt, red, "rank")

    # ---- A4. broadcast 画像（R3 交互对：谁广播 × 哪根轴 × dtype） ----
    brc = [
        ((3, 4), (3, 4), ()),                    # dout 标量
        ((3, 4), (3, 4), (1,)),                  # dout 单元素向量
        ((3, 4), (3, 4), (1, 4)),                # dout 行广播
        ((3, 4), (3, 4), (3, 1)),                # dout 列广播
        ((3, 4), (1, 4), (3, 4)),                # label 行广播
        ((3, 4), (3, 1), (3, 4)),                # label 列广播
        ((3, 4), (4,), (3, 1)),                  # label 尾维 + dout 列
        ((2, 3, 4), (2, 1, 4), (1, 3, 1)),       # 三方各广播一根轴
        ((2, 1, 4), (2, 3, 1), (1, 1, 4)),
        ((5,), (1,), ()),                        # 1D 混合
        ((1,), (7,), (1,)),                      # 互为广播
        ((8, 1, 6, 1), (1, 5, 1, 4), (8, 5, 6, 4)),  # 4D 逐轴
    ]
    for ps, ls, ds in brc:
        for dt in DTYPES:
            add(ps, ls, ds, dt, "mean", "brc")
        add(ps, ls, ds, "float32", "none", "brc")
        add(ps, ls, ds, "float32", "sum", "brc")

    # ---- 空tensor 正向档（全轴枚举：各轴单独 0 / 多轴 0 / 1D 0） ----
    empties = [
        ((0, 3), (0, 3), (0, 3)),
        ((3, 0), (3, 0), (3, 0)),
        ((0,), (0,), (0,)),
        ((0, 0), (0, 0), (0, 0)),
        ((2, 0, 3), (2, 0, 3), (2, 0, 3)),
        ((0, 3), (0, 1), (0, 3)),                # 空维上广播
        ((1, 6), (0, 6), (0, 6)),                # 仅 predict 单行非空，label/dout 空
        ((1, 6), (1, 6), (0, 6)),                # 仅 dout 空
    ]
    for ps, ls, ds in empties:
        for dt in DTYPES:
            add(ps, ls, ds, dt, "mean", "empty_ok")
        add(ps, ls, ds, "float32", "none", "empty_ok")

    # ---- A6. 随机主体（seed=case 序号可复现，广撒） ----
    rng = random.Random(42)
    def rand_shape(r, budget):
        if r == 0:
            return ()
        dims = []
        left = budget
        for i in range(r):
            lo, hi = (1, 3) if i == r - 1 else (1, 64)
            d = rng.randint(lo, hi)
            dims.append(d)
        # 总量控制在 ~2e6 内：超标就压缩
        while numel(dims) > budget and any(d > 1 for d in dims):
            for j in range(len(dims)):
                if dims[j] > 2:
                    dims[j] = max(1, dims[j] // 2)
                    break
        return tuple(dims)

    patterns = ["same", "dout_scalar", "dout_row", "label_row", "mid1", "mixed"]
    for i in range(640):
        dt = DTYPES[i % 3]
        red = [None, "none", "mean", "sum"][i % 4]
        r = rng.randint(0, 8)
        ps = rand_shape(r, 2_000_000)
        pat = patterns[rng.randrange(len(patterns))]
        if pat == "same" or r == 0:
            ls, ds = ps, ps
        elif pat == "dout_scalar":
            ls, ds = ps, ()
        elif pat == "dout_row":
            ls = ps
            ds = (1,) + ps[1:] if r >= 1 else ()
        elif pat == "label_row":
            ls = (1,) + ps[1:] if r >= 1 else ps
            ds = ps
        elif pat == "mid1":
            ls = tuple(1 if (j == 1 and d != 1) else d for j, d in enumerate(ps))
            ds = ps
        else:
            ls = tuple(1 if (j % 2 == 1 and d != 1) else d for j, d in enumerate(ps))
            ds = tuple(1 if (j % 3 == 2 and d != 1) else d for j, d in enumerate(ps))
        if bcast(ps, ls, ds) is None:
            ls, ds = ps, ps
        add(ps, ls, ds, dt, red, f"rand{pat}")

    # ---- A7. kernel DFX：负向拒收 + 特值正向 ----
    idx[0] += 1
    d1 = f"mseg_k_{idx[0]:04d}_f32_dfx_brc_conflict"
    rows.append(krow_raw(d1, (2, 3), (2, 4), (2, 3), "float32", "mean", "dfx_brc_conflict"))
    expect(d1, "reject", "broadcast 冲突，tiling GRAPH_FAILED")
    idx[0] += 1
    d2 = f"mseg_k_{idx[0]:04d}_f32_dfx_rank9"
    rows.append(krow_raw(d2, (1,) * 9, (1,) * 9, (1,) * 9, "float32", "mean", "dfx_rank9"))
    expect(d2, "reject", "rank=9 超限，tiling GRAPH_FAILED")
    idx[0] += 1
    d3 = f"mseg_k_{idx[0]:04d}_f32_dfx_bad_reduction"
    rows.append(krow_raw(d3, (3, 3), (3, 3), (3, 3), "float32", "avg", "dfx_bad_reduction"))
    expect(d3, "reject", "reduction 非法，tiling GRAPH_FAILED")

    # 特值正向（manual npy）
    os.makedirs(DATA_DIR, exist_ok=True)
    def save(arr, nm):
        p = os.path.join(DATA_DIR, nm)
        np.save(p, arr)
        return p

    def manual(idx_, dt, tag, pnp, lnp, dnp, remark, ranges):
        idx[0] += 1
        nm = f"mseg_k_{idx[0]:04d}_{TAG[dt]}_dfx_{tag}"
        os_ = bcast(pnp.shape, lnp.shape, dnp.shape)
        paths = (save(pnp, f"{tag}_predict.npy"), save(lnp, f"{tag}_label.npy"),
                 save(dnp, f"{tag}_dout.npy"))
        row = krow(nm, tuple(pnp.shape), tuple(lnp.shape), tuple(dnp.shape), dt,
                   "mean", f"dfx_{remark}", ranges)
        row["manual_input_binaries"] = str(paths)
        # manual 列插到 is_enabled 前
        rows.append(row)
        expect(nm, "pass_special", "特值传播，golden 与 kernel 同口径")
        return nm

    p8 = np.array([0.5, -1.0, 2.0, 0.0, 3.5, -0.25, 1.0, -2.0], dtype=np.float32)
    l8 = np.array([0.25, -0.5, 1.0, 0.0, -3.0, 0.5, -1.0, 2.0], dtype=np.float32)
    d8 = np.array([1.0, 0.5, -2.0, 3.0, 0.0, 1.5, -0.5, 1.0], dtype=np.float32)
    pn = p8.copy(); pn[3] = np.nan
    manual(0, "float32", "nanp", pn, l8, d8, "nan_prop", "((-2,2),(-2,2),(-2,2))")
    pi = np.array([np.inf], dtype=np.float32)
    li = np.array([-np.inf], dtype=np.float32)
    di = np.array([2.0], dtype=np.float32)
    manual(0, "float32", "infpair", pi, li, di, "inf_minus_inf", "((-2,2),(-2,2),(-2,2))")
    manual(0, "float32", "allzero", np.zeros(4, dtype=np.float32),
           np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32), "all_zero", "((-2,2),(-2,2),(-2,2))")
    p16 = np.full(2, 60000.0, dtype=np.float16)
    l16 = np.full(2, -60000.0, dtype=np.float16)
    d16 = np.full(2, 60000.0, dtype=np.float16)
    manual(0, "float16", "fp16ovf", p16, l16, d16, "fp16_overflow", "((-2,2),(-2,2),(-2,2))")

    return rows


# ════════════════════════ 2. GEIR 独立集 ════════════════════════
def gen_geir():
    rows = []
    idx = [0]

    def add(ps, ls, ds, dt, red, remark, name=None):
        idx[0] += 1
        nm = name or f"mseg_g_{idx[0]:04d}_{TAG[dt]}_{remark}"
        rows.append(krow(nm, ps, ls, ds, dt, red, remark))
        return nm

    # 质数族 shape（与 kernel 集不相交）
    grid = [
        ((), (), ()),
        ((37,), (37,), (37,)),
        ((37, 53), (37, 53), (37, 53)),
        ((37, 53), (37, 53), ()),
        ((37, 53), (37, 53), (1, 53)),
        ((37, 53), (1, 53), (37, 53)),
        ((37, 1), (1, 53), (37, 53)),
        ((1031,), (1031,), (1031,)),
        ((2, 3, 5, 7, 11), (2, 3, 5, 7, 11), (2, 3, 5, 7, 11)),
        ((2, 3, 5, 7, 11), (2, 3, 5, 7, 11), (2, 3, 5, 7, 1)),
        ((1, 3, 5, 7, 11, 13, 1, 1), (1, 3, 5, 7, 11, 13, 1, 1), (1, 3, 5, 7, 11, 13, 1, 1)),
        ((3, 1, 1), (1, 3, 1), (1, 1, 3)),
        ((149, 1), (1, 149), (149, 149)),
        ((307, 409), (307, 409), (307, 409)),
        ((307, 409), (307, 409), ()),
        ((997, 1, 13), (1, 31, 13), (997, 31, 13)),
        ((0, 5), (0, 5), (0, 5)),
        ((5, 0), (5, 0), (5, 0)),
        ((0,), (0,), (0,)),
        ((0, 0, 0), (0, 0, 0), (0, 0, 0)),
    ]
    for ps, ls, ds in grid:
        for dt in DTYPES:
            for red in REDS:
                add(ps, ls, ds, dt, red, "grid")
    for ps, ls, ds in grid:
        add(ps, ls, ds, "float32", None, "r2default")
        add(ps, ls, ds, "float16", None, "r2default")

    # DFX（infershape 拒收路径）
    idx[0] += 1
    d1 = f"mseg_g_{idx[0]:04d}_f32_dfx_brc_conflict"
    rows.append(krow_raw(d1, (37, 53), (37, 54), (37, 53), "float32", "mean", "dfx_brc_conflict"))
    expect(d1, "reject", "GEIR InferShape broadcast 冲突 GRAPH_FAILED")
    idx[0] += 1
    d2 = f"mseg_g_{idx[0]:04d}_f32_dfx_rank9"
    rows.append(krow_raw(d2, (1,) * 9, (1,) * 9, (1,) * 9, "float32", "mean", "dfx_rank9"))
    expect(d2, "reject", "rank=9 拒收")
    idx[0] += 1
    d3 = f"mseg_g_{idx[0]:04d}_f32_dfx_bad_reduction"
    rows.append(krow_raw(d3, (7, 7), (7, 7), (7, 7), "float32", "avg", "dfx_bad_reduction"))
    expect(d3, "reject", "reduction 非法（reduction/reductionOptional 双槽校验）")

    # 输出 desc 与 broadcast 不一致 → InferShape declared-mismatch 拒收：
    # TTK GEIR 会按 golden 的 broadcast 形状构图，此处用「label 广播使输出大于 predict」
    # 的正向例已覆盖；declared-mismatch 需要手工构错 desc，TTK 无法表达，记入 C++ GE 腿。
    return rows


# ════════════════════════ 3. aclnn 独立集 ════════════════════════
def gen_aclnn():
    rows = []
    idx = [0]

    def add(ps, ls, ds, dt, red, remark, strides=None, offsets=None, storage=None):
        idx[0] += 1
        nm = f"msea_a_{idx[0]:04d}_{TAG[dt]}_{remark}"
        rows.append(arow(nm, ps, ls, ds, dt, red, remark, strides, offsets, storage))
        return nm

    grid = [
        ((), (), ()),
        ((26,), (26,), (26,)),
        ((26, 49), (26, 49), (26, 49)),
        ((26, 49), (26, 49), ()),
        ((26, 49), (26, 49), (1, 49)),
        ((26, 49), (26, 49), (26, 1)),
        ((26, 49), (1, 49), (26, 49)),
        ((98, 1), (1, 98), (98, 98)),
        ((2, 3, 4, 5, 6, 7), (2, 3, 4, 5, 6, 7), (2, 3, 4, 5, 6, 7)),
        ((2, 3, 4, 5, 6, 7), (2, 3, 4, 5, 6, 7), (2, 3, 4, 5, 6, 1)),
        ((1, 2, 3, 4, 5, 6, 7, 8), (1, 2, 3, 4, 5, 6, 7, 8), (1, 2, 3, 4, 5, 6, 7, 8)),
        ((499, 2), (499, 2), (499, 2)),
        ((4096, 512), (4096, 512), (4096, 512)),
        ((4096, 512), (4096, 512), ()),
        ((0, 26), (0, 26), (0, 26)),
        ((26, 0), (26, 0), (26, 0)),
        ((0,), (0,), (0,)),
        ((0, 0), (0, 0), (0, 0)),
        ((98, 0, 7), (98, 0, 7), (98, 0, 7)),
        ((64, 64), (64, 64), (64, 64)),
    ]
    for ps, ls, ds in grid:
        for dt in DTYPES:
            for red in REDS:
                add(ps, ls, ds, dt, red, "grid")
    for ps, ls, ds in grid:
        # aclnn ABI 的 char* reductionOptional 是位置参数，CSV 层无法"不传"；
        # 缺省语义（nullptr→mean）由 C++ aclnn 测试程序覆盖，此处显式传默认值。
        add(ps, ls, ds, "float32", "mean", "r2default_mean")

    # 非连续输入（L2 Contiguous + ViewCopy 路径）：视图 (26,49)，存储 (49,98)
    for dt in DTYPES:
        add((26, 49), (26, 49), (26, 49), dt, "mean", "noncontig",
            strides="(98,1)", offsets=0, storage="(49,98)")
        add((26, 49), (26, 49), (), dt, "sum", "noncontig_doutsq",
            strides=("(98,1)", "(98,1)", None), offsets=(13, 13, None),
            storage=("(49,98)", "(49,98)", None))

    # DFX：dtype 不一致 / out shape 不符 / rank9 / reduction 越界（aclnn int64 形态 0/1/2 之外）
    nm = f"msea_a_{idx[0]+1:04d}_dfx_dtype_mix"
    idx[0] += 1
    rows.append({
        "testcase_name": nm, "api_name": "aclnnMselossgradv2",
        "tensor_view_shapes": "((26,49),(26,49),(26,49),(26,49))",
        "tensor_dtypes": "('float16','float32','float16','float16')",
        "tensor_formats": "('ND','ND','ND','ND')",
        "input_data_ranges": "((-2,2),(-2,2),(-2,2))",
        "attributes": "{'reductionOptional': 'mean'}", "is_enabled": "True",
        "remark": "dfx_dtype_mix"})
    expect(nm, "reject", "dtype 不一致 → ACLNN_ERR_PARAM_INVALID(161002)")

    nm = f"msea_a_{idx[0]+1:04d}_dfx_out_shape"
    idx[0] += 1
    rows.append({
        "testcase_name": nm, "api_name": "aclnnMselossgradv2",
        "tensor_view_shapes": "((26,49),(26,49),(26,49),(26,50))",
        "tensor_dtypes": "('float32','float32','float32','float32')",
        "tensor_formats": "('ND','ND','ND','ND')",
        "input_data_ranges": "((-2,2),(-2,2),(-2,2))",
        "attributes": "{'reductionOptional': 'mean'}", "is_enabled": "True",
        "remark": "dfx_out_shape"})
    expect(nm, "reject", "out shape 与 broadcast 不符 → 161002")

    nm = f"msea_a_{idx[0]+1:04d}_dfx_rank9"
    idx[0] += 1
    rows.append({
        "testcase_name": nm, "api_name": "aclnnMselossgradv2",
        "tensor_view_shapes": "((1,1,1,1,1,1,1,1,1),(1,1,1,1,1,1,1,1,1),(1,1,1,1,1,1,1,1,1),(1,1,1,1,1,1,1,1,1))",
        "tensor_dtypes": "('float32','float32','float32','float32')",
        "tensor_formats": "('ND','ND','ND','ND')",
        "input_data_ranges": "((-2,2),(-2,2),(-2,2))",
        "attributes": "{'reductionOptional': 'mean'}", "is_enabled": "True",
        "remark": "dfx_rank9"})
    expect(nm, "reject", "rank=9 超过 MAX_DIM_LEN=8 → 161002")

    nm = f"msea_a_{idx[0]+1:04d}_dfx_bad_reduction"
    idx[0] += 1
    rows.append({
        "testcase_name": nm, "api_name": "aclnnMselossgradv2",
        "tensor_view_shapes": "((26,49),(26,49),(26,49),(26,49))",
        "tensor_dtypes": "('float32','float32','float32','float32')",
        "tensor_formats": "('ND','ND','ND','ND')",
        "input_data_ranges": "((-2,2),(-2,2),(-2,2))",
        "attributes": "{'reductionOptional': 'avg'}", "is_enabled": "True",
        "remark": "dfx_bad_reduction"})
    expect(nm, "reject", "reduction='avg' 非法 → 161002")

    nm = f"msea_a_{idx[0]+1:04d}_dfx_brc_conflict"
    idx[0] += 1
    rows.append({
        "testcase_name": nm, "api_name": "aclnnMselossgradv2",
        "tensor_view_shapes": "((26,49),(26,50),(26,49),(26,49))",
        "tensor_dtypes": "('float32','float32','float32','float32')",
        "tensor_formats": "('ND','ND','ND','ND')",
        "input_data_ranges": "((-2,2),(-2,2),(-2,2))",
        "attributes": "{'reductionOptional': 'mean'}", "is_enabled": "True",
        "remark": "dfx_brc_conflict"})
    expect(nm, "reject", "broadcast 冲突 → 161002")

    # int64 形态的非法值（越界 [0,2]）——attributes 传 int
    nm = f"msea_a_{idx[0]+1:04d}_dfx_red_int_oob"
    idx[0] += 1
    rows.append({
        "testcase_name": nm, "api_name": "aclnnMselossgradv2",
        "tensor_view_shapes": "((26,49),(26,49),(26,49),(26,49))",
        "tensor_dtypes": "('float32','float32','float32','float32')",
        "tensor_formats": "('ND','ND','ND','ND')",
        "input_data_ranges": "((-2,2),(-2,2),(-2,2))",
        "attributes": "{'reductionOptional': 5}", "is_enabled": "True",
        "remark": "dfx_red_int_oob"})
    expect(nm, "reject", "reduction int64 越界 [0,2] → 161002")

    return rows


# ════════════════════════ 4. perf 集（kernel 模式 ~200） ════════════════════════
def gen_perf():
    rows = []
    idx = [0]

    def add(ps, ls, ds, dt, red):
        idx[0] += 1
        nm = f"msep_{idx[0]:04d}_{TAG[dt]}_{red}"
        rows.append(krow(nm, ps, ls, ds, dt, red, "perf"))

    sizes = [
        (64,), (1024,), (15872,), (65536,), (262144,), (1048576,), (4194304,),
        (64, 64), (256, 256), (1024, 1024), (2048, 2048),
        (1, 65536), (65536, 1), (128, 1024), (1024, 128),
        (8, 8, 8, 8), (16, 16, 64), (64, 8, 32, 16),
        (2, 3, 128, 256), (256, 1, 128, 32),
    ]
    for ps in sizes:
        for dt in DTYPES:
            add(ps, ps, ps, dt, "mean")
            add(ps, ps, ps, dt, "none")
        add(ps, ps, (), "float32", "mean")     # dout 标量广播形态
        add(ps, ps, (), "float16", "sum")
        add(tuple(1 if j == 0 else d for j, d in enumerate(ps)), ps, ps, "bfloat16", "mean")  # label 广播形态
    return rows


def main():
    full = gen_full()
    geir = gen_geir()
    aclnn = gen_aclnn()
    perf = gen_perf()

    write_csv(os.path.join(HERE, "mselossgradv2_cases_full.csv"), K_HEADER + ["manual_input_binaries"], full)
    write_csv(os.path.join(HERE, "mselossgradv2_geir_cases.csv"), K_HEADER + ["manual_input_binaries"], geir)
    write_csv(os.path.join(HERE, "mselossgradv2_aclnn_cases.csv"), A_HEADER, aclnn)
    write_csv(os.path.join(HERE, "mselossgradv2_perf_cases.csv"), K_HEADER, perf)

    with open(os.path.join(HERE, "dfx_expect.json"), "w") as f:
        json.dump(DFX_EXPECT, f, ensure_ascii=False, indent=1)

    # 覆盖审计输出
    def audit(rows, label):
        from collections import Counter
        c = Counter()
        for r in rows:
            rm = r.get("remark", "")
            for key in ("r2default", "rank", "brc", "empty_ok", "dfx", "rand", "base", "big", "single_tile", "perf", "noncontig"):
                if key in rm:
                    c[key] += 1
            dt_hit = [k for k, v in TAG.items() if v in r["testcase_name"]]
            if dt_hit:
                c[f"dtype_{dt_hit[0]}"] += 1
        print(f"[audit] {label}: total={len(rows)} {dict(c)}")

    audit(full, "full")
    audit(geir, "geir")
    audit(aclnn, "aclnn")
    audit(perf, "perf")


if __name__ == "__main__":
    main()
