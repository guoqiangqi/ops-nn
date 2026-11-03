# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""MaskedFillRange kernel — PyPTO-Pro (OPC) edition for ops-nn.

区间条件填充算子（ST-golden 语义，验收基准见需求 SE 分析）：

    y[r, j] = value[i]  取满足 start[i, b] <= j < end[i, b] 的最大轮次 i
    y[r, j] = x[r, j]   无任何轮次覆盖

b 为行 r 所属 batch（b = r // repeat）。多轮按升序覆盖，后轮胜出；区间外元素
比特级保留 x。host tiling 负责把 1D/2D/3D + axis 折叠成 [rows, cols] 行视图
与本 kernel 的 repeat/batches 元数据（axis==1 通道语义在 host 侧按物理布局
扁平化为 [N, C*D] 视图 + chanD/chanB 坐标域映射，kernel 内完成域转换），
kernel 只做行级填充。

OPC 形态约定（区别于在线 JIT 版）：
  * 参数顺序 inputs -> outputs -> workspace -> tiling；全部用 pl.Ptr，
    形状/轮次等运行期值放入 TilingData（AddExamplePypto 同款约定）。
  * Dtype 特化通过 TilingKey（0=FP32 1=FP16 2=INT32 3=INT8）在 kernel 内
    选择 dtype 常量，host 侧 GET_TPL_TILING_KEY 传入。
  * Win 同在线版：1 = 32-bit lane 的向量比较域（FP32/INT32，且 rounds*batches
    <= 64 时 host 才选择）；0 = 数据 dtype 粒度的 count 前缀掩码域（其余情形）。

窗口掩码构造与在线版一致（references/api/vf.md 的掩码粒度契约）：
  * Win=1：整 tile 单次 VF 调用，arange 列坐标 + 链式向量比较 + gather 提取
    每轮 s/e/v，寄存器累积，每 64-lane chunk 一次 load/store，无 mem_bar。
  * Win=0：JIT 标量边界（getval）+ update_mask 前缀窗口 prefix(el)&~prefix(sl)
    + vf.select；INT8 整 tile/轮、FP16 每 chunk 两种粒度（按 key 常量折叠，
    各取实测更快者）；跨 VF 调用的同 tile 读写由 tile group auto_mutex 排序。

资源：UB 峰值 = 2*TILE_D*elem（双缓冲数据 tile，TILE_D=16384）+ 3*TILE_R*4
（start/end/value 常驻元数据 tile，TILE_R=128 轮容量）≤ 135168B，低于规范化
262144B Vec 容量；无 L1/L0/Acc、无 GM workspace（workspace 指针仅为 OPC
参数序保留，本算子不使用）。
"""

from dataclasses import dataclass

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf
from pypto_pro.runtime.tilingkey import TilingKeyField


# ================================================================
#  Tiling data — host 侧 MaskedFillRangeTilingData 与之一一对应
# ================================================================
@dataclass
class MaskedFillRangeTiling:
    rows: int        # 行视图行数（3D 为 N*C；axis==1 扁平化后为 N）
    cols: int        # 行视图列数（填充维长度；axis==1 扁平化后为 C*D）
    rounds: int      # 填充轮数（axis==1 扁平化后为 num*B 个 flat 轮）
    batches: int     # start/end 第二维有效批数 B（axis==1 折叠为 1）
    repeat: int      # 每 batch 覆盖的 kernel 行数（行 r -> 批 b = r // repeat）
    chanD: int       # 窗口比较域 -> 扁平列域缩放（axis==1 时为 D，其余恒 1）
    chanB: int       # 内层窗口遍历宽度（axis==1 时为 B 做通道并集，其余恒 1）


# ================================================================
#  TilingKey — Dtype(bit1-0) + Win(bit2)
# ================================================================
class MaskedFillRangeTilingKey:
    Dtype = TilingKeyField(bits=2, values=[0, 1, 2, 3])
    Win = TilingKeyField(bits=1, values=[0, 1])


# 数据 tile 宽度（元素数，静态容量）与常驻元数据轮容量
_TILE_D = 16384
_TILE_R = 128


@pl.vector_function
def _fill_tile_cmp(
    data,     # [1, TILE_D] data tile, dtype == Dtype（32-bit lane 域）
    starts,   # [1, TILE_R] int32 tile：lane k = flat start[k]，k < rounds*batches
    ends,     # [1, TILE_R] int32 tile
    values,   # [1, TILE_R] tile，dtype == Dtype：lane i = value[i]
    cols: pl.DT_INT64,
    rounds: pl.DT_INT64,
    base: pl.DT_INT64,
    batches: pl.DT_INT64,
    b: pl.DT_INT64,
    chanD: pl.DT_INT64,
    chanB: pl.DT_INT64,
):
    """Win=1 体：int32 域链式向量比较窗口，寄存器累积。

    host（masked_fill_range_tiling.cpp 的 win 选择）只在数据 lane 为 32-bit
    （FP32/INT32）且 rounds*batches <= 64 时选择本路径，因此本体只实现 32-bit
    域，FP16/INT8 特化编译为空体：reg→reg gather 要求 index 位宽与 src 一致
    且为无符号（DT_UINT8/16/32，见 pypto gather.md 约束表），value gather 的
    src 为数据 dtype，16/8-bit 数据无法与 32-bit 比较域统一。

    axis==1（chanD=D>1）时列坐标在扁平 C*D 域、窗口 s/e 在通道域：kpos =
    floor(gcol/D) 把列坐标折回通道域再比较，floor(j/D) ∈ [s, e) ⟺ j ∈
    [s*D, e*D)，越界/空窗由比较链天然处理（kpos >= 0），无需 clamp 也无
    int32 溢出。value 索引恒为外层原轮 i；内层 j ∈ [0, chanB) 遍历该轮全部
    B 个窗口（通道并集，chanB=1 时 j 恒 0 即普通路径），flat 索引
    (i, j) = i*batches + b + j 保持后轮胜出。

    JIT 调用方只在 covered（b < batches）行上调用；单个元数据寄存器（64 条
    int32 lane）容纳全部 flat 元数据。"""
    if Dtype in (0, 2):  # noqa: F821 (Dtype injected by the tiling key)
        if Dtype == 0:  # noqa: F821
            lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        else:
            lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
        lane32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
        lanes = 64
        s_all = vf.load_align(starts, 0)
        e_all = vf.load_align(ends, 0)
        v_all = vf.load_align(values, 0)
        dreg = vf.full(chanD, lane32, dtype=pl.DT_INT32)
        for col in pl.range(0, cols, lanes):
            acc = vf.load_align(data, [0, col])
            gcol = vf.arange(base + col, dtype=pl.DT_INT32)
            # 列坐标从扁平域折回窗口比较域（chanD=1 恒等）：axis==1 时
            # floor(j/D) ∈ [s, e) ⟺ j ∈ [s*D, e*D)
            kpos = vf.div(gcol, dreg, lane32)
            for i in pl.range(0, rounds, 1):
                idx_v = vf.full(i, lane32, dtype=pl.DT_UINT32)
                v_b = vf.gather(v_all, idx_v)
                for j in pl.range(0, chanB, 1):
                    # 索引位宽与 src（int32/数据 dtype，均 32-bit）一致且无符号
                    idx = vf.full(i * batches + b + j, lane32, dtype=pl.DT_UINT32)
                    s_b = vf.gather(s_all, idx)
                    e_b = vf.gather(e_all, idx)
                    window = vf.ge(kpos, s_b, lane32)
                    window = vf.lt(kpos, e_b, window)
                    acc = vf.select(v_b, acc, window)
            vf.store_align(data, acc, lane, [0, col])


@pl.vector_function
def _fill_round_chunks(
    data,          # [1, TILE_D] data tile（当前行块）
    s: pl.DT_INT64,
    e: pl.DT_INT64,
    v: pl.DT_FP32,
    v_i: pl.DT_INT64,
    cols: pl.DT_INT64,
    base: pl.DT_INT64,
):
    """Win=0 体（INT8 粒度）：一轮铺满 tile 的全部原生 lane chunk。

    JIT 调用方按轮传入标量边界；每个 chunk 区域在本体内只 load/store 各一次
    （无同区域 store->load），跨轮次顺序由 tile group（auto_mutex）在 VF 调用
    之间保证，无需 mem_bar。窗口 = prefix(el) & ~prefix(sl)，以数据 dtype 的
    lane 粒度计数（update_mask 计数语义）。v 为填充值标量（INT32 走 v_i 的
    int64 精确路径，其余 dtype 的 getval 提升均无损）。"""
    if Dtype == 0:  # noqa: F821
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    elif Dtype == 1:  # noqa: F821
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    elif Dtype == 2:  # noqa: F821
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    else:
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT8)
    if Dtype in (0, 2):  # noqa: F821
        lanes = 64
    elif Dtype == 1:  # noqa: F821
        lanes = 128
    else:
        lanes = 256
    if Dtype == 2:  # noqa: F821
        vreg = vf.full(v_i, lane, dtype=pl.DT_INT32)
    elif Dtype == 0:  # noqa: F821
        vreg = vf.full(v, lane, dtype=pl.DT_FP32)
    elif Dtype == 1:  # noqa: F821
        vreg = vf.full(v, lane, dtype=pl.DT_FP16)
    else:
        vreg = vf.full(v, lane, dtype=pl.DT_INT8)
    for col in pl.range(0, cols, lanes):
        active = pl.min(cols - col, lanes)
        acc = vf.load_align(data, [0, col])
        sl = pl.max(s - base - col, 0)
        el = pl.min(e - base - col, active)
        el = pl.max(el, 0)
        if Dtype == 0:  # noqa: F821
            below_start = vf.update_mask(sl, dtype=pl.DT_FP32)
        elif Dtype == 1:  # noqa: F821
            below_start = vf.update_mask(sl, dtype=pl.DT_FP16)
        elif Dtype == 2:  # noqa: F821
            below_start = vf.update_mask(sl, dtype=pl.DT_INT32)
        else:
            below_start = vf.update_mask(sl, dtype=pl.DT_INT8)
        below_start = vf.not_(below_start, lane)
        if Dtype == 0:  # noqa: F821
            below_end = vf.update_mask(el, dtype=pl.DT_FP32)
        elif Dtype == 1:  # noqa: F821
            below_end = vf.update_mask(el, dtype=pl.DT_FP16)
        elif Dtype == 2:  # noqa: F821
            below_end = vf.update_mask(el, dtype=pl.DT_INT32)
        else:
            below_end = vf.update_mask(el, dtype=pl.DT_INT8)
        window = vf.and_(below_end, below_start, lane)
        acc = vf.select(vreg, acc, window)
        vf.store_align(data, acc, lane, [0, col])


@pl.vector_function
def _fill_one_chunk(
    data,          # [1, TILE_D] data tile
    s: pl.DT_INT64,
    e: pl.DT_INT64,
    v: pl.DT_FP32,
    v_i: pl.DT_INT64,
    cols: pl.DT_INT64,
    col: pl.DT_INT64,
    base: pl.DT_INT64,
):
    """Win=0 体（FP16 粒度）：一轮只铺一个 chunk 区域。

    单次 load + 单次 store；跨调用顺序由 tile group 保证。窗口语义与
    _fill_round_chunks 完全一致。"""
    if Dtype == 0:  # noqa: F821
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    elif Dtype == 1:  # noqa: F821
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    elif Dtype == 2:  # noqa: F821
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    else:
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT8)
    if Dtype in (0, 2):  # noqa: F821
        lanes = 64
    elif Dtype == 1:  # noqa: F821
        lanes = 128
    else:
        lanes = 256
    active = pl.min(cols, lanes)
    acc = vf.load_align(data, [0, col])
    sl = pl.max(s - base, 0)
    el = pl.min(e - base, active)
    el = pl.max(el, 0)
    if Dtype == 0:  # noqa: F821
        below_start = vf.update_mask(sl, dtype=pl.DT_FP32)
    elif Dtype == 1:  # noqa: F821
        below_start = vf.update_mask(sl, dtype=pl.DT_FP16)
    elif Dtype == 2:  # noqa: F821
        below_start = vf.update_mask(sl, dtype=pl.DT_INT32)
    else:
        below_start = vf.update_mask(sl, dtype=pl.DT_INT8)
    below_start = vf.not_(below_start, lane)
    if Dtype == 0:  # noqa: F821
        below_end = vf.update_mask(el, dtype=pl.DT_FP32)
    elif Dtype == 1:  # noqa: F821
        below_end = vf.update_mask(el, dtype=pl.DT_FP16)
    elif Dtype == 2:  # noqa: F821
        below_end = vf.update_mask(el, dtype=pl.DT_INT32)
    else:
        below_end = vf.update_mask(el, dtype=pl.DT_INT8)
    window = vf.and_(below_end, below_start, lane)
    if Dtype == 2:  # noqa: F821
        vreg = vf.full(v_i, lane, dtype=pl.DT_INT32)
    elif Dtype == 0:  # noqa: F821
        vreg = vf.full(v, lane, dtype=pl.DT_FP32)
    elif Dtype == 1:  # noqa: F821
        vreg = vf.full(v, lane, dtype=pl.DT_FP16)
    else:
        vreg = vf.full(v, lane, dtype=pl.DT_INT8)
    acc = vf.select(vreg, acc, window)
    vf.store_align(data, acc, lane, [0, col])


@pl.jit(auto_mutex=True, tiling_key=MaskedFillRangeTilingKey)
def masked_fill_range(
    x_ptr: pl.Ptr[pl.DT_UINT8],
    start_ptr: pl.Ptr[pl.DT_INT32],
    end_ptr: pl.Ptr[pl.DT_INT32],
    value_ptr: pl.Ptr[pl.DT_UINT8],
    y_ptr: pl.Ptr[pl.DT_UINT8],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: MaskedFillRangeTiling,
):
    # 行唯一 writer：grid-stride 行分配，任何 shape 免跨核同步（老 tik 实现的
    # GM barrier 兜底在此框架下消除）。
    if Dtype == 0:  # noqa: F821
        dtype = pl.DT_FP32
    elif Dtype == 1:  # noqa: F821
        dtype = pl.DT_FP16
    elif Dtype == 2:  # noqa: F821
        dtype = pl.DT_INT32
    else:
        dtype = pl.DT_INT8
    if Dtype in (0, 2):  # noqa: F821
        elem = 4
    elif Dtype == 1:  # noqa: F821
        elem = 2
    else:
        elem = 1
    x = pl.make_tensor(x_ptr, [tiling.rows, tiling.cols], dtype=dtype)
    y = pl.make_tensor(y_ptr, [tiling.rows, tiling.cols], dtype=dtype)
    starts_t = pl.make_tensor(
        start_ptr, [tiling.rounds * tiling.batches], dtype=pl.DT_INT32
    )
    ends_t = pl.make_tensor(
        end_ptr, [tiling.rounds * tiling.batches], dtype=pl.DT_INT32
    )
    values_t = pl.make_tensor(value_ptr, [tiling.rounds], dtype=dtype)
    data_type = pl.TileType(
        shape=[1, _TILE_D], dtype=dtype, target_memory=pl.MemorySpace.Vec
    )
    meta_type = pl.TileType(
        shape=[1, _TILE_R], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
    )
    data_group = pl.make_tile_group(
        type=data_type, addrs=0x0, mutex_ids="auto", depth=2
    )
    start_group = pl.make_tile_group(
        type=meta_type, addrs=2 * _TILE_D * elem, mutex_ids="auto", depth=1
    )
    end_group = pl.make_tile_group(
        type=meta_type,
        addrs=2 * _TILE_D * elem + _TILE_R * 4,
        mutex_ids="auto",
        depth=1,
    )
    val_group = pl.make_tile_group(
        type=pl.TileType(
            shape=[1, _TILE_R], dtype=dtype, target_memory=pl.MemorySpace.Vec
        ),
        addrs=2 * _TILE_D * elem + 2 * _TILE_R * 4,
        mutex_ids="auto",
        depth=1,
    )
    with pl.section_vector():
        start_tile = start_group.current()
        end_tile = end_group.current()
        val_tile = val_group.current()
        # 常驻元数据：全部 rounds*batches（flat）+ values，每 worker 只装一次；
        # 各行在 VF 内 gather 自己的 (i, b) lane。
        pl.set_validshape(start_tile, [1, tiling.rounds * tiling.batches])
        pl.load(start_tile, starts_t, [0])
        pl.set_validshape(end_tile, [1, tiling.rounds * tiling.batches])
        pl.load(end_tile, ends_t, [0])
        pl.set_validshape(val_tile, [1, tiling.rounds])
        pl.load(val_tile, values_t, [0])
        for row in pl.range(pl.get_block_idx(), tiling.rows, pl.get_block_num()):
            b = row // tiling.repeat
            covered = 0
            if b < tiling.batches:
                covered = 1
            for blk in pl.range(0, tiling.cols, _TILE_D):
                chunk_cols = pl.min(_TILE_D, tiling.cols - blk)
                data_tile = data_group.next()
                pl.set_validshape(data_tile, [1, chunk_cols])
                pl.load(data_tile, x, [row, blk])
                if Win:  # noqa: F821
                    if covered:
                        _fill_tile_cmp(
                            data_tile, start_tile, end_tile, val_tile,
                            chunk_cols, tiling.rounds, blk, tiling.batches, b,
                            tiling.chanD, tiling.chanB,
                        )
                else:
                    if covered:
                        # 外层为原轮 i（value 索引），内层 j ∈ [0, chanB) 遍历
                        # 该轮全部窗口（chanB=1 时 j 恒 0 即普通路径），flat
                        # 索引 (i, j) = i*batches + b + j 保持后轮胜出
                        for i in pl.range(0, tiling.rounds, 1):
                            v = pl.getval(values_t, i)
                            v = pl.astype(v, pl.DT_FP32)
                            v_i = pl.getval(values_t, i)
                            v_i = pl.astype(v_i, pl.DT_INT64)
                            for j in pl.range(0, tiling.chanB, 1):
                                s = pl.getval(starts_t, i * tiling.batches + b + j)
                                e = pl.getval(ends_t, i * tiling.batches + b + j)
                                # 窗口坐标折到扁平列域（chanD=1 恒等）；int64
                                # 域乘法无溢出（|s|<2^31, D<=2^30），clamp
                                # 上限 cols 即扁平域全长 C*D
                                s = s * tiling.chanD
                                e = e * tiling.chanD
                                if s < 0:
                                    s = 0
                                if e > tiling.cols:
                                    e = tiling.cols
                                if e > s:
                                    if Dtype == 3:  # noqa: F821
                                        _fill_round_chunks(
                                            data_tile, s, e, v, v_i, chunk_cols, blk
                                        )
                                    else:
                                        _fp16_lanes = 128  # noqa: F821
                                        for col in pl.range(0, chunk_cols, _fp16_lanes):
                                            sub = pl.min(_fp16_lanes, chunk_cols - col)
                                            _fill_one_chunk(
                                                data_tile, s, e, v, v_i, sub, col,
                                                blk + col,
                                            )
                pl.set_validshape(data_tile, [1, chunk_cols])
                pl.store(y, data_tile, [row, blk])
