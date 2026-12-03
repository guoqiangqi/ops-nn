# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""LRNGrad kernel — PyPTO Pro DSL implementation of the LRN backward gradient.

Semantic contract (TensorFlow LRNGrad, CANN NCHW layout):

    D_j = bias + alpha * sum_{k in W(j)} x_k^2        (W(j) = [max(0,j-r), min(C-1,j+r)])
    z_j = grads_j * D_j^(-beta) - 2*alpha*beta * x_j * sum_{k in W(j)} y_k*grads_k/D_k

Inputs grads/x/y and output z are [N, C, H, W] (viewed as [N, C, H*W]); the
normalization window slides along the channel axis C with radius depth_radius.
D is recomputed from x (the truth source); y is reused only through the
y*grads/D cross term, exactly like the TensorFlow CPU kernel.

dtype handling: FP16 and FP32 tensors share one kernel source through the
``datatype`` specialization. Compute is always FP32: FP16 tiles are loaded to
16-bit staging tiles and widened with ``pl.cast``; the FP32 result is narrowed
once at the output (CAST_RINT).

Tiling: one task covers CHANNEL_BLOCK output channels times VL spatial
positions. The x tile additionally carries a 2*radius halo (D over W(j) needs
x over W(W(j))), grads/y tiles carry a radius halo. Work is distributed with
``pl.range(block_idx, total_tasks, block_num)``.

Per task the math runs as four sequential vector_function calls, each with a
flat data flow (fresh loads in, one tile out). No vector division consumes a
loop-carried accumulator and no value with a multi-cycle producer (vln/vexp)
stays live across an inner accumulation loop:

  1. ``_d_rows``      : D_k for the halo-extended channel range -> d tile
  2. ``_inner_rows``  : y_k*grads_k/D_k (inputs re-loaded from tiles) -> inner tile
  3. ``_s_rows``      : S_j = window sum of inner over W(j) -> s tile
  4. ``_final_rows``  : z_j = grads_j*D_j^(-beta) + (-2*alpha*beta)*x_j*S_j -> z tile

Cross-call ordering of the UB intermediates relies on the tile-group
synchronization the framework inserts between separate VF calls.
"""

from dataclasses import dataclass

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
from pypto_pro.runtime.tilingkey import TilingKeyField

FP32 = pl.DT_FP32
FP16 = pl.DT_FP16

# Spatial lanes per tile row: one FP32 VF register.
VL = 64
# Output channels per task (compile-time: tile shapes are static).
CHANNEL_BLOCK = 16
# Compile-time halo radius buckets; runtime depth_radius must be <= RadiusCap.
RADIUS_CAPS = (0, 2, 4, 8, 16, 32, 48)

# UB byte plan (worst case: FP16 branch, RadiusCap=48), tile rows:
#   x32 CB+4R | g32/y32/d32/inner32 CB+2R | s32 CB | z32 CB
#   = 208 + 4*112 + 2*16 rows -> 176128 B; FP16 staging x16/g16/y16/z16 -> 57344 B;
#   total 233472 <= 262144 (Vec space, Ascend950PR).
_X32_ROWS = CHANNEL_BLOCK + 4 * 48
_G32_ROWS = CHANNEL_BLOCK + 2 * 48
_X32_BYTES = _X32_ROWS * VL * 4
_G32_BYTES = _G32_ROWS * VL * 4
_CBLK_BYTES = CHANNEL_BLOCK * VL * 4
_FP32_BYTES = _X32_BYTES + 4 * _G32_BYTES + 2 * _CBLK_BYTES
_X16_BYTES = _X32_ROWS * VL * 2
_G16_BYTES = _G32_ROWS * VL * 2
_Z16_BYTES = CHANNEL_BLOCK * VL * 2


# ================================================================
#  Tiling data — mirrored on the host by LrnGradTilingData
# ================================================================
@dataclass
class LrnGradTiling:
    n_total: int    # batch N
    channels: int   # C (NCHW channel count, window axis)
    hw: int         # H*W spatial positions
    radius: int     # depth_radius (runtime, <= RadiusCap of the tiling key)
    alpha: float
    beta: float
    bias: float


# ================================================================
#  TilingKey — RadiusCap selects the compile-time halo template
# ================================================================
class LrnGradTilingKey:
    # values are the actual caps; the packed key stores the value index.
    RadiusCap = TilingKeyField(bits=3, values=list(RADIUS_CAPS))


def _pick_radius_cap(radius: int) -> int:
    """Smallest compile-time cap covering the runtime radius."""
    for cap in RADIUS_CAPS:
        if radius <= cap:
            return cap
    raise ValueError(f"depth_radius {radius} exceeds max supported {RADIUS_CAPS[-1]}")


@pl.vector_function
def _d_rows(x_tile, d_tile, glo, grows, xlo, channels, radius, alpha, bias, active):
    """Phase 1: D_k = bias + alpha * window_sum(x^2) for k in [glo, glo+grows)."""
    preg = vf.update_mask(active, dtype=FP32)
    for lk in pl.range(0, grows):
        k = glo + lk
        acc = vf.full(0.0, preg)
        n_lo = pl.max(0, k - radius)
        n_hi = pl.min(channels - 1, k + radius)
        for n in pl.range(n_lo, n_hi + 1):
            xn = vf.load_align(x_tile, [n - xlo, 0])
            acc = vf.add(acc, vf.mul(xn, xn, preg), preg)
        d_row = vf.adds(vf.muls(acc, alpha, preg), bias, preg)
        vf.store_align(d_tile, d_row, preg, [lk, 0])


@pl.vector_function
def _inner_rows(g_tile, y_tile, d_tile, inner_tile, grows, active):
    """Phase 2: inner_k = y_k*grads_k/D_k for the same extended rows."""
    preg = vf.update_mask(active, dtype=FP32)
    for lk in pl.range(0, grows):
        y_k = vf.load_align(y_tile, [lk, 0])
        g_k = vf.load_align(g_tile, [lk, 0])
        d_k = vf.load_align(d_tile, [lk, 0])
        inner = vf.div(vf.mul(y_k, g_k, preg), d_k, preg)
        vf.store_align(inner_tile, inner, preg, [lk, 0])


@pl.vector_function
def _s_rows(inner_tile, s_tile, c0, out_rows, glo, channels, radius, active):
    """Phase 3: S_j = sum_{k in W(j)} inner_k for the output channels."""
    preg = vf.update_mask(active, dtype=FP32)
    for lj in pl.range(0, out_rows):
        j = c0 + lj
        s_j = vf.full(0.0, preg)
        k_lo = pl.max(0, j - radius)
        k_hi = pl.min(channels - 1, j + radius)
        for k in pl.range(k_lo, k_hi + 1):
            iv = vf.load_align(inner_tile, [k - glo, 0])
            s_j = vf.add(s_j, iv, preg)
        vf.store_align(s_tile, s_j, preg, [lj, 0])


@pl.vector_function
def _final_rows(x_tile, g_tile, d_tile, s_tile, z_tile, c0, out_rows, xlo, glo,
                beta, neg_two_ab, active):
    """Phase 4: z_j = grads_j*D_j^(-beta) + (-2*alpha*beta)*x_j*S_j.

    Straight-line per row: no value with a multi-cycle producer (vln/vexp)
    survives an inner accumulation loop, only fresh loads combined once.
    """
    preg = vf.update_mask(active, dtype=FP32)
    for lj in pl.range(0, out_rows):
        j = c0 + lj
        d_j = vf.load_align(d_tile, [j - glo, 0])
        ln_d = vf.ln(d_j, preg)
        d_mb = vf.exp(vf.muls(ln_d, -beta, preg), preg)
        g_j = vf.load_align(g_tile, [j - glo, 0])
        term1 = vf.mul(g_j, d_mb, preg)
        x_j = vf.load_align(x_tile, [j - xlo, 0])
        s_j = vf.load_align(s_tile, [lj, 0])
        term2 = vf.mul(x_j, vf.muls(s_j, neg_two_ab, preg), preg)
        z_row = vf.add(term1, term2, preg)
        vf.store_align(z_tile, z_row, preg, [lj, 0])


@pl.jit(
    auto_mutex=True,
    tiling_key=LrnGradTilingKey,
    datatype={"grads": "data_dtype", "x": "data_dtype", "y": "data_dtype", "z": "data_dtype"},
)
def lrn_grad(
    grads: pl.Ptr[pl.DT_UINT8],
    x: pl.Ptr[pl.DT_UINT8],
    y: pl.Ptr[pl.DT_UINT8],
    z: pl.Ptr[pl.DT_UINT8],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: LrnGradTiling,
):
    """LRNGrad entry for offline (OPC) delivery; see the module docstring."""
    channels = tiling.channels
    hw = tiling.hw
    grads_tensor = pl.make_tensor(
        grads, [tiling.n_total, channels, hw], [channels * hw, hw, 1], dtype=data_dtype
    )
    x_tensor = pl.make_tensor(x, [tiling.n_total, channels, hw], [channels * hw, hw, 1], dtype=data_dtype)
    y_tensor = pl.make_tensor(y, [tiling.n_total, channels, hw], [channels * hw, hw, 1], dtype=data_dtype)
    z_tensor = pl.make_tensor(z, [tiling.n_total, channels, hw], [channels * hw, hw, 1], dtype=data_dtype)

    radius = tiling.radius
    c_blocks = (channels + CHANNEL_BLOCK - 1) // CHANNEL_BLOCK
    w_blocks = (hw + VL - 1) // VL
    total_tasks = tiling.n_total * c_blocks * w_blocks
    neg_two_ab = -(2.0 * tiling.alpha * tiling.beta)

    with pl.section_vector():
        x32_group = pl.make_tile_group(
            type=pl.TileType(shape=[CHANNEL_BLOCK + 4 * RadiusCap, VL], dtype=FP32,
                             target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]),
            addrs=[0], mutex_ids=[0])
        g32_group = pl.make_tile_group(
            type=pl.TileType(shape=[CHANNEL_BLOCK + 2 * RadiusCap, VL], dtype=FP32,
                             target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]),
            addrs=[_X32_BYTES], mutex_ids=[1])
        y32_group = pl.make_tile_group(
            type=pl.TileType(shape=[CHANNEL_BLOCK + 2 * RadiusCap, VL], dtype=FP32,
                             target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]),
            addrs=[_X32_BYTES + _G32_BYTES], mutex_ids=[2])
        d32_group = pl.make_tile_group(
            type=pl.TileType(shape=[CHANNEL_BLOCK + 2 * RadiusCap, VL], dtype=FP32,
                             target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]),
            addrs=[_X32_BYTES + 2 * _G32_BYTES], mutex_ids=[3])
        inner32_group = pl.make_tile_group(
            type=pl.TileType(shape=[CHANNEL_BLOCK + 2 * RadiusCap, VL], dtype=FP32,
                             target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]),
            addrs=[_X32_BYTES + 3 * _G32_BYTES], mutex_ids=[4])
        s32_group = pl.make_tile_group(
            type=pl.TileType(shape=[CHANNEL_BLOCK, VL], dtype=FP32,
                             target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]),
            addrs=[_X32_BYTES + 4 * _G32_BYTES], mutex_ids=[5])
        z32_group = pl.make_tile_group(
            type=pl.TileType(shape=[CHANNEL_BLOCK, VL], dtype=FP32,
                             target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]),
            addrs=[_X32_BYTES + 4 * _G32_BYTES + _CBLK_BYTES], mutex_ids=[10])
        x32 = x32_group.current()
        g32 = g32_group.current()
        y32 = y32_group.current()
        d32 = d32_group.current()
        inner32 = inner32_group.current()
        s32 = s32_group.current()
        z32 = z32_group.current()

        if data_dtype == pl.DT_FP16:
            x16_group = pl.make_tile_group(
                type=pl.TileType(shape=[CHANNEL_BLOCK + 4 * RadiusCap, VL], dtype=FP16,
                                 target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]),
                addrs=[_FP32_BYTES], mutex_ids=[6])
            g16_group = pl.make_tile_group(
                type=pl.TileType(shape=[CHANNEL_BLOCK + 2 * RadiusCap, VL], dtype=FP16,
                                 target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]),
                addrs=[_FP32_BYTES + _X16_BYTES], mutex_ids=[7])
            y16_group = pl.make_tile_group(
                type=pl.TileType(shape=[CHANNEL_BLOCK + 2 * RadiusCap, VL], dtype=FP16,
                                 target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]),
                addrs=[_FP32_BYTES + _X16_BYTES + _G16_BYTES], mutex_ids=[8])
            z16_group = pl.make_tile_group(
                type=pl.TileType(shape=[CHANNEL_BLOCK, VL], dtype=FP16,
                                 target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]),
                addrs=[_FP32_BYTES + _X16_BYTES + 2 * _G16_BYTES], mutex_ids=[9])
            x16 = x16_group.current()
            g16 = g16_group.current()
            y16 = y16_group.current()
            z16 = z16_group.current()

        for task in pl.range(pl.get_block_idx(), total_tasks, pl.get_block_num()):
            n = task // (c_blocks * w_blocks)
            rem = task % (c_blocks * w_blocks)
            cb = rem // w_blocks
            wb = rem % w_blocks
            c0 = cb * CHANNEL_BLOCK
            w0 = wb * VL
            out_rows = pl.min(CHANNEL_BLOCK, channels - c0)
            active = pl.min(VL, hw - w0)
            xlo = pl.max(0, c0 - 2 * radius)
            xhi = pl.min(channels, c0 + CHANNEL_BLOCK + 2 * radius)
            glo = pl.max(0, c0 - radius)
            ghi = pl.min(channels, c0 + CHANNEL_BLOCK + radius)
            grows = ghi - glo

            if data_dtype == pl.DT_FP16:
                # 先发起全部MTE2搬运，再统一等待完成，随后做V侧cast
                pl.set_validshape(x16, [xhi - xlo, active])
                pl.load(x16, x_tensor, [n, xlo, w0])
                pl.set_validshape(g16, [grows, active])
                pl.load(g16, grads_tensor, [n, glo, w0])
                pl.set_validshape(y16, [grows, active])
                pl.load(y16, y_tensor, [n, glo, w0])
                pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)
                pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)
                pl.set_validshape(x32, [xhi - xlo, active])
                pl.cast(x32, x16)
                pl.set_validshape(g32, [grows, active])
                pl.cast(g32, g16)
                pl.set_validshape(y32, [grows, active])
                pl.cast(y32, y16)
            else:
                pl.set_validshape(x32, [xhi - xlo, active])
                pl.load(x32, x_tensor, [n, xlo, w0])
                pl.set_validshape(g32, [grows, active])
                pl.load(g32, grads_tensor, [n, glo, w0])
                pl.set_validshape(y32, [grows, active])
                pl.load(y32, y_tensor, [n, glo, w0])
                # 显式管道同步：MTE2搬运完成后才允许V访问。auto_mutex之外加固，
                # 防止离线编译跨任务软件流水重排后DMA与VF访问竞争（fp32无cast
                # 自然分段时尤为必要）。
                pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)
                pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)

            _d_rows(x32, d32, glo, grows, xlo, channels, radius,
                    tiling.alpha, tiling.bias, active)
            _inner_rows(g32, y32, d32, inner32, grows, active)
            _s_rows(inner32, s32, c0, out_rows, glo, channels, radius, active)
            _final_rows(x32, g32, d32, s32, z32, c0, out_rows, xlo, glo,
                        tiling.beta, neg_two_ab, active)

            if data_dtype == pl.DT_FP16:
                pl.set_validshape(z16, [out_rows, active])
                pl.cast(z16, z32, mode=pl.RoundMode.CAST_RINT)
            # 显式管道同步：全部V计算（含fp16输出窄化cast）完成后才允许MTE3写回GM
            pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=1)
            pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=1)

            if data_dtype == pl.DT_FP16:
                pl.store(z_tensor, z16, [n, c0, w0])
            else:
                pl.set_validshape(z32, [out_rows, active])
                pl.store(z_tensor, z32, [n, c0, w0])


def run(grads, x, y, z, depth_radius, bias, alpha, beta, workers=1):
    """Host launch for NCHW tensors (fp16/fp32, contiguous, same NPU device).

    workers selects the block count; each task covers CHANNEL_BLOCK channels
    times VL spatial positions of one batch.
    """
    shapes = {tuple(t.shape) for t in (grads, x, y, z)}
    if len(shapes) != 1:
        raise ValueError("grads/x/y/z must share one [N, C, H, W] shape")
    if any(t.dtype != grads.dtype for t in (x, y, z)):
        raise TypeError("grads/x/y/z must share one dtype")
    if str(grads.dtype) == "torch.float16":
        dtype = pl.DT_FP16
    elif str(grads.dtype) == "torch.float32":
        dtype = pl.DT_FP32
    else:
        raise TypeError("LRNGrad supports torch.float16 and torch.float32 only")
    n, c, h, w = grads.shape
    hw = h * w
    if not isinstance(depth_radius, int) or isinstance(depth_radius, bool):
        raise TypeError("depth_radius must be a Host integer")
    if depth_radius < 0 or depth_radius > RADIUS_CAPS[-1]:
        raise ValueError(f"depth_radius must be in [0, {RADIUS_CAPS[-1]}]")
    if bias <= 0.0 or alpha <= 0.0 or beta <= 0.0:
        raise ValueError("bias/alpha/beta must be positive")
    if workers < 1:
        raise ValueError("workers must be positive")

    tiling = LrnGradTiling(
        n_total=n, channels=c, hw=hw, radius=depth_radius,
        alpha=float(alpha), beta=float(beta), bias=float(bias),
    )
    key = {"RadiusCap": _pick_radius_cap(depth_radius)}
    dtype_key = {"grads": dtype, "x": dtype, "y": dtype, "z": dtype}
    lrn_grad[None, workers, key, dtype_key](grads, x, y, z, None, tiling)
