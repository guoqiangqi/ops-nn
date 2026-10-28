# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""AddnFixedExamplePypto kernel — N-ary add with FIXED inputs (no offset table).

This is the minimal "fixed interface" counterpart of addn_example_pypto: the number of summed
tensors is carried as data (``tiling.count``), NOT as a ``ParamType(DYNAMIC)`` port, and the
inputs are contiguous — so no offset table is needed either.

  * ``x``      : a contiguous ``[N, cols]`` tensor; row i is the i-th tensor;
  * ``y``      : ``[1, cols]``, the element-wise sum of the N rows;
  * ``tiling`` : ``count`` (the N) and ``cols``.

One compiled artifact serves any ``count`` (the N rows are reduced with a runtime loop).
"""

from dataclasses import dataclass

import pypto_pro.language as pl
from pypto_pro.runtime.tilingkey import TilingKeyField


# ================================================================
#  TilingKey — bit0 carries the (single) variant; required by the
#  binary tilingkey header generated at configure time.
# ================================================================
class AddnFixedExamplePyptoTilingKey:
    Variant = TilingKeyField(bits=1, values=[0])


# ================================================================
#  Tiling data — mirrored on the host
# ================================================================
@dataclass
class AddnFixedExamplePyptoTiling:
    count: int  # number of rows (N)
    cols: int  # elements per row


# Tile width ceiling. FP16 -> TILE_COLS * 2 bytes must be 32 B aligned; 128 -> 256 B.
TILE_COLS = 128


@pl.jit(auto_mutex=True, tiling_key=AddnFixedExamplePyptoTilingKey)
def addn_fixed_example_pypto(
    x: pl.Ptr[pl.DT_FP16],
    y: pl.Ptr[pl.DT_FP16],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: AddnFixedExamplePyptoTiling,
):
    # x is a contiguous [N, cols] tensor: row i is the i-th addend.
    x_t = pl.make_tensor(
        x, [tiling.count, tiling.cols], [tiling.cols, 1], dtype=pl.DT_FP16
    )
    y_t = pl.make_tensor(y, [1, tiling.cols], [tiling.cols, 1], dtype=pl.DT_FP16)

    tile_type = pl.TileType(
        shape=[1, TILE_COLS],
        dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )
    # Double buffer for the running row; acc is the accumulator.
    src_group = pl.make_tile_group(
        type=tile_type, addrs=[0x0000, 0x0200], mutex_ids=[0, 1]
    )
    acc_group = pl.make_tile_group(type=tile_type, addrs=[0x0400], mutex_ids=[2])

    with pl.section_vector():
        acc = acc_group.current()
        pl.set_validshape(acc, [1, tiling.cols])
        # Seed with row 0.
        pl.load(acc, x_t, [0, 0])
        for i in pl.range(1, tiling.count):
            cur = src_group.next()
            pl.set_validshape(cur, [1, tiling.cols])
            pl.load(cur, x_t, [i, 0])
            pl.add(acc, acc, cur)
        pl.store(y_t, acc, [0, 0])
