# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""AddnExamplePypto kernel — N-ary add (sum of N tensors), written in the PyPTO DSL.

Runtime-variadic input (CANN ParamType(DYNAMIC))
------------------------------------------------
The op's input ``x`` is registered with ``ParamType(DYNAMIC)``: the host passes an
``aclTensorList`` of ``N`` tensors and the framework folds them into a single
list-tensor descriptor.  The kernel consumes that descriptor with two primitives:

``x`` is declared ``pl.Ptr[pl.DT_FP16]`` -- an ordinary pointer that in this op holds the
framework-provided descriptor (no separate descriptor type exists; ``i``/``axis`` are
type-checked by the frontend from the API declaration).  The kernel consumes it with:

  * ``pl.dynamic_input_ptr(x, i)``            -> address of the i-th tensor (element dtype
    comes from ``Ptr[...]``); wrap it
    with ``pl.make_tensor`` to get a typed view for load/add;
  * ``pl.dynamic_input_dim(x, i, axis)``  -> length of axis ``axis`` of the i-th
    tensor as an INT64 scalar (``dim != 0`` descriptor form).

``N`` (``count``) and ``cols`` come from the host via tiling, so one compiled
artifact serves any ``N``.  This is the same indirection the GE ``DYNAMIC_INPUT``
(e.g. concat's ``ListTensorDesc``) lowers to.

Outputs
-------
  * ``y``       : ``[1, cols]`` FLOAT16 — the element-wise sum;
  * ``shapeOut``: ``[1, rank]`` INT64 — shape of tensor 0, read straight from the
    descriptor with ``pl.dynamic_input_dim``.  It is kept INT64 end to end (no
    int -> fp16 cast) and exists so the example can validate the primitive.

Compile: enable_pypto_kernel(addn_example_pypto) runs scripts/util/pypto_codegen.py
over this file at configure time, emitting the tiling struct header the host tiling
uses, so host and kernel share one tiling layout.
"""

from dataclasses import dataclass

import pypto_pro.language as pl
from pypto_pro.runtime.tilingkey import TilingKeyField


# ================================================================
#  TilingKey — bit0 carries the (single) variant; required by the
#  binary tilingkey header generated at configure time.
# ================================================================
class AddnExamplePyptoTilingKey:
    Variant = TilingKeyField(bits=1, values=[0])


# ================================================================
#  Tiling data — mirrored on the host
# ================================================================
@dataclass
class AddnExamplePyptoTiling:
    count: int  # number of input tensors (N)
    cols: int  # elements per tensor


# Tile width ceiling. FP16 -> TILE_COLS * 2 bytes must be 32 B aligned; 128 -> 256 B.
TILE_COLS = 128

# Rank of each DYNAMIC input tensor in this example (each is [1, cols]) -> shape[0]=1, shape[1]=cols.
DIM = 2


@pl.jit(auto_mutex=True, tiling_key=AddnExamplePyptoTilingKey)
def addn_example_pypto(
    x: pl.Ptr[pl.DT_FP16],
    y: pl.Ptr[pl.DT_FP16],
    shape_out: pl.Ptr[pl.DT_INT64],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: AddnExamplePyptoTiling,
):
    # In the DYNAMIC (runtime-variadic) interface, `x` is the folded tensor-list descriptor.
    # N comes from the host (tiling.count); each tensor's address comes from dynamic_input_ptr.
    y_t = pl.make_tensor(y, [1, tiling.cols], [tiling.cols, 1], dtype=pl.DT_FP16)
    # shape_out leads with the max rank; only [0, DIM) is written.
    so_t = pl.make_tensor(shape_out, [1, DIM], [DIM, 1], dtype=pl.DT_INT64)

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
        p0 = pl.dynamic_input_ptr(x, 0)
        t0 = pl.make_tensor(p0, [1, tiling.cols], [tiling.cols, 1], dtype=pl.DT_FP16)
        pl.load(acc, t0, [0, 0])
        for i in pl.range(1, tiling.count):
            cur = src_group.next()
            pl.set_validshape(cur, [1, tiling.cols])
            pi = pl.dynamic_input_ptr(x, i)
            ti = pl.make_tensor(
                pi, [1, tiling.cols], [tiling.cols, 1], dtype=pl.DT_FP16
            )
            pl.load(cur, ti, [0, 0])
            pl.add(acc, acc, cur)
        pl.store(y_t, acc, [0, 0])
        # End-to-end validation of pl.dynamic_input_dim: read tensor 0's shape straight from the
        # framework's folded DYNAMIC descriptor and write it out. Typed INT64 end to end, so no
        # int->fp16 cast is involved.
        for axis in pl.range(0, DIM):
            pl.setval(so_t, axis, pl.dynamic_input_dim(x, 0, axis))
