# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""SyncResizeBilinearV2Grad kernel — PyPTO-Pro (DSL) implementation.

Deterministic backward pass of bilinear resizing (Sync variant): for every
output element y[n, c, h, w] (the gradient of the pre-resize feature) the
kernel gathers all grads pixels whose forward 2x2 interpolation weights touch
(h, w) and accumulates them in a fixed order — each element is computed by
exactly one core, sequentially and single-written, so no atomic add is ever
issued and the result is bit-wise reproducible run to run.

This mirrors ops-cv resize_bilinear_v2_grad arch35 ``SimtDetermine``
(per-output gather, port of the TF ResizeBilinearDeterministicGrad kernel) and
extends it with the Sync crop attributes ``src_start_w`` / ``dst_start_w``:
the W-interval start is shifted so that slice-local coordinates are restored
to global ones, exactly as canndev's TIK ``calculate_w`` does
(``dst_w + dst_start_w`` → map → ``- src_start_w``).

Out-of-window samples follow the TF ResizeBilinear forward-clamp adjoint: a
mapped source position outside ``[0, S_in)`` clamps onto the boundary pixel,
so the boundary column/row accumulates the FULL weight of every far-out
sample. Two consequences implemented here:
- the boundary output elements extend their scan interval (column 0 scans
  from the first grads column; the last column scans to the last one),
- interior elements are unaffected (a clamped boundary position has zero
  tent against any interior pixel).

Implementation notes (A5 platform constraints, all measured):

1. **SPMD vector-section scalar loop, no SIMT.** The PyPTO SIMT launch
   (``cce::async_invoke``) requires the standard
   ``<<<numBlocks, dynUBufSize, stream>>>`` launch to install the
   warp-scheduler context (see pto-isa MGATHER "Runtime Dispatch
   Requirement"); the custom binary path (GE graph mode) dispatches kernels
   as a direct function-pointer call, which skips that init, so a SIMT kernel
   silently does nothing there. The SPMD form runs identically under the JIT
   launcher and the custom binary path.
2. **Tile-batched output stores with an explicit mutex id.** Concurrent
   scalar GM stores inside a shared 32-byte block are unreliable (see
   pypto-pro KB), so each core gathers ALIGN_ELEMS outputs scalar-wise into a
   UB tile and stores the tile in one piece. The tile group carries
   ``mutex_ids=[0]`` — the explicit list form is the oldest spelling
   (supported by the CI's pypto 9.2.0-beta.2), unlike the newer
   ``mutex_ids="auto"`` string; with ``@pl.jit(auto_mutex=True)`` the
   framework orders the element writes against the tile->GM store. Without
   that barrier the backend software-pipelines the last element write past
   the store and stale previous-chunk data lands at chunk offset 31
   (observed as 0<->-Inf swaps on boundary columns).
3. **Single-owner tail.** The last 32-element chunk may be partial (yTotal %
   ALIGN_ELEMS != 0); it is owned by exactly one core, whose serial scalar
   stores touch no other core's 32-byte region and are safe.
4. **Scalar GM reads** (``grads[0, gIdx]``) measured reliable across cores.

Delivery notes (binary / OPC):
- ``enable_pypto_kernel(sync_resize_bilinear_v2_grad)`` in op_host/CMakeLists.txt
  runs scripts/util/pypto_codegen.py over this file at configure time, which
  emits ``SyncResizeBilinearV2GradTiling_tiling.h`` (tiling struct) and
  ``SyncResizeBilinearV2GradTilingKey_tilingkey.h`` (ASCENDC_TPL tiling keys);
  both are force-included into sync_resize_bilinear_v2_grad_tiling.cpp so the
  host shares this file's tiling layout.
- Kernel parameters are raw pointers (OPC passes input/output/workspace/tiling
  pointers only). The typed GM views are created with ``pl.make_tensor``; the
  fictional static extent never enters the generated address math (``[0, i]``
  addressing folds ``0 * FICTIONAL_EXTENT`` to zero), which keeps scalar
  indexing legal for a fully dynamic-shape op.
- Dtype variants come from the ``datatype=`` schema: the AscendC build
  compiles one kernel per (grads, y) dtype pair declared in the OpDef, passing
  -DORIG_DTYPE_GRADS=... / -DORIG_DTYPE_Y=... into pypto_compile_op. Only
  FP32 is implemented (aligned with the canndev legacy proto; BF16 output
  would additionally need the SIMD register cast path (``vf.astype``) because
  bisheng rejects scalar bf16 narrowing).
- Accumulation is always FP32; the final store narrows to the y dtype
  implicitly.
"""

from dataclasses import dataclass

import pypto_pro.language as pl
from pypto_pro.runtime.tilingkey import TilingKeyField

# Fictional static tensor extent for the GM views (see module docstring).
# Any power-of-two below 2^31 works; the value never reaches address math.
FICTIONAL_EXTENT = 1073741824  # 2^30

# Per-core output ownership granularity in elements (see module docstring
# batched pl.store. 32 elements is a whole number of 32-byte blocks for the
# supported y dtype (fp32 128 B), which keeps the per-core tile
# stores 64 B+ aligned for free.
ALIGN_ELEMS = 32

# UB address of the per-core output staging tile (one tile per core; each AIV
# core has its own UB, so the address is not shared).
OUT_TILE_ADDR = 0x0000

# Dtype encoding shared by the JIT test / host tiling: index into
# [FP32, FP16, BF16]. Only used for bookkeeping — the compiled variants are
# selected by the datatype schema, not by these values.
DTYPE_FP32 = 0
DTYPE_FP16 = 1
DTYPE_BF16 = 2


# ================================================================
#  Tiling data — mirrored on the host by SyncResizeBilinearV2GradTilingData
#
#  Layout notes:
#  - the kernel reads the tiling struct at the device tiling-block start,
#    which is exactly where the host wrote it (verified against the
#    add_example_pypto binary path); opParaSize = struct + 8 holds a
#    framework trailer and does not shift the struct.
#  - the float group holds exactly four fields so the struct stays free of
#    alignment padding (an odd float count would leave four uninitialized
#    bytes, making the tiling buffer non-deterministic in its unused
#    bytes). halfPixel therefore travels as an int64 flag and the kernel
#    derives offset = 0.5 * halfPixel itself.
# ================================================================
@dataclass
class SyncResizeBilinearV2GradTiling:
    lenN: int  # batch dim
    lenC: int  # channel dim
    lenSrcH: int  # H0, original_image / y height
    lenSrcW: int  # W0, original_image / y width
    lenDesH: int  # H1, grads height
    lenDesW: int  # W1, grads width
    scaleH: float  # forward scale H: src = (des + offset) * scale - offset
    scaleW: float  # forward scale W (before src_start_w shift)
    inverseScaleH: float  # 1 / scaleH
    inverseScaleW: float  # 1 / scaleW
    srcStartW: int  # Sync: source width crop offset
    dstStartW: int  # Sync: destination width crop offset
    isNHWC: int  # 0 = NCHW layout, 1 = NHWC layout
    halfPixel: int  # 1 when half_pixel_centers else 0
    # Exact rational mapping per axis: srcPos(i) = (numBase + i*numStep) / den.
    # The integer form makes the zero/nonzero weight classification bit-exact
    # (den | num <=> exact-integer sample position <=> zero tent weight on the
    # +1 side), which a float32 scale cannot guarantee at integer boundaries.
    # H axis: off = 0, shift = 0. W axis: off = dstStartW, shift = srcStartW.
    numBaseH: int  # numerator at i = 0, H axis
    numStepH: int  # numerator increment per grads row
    denH: int  # rational denominator, H axis
    numBaseW: int  # numerator at i = 0, W axis
    numStepW: int  # numerator increment per grads column
    denW: int  # rational denominator, W axis


# ================================================================
#  TilingKey — the kernel has a single (deterministic) compute path, so the
#  schema carries one field with one value; dtype variants are handled by the
#  ``datatype=`` schema instead (one compile per OpDef dtype pair).
# ================================================================
class SyncResizeBilinearV2GradTilingKey:
    Deterministic = TilingKeyField(bits=1, values=[1])


def _gather_value(
    grads,
    yIdx_unused,
    n,
    c,
    h,
    w,
    lenSrcH,
    lenSrcW,
    lenDesH,
    lenDesW,
    numBaseH,
    numStepH,
    denH,
    numBaseW,
    numStepW,
    denW,
    gStrideN,
    gStrideC,
    gStrideH,
    gStrideW,
):
    """Deterministic gather for one output element (plain helper, inlined).

    Port of ResizeBilinearV2GradSimtDetermine::SimtCompute with the Sync
    width-crop correction; returns the FP32 accumulator for the caller to
    store (into the staging tile element or, for the tail, directly to GM).

    Sample positions are evaluated in EXACT rational arithmetic:
    srcPos(i) = (numBase + i*numStep) / den, weight against output pixel p
    = max(0, (den - |clamp(num) - p*den|)) / den.  Zero weights are decided
    by the integer comparison |cnum - p*den| >= den, so a sample that lands
    exactly on an integer position contributes nothing on the far side —
    matching the golden's rational scatter bit-exactly and keeping NaN/Inf
    gradients out of elements whose true weight is zero.
    """
    hDen = h * denH
    wDen = w * denW
    capH = (lenSrcH - 1) * denH
    capW = (lenSrcW - 1) * denW
    # 1.0 / int64 and int64 * fp32 promote to fp32 (C++ promotion rules),
    # replacing pl.astype — the scalar astype API does not exist on the CI's
    # beta pypto (9.2.0-beta.2), and implicit promotion produces the same
    # fp32 value sequence (convert-then-multiply) bit for bit.
    invDenH = 1.0 / denH
    invDenW = 1.0 / denW

    # H interval: the exact first contributing grads row is the smallest inY
    # with numBaseH + inY*numStepH > (h-1)*denH (the tent's lower edge in
    # rational form; a sample with clamp(numH) <= (h-1)*denH has zero weight
    # against row h for h >= 1, and for h = 0 every row from 0 on may
    # contribute). (diff + step) // step is exactly that smallest inY for
    # diff >= 0 and collapses to 0 for diff < 0 (row 0 already satisfies the
    # bound), so the bound is exact for every resize mode, immune to fp
    # rounding (an earlier float estimate shifted by +-1 under backend FMA
    # contraction and missed boundary contributors), and needs no float->int
    # conversion. Division sign semantics do not matter: only non-negative
    # numerators reach the division unclamped.
    stepH = pl.max(numStepH, 1)
    diffH = (h - 1) * denH - numBaseH
    inYStart = pl.max((diffH + stepH) // stepH, 0)

    # W interval (Sync): same closed integer form with the width-crop
    # rational; the first candidate column satisfies numW > (w-1)*denW.
    stepW = pl.max(numStepW, 1)
    diffW = (w - 1) * denW - numBaseW
    inXStart = pl.max((diffW + stepW) // stepW, 0)
    # Boundary-column extension: every sample that maps before the source
    # window clamps onto column 0 with FULL weight, so column 0 must scan
    # from the first grads column (inXStart := 0 when w == 0). Symmetrically
    # the last column collects every sample mapped past the window, so its
    # scan has no upper position cut. Interior columns are unaffected: far-out
    # samples clamp to the boundary, whose tent against an interior column is
    # zero.
    inXStart = inXStart * pl.min(w, 1)
    lastCol = pl.min(pl.max(w - (lenSrcW - 2), 0), 1)
    hEnd = hDen + denH
    wEnd = wDen + denW

    # Neumaier compensated accumulation: plain fp32 sequential summation of
    # 1e3..1e5 same-sign terms drifts by ~sqrt(N) ulps, which exceeds the
    # 0.01 absolute error cap once |y| reaches ~1e3 (TTK compares against a
    # float64 golden). The compensation term carries the lost low bits, so
    # the final error stays at O(ulp(|y|)) regardless of the term count.
    acc = 0.0
    corr = 0.0
    inY = inYStart
    while inY < lenDesH:
        numH = numBaseH + inY * numStepH
        if numH <= hEnd:
            inX = inXStart
            while inX < lenDesW:
                numW = numBaseW + inX * numStepW
                if lastCol == 1 or numW <= wEnd:
                    cnumH = pl.min(pl.max(numH, 0), capH)
                    cnumW = pl.min(pl.max(numW, 0), capW)
                    distH = pl.max(cnumH - hDen, hDen - cnumH)
                    distW = pl.max(cnumW - wDen, wDen - cnumW)
                    # Exact zero-weight test: dist >= den means the sample
                    # contributes nothing to (h, w); skipping the multiply
                    # also keeps NaN/Inf gradients out of zero-weight
                    # elements (0 * NaN would be NaN).
                    if distH < denH and distW < denW:
                        yLerp = (denH - distH) * invDenH
                        xLerp = (denW - distW) * invDenW
                        gIdx = (
                            n * gStrideN
                            + c * gStrideC
                            + inY * gStrideH
                            + inX * gStrideW
                        )
                        term = grads[0, gIdx] * yLerp * xLerp
                        sumTmp = acc + term
                        # Compensate only while the running sum is finite:
                        # with ±Inf gradients (data-range cases) acc - sumTmp
                        # is ∓Inf and the correction would collapse to NaN
                        # via Inf - Inf, poisoning elements whose true value
                        # is a clean ±Inf. sumTmp - sumTmp == 0 selects
                        # finite values (NaN - NaN and Inf - Inf are nonzero).
                        if sumTmp - sumTmp == 0.0:
                            corr = corr + (acc - sumTmp) + term
                        acc = sumTmp
                    inX += 1
                else:
                    inX = lenDesW
            inY += 1
        else:
            inY = lenDesH
    return acc + corr


@pl.jit(
    auto_mutex=True,
    tiling_key=SyncResizeBilinearV2GradTilingKey,
    datatype={"grads": "grads_dtype", "y": "y_dtype"},
)
def sync_resize_bilinear_v2_grad(
    grads: pl.Ptr[pl.DT_UINT8],
    original_image: pl.Ptr[pl.DT_UINT8],
    y: pl.Ptr[pl.DT_UINT8],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: SyncResizeBilinearV2GradTiling,
):
    # Typed GM views: dtype selected per compile variant by the datatype
    # schema (grads_dtype / y_dtype). The static extent is fictional; only the
    # unit inner stride reaches the generated address math (see docstring).
    grads_tensor = pl.make_tensor(
        grads,
        [1, FICTIONAL_EXTENT],
        [FICTIONAL_EXTENT, 1],
        dtype=grads_dtype,  # noqa: F821 (pypto datatype注)
    )
    y_tensor = pl.make_tensor(
        y,
        [1, FICTIONAL_EXTENT],
        [FICTIONAL_EXTENT, 1],
        dtype=y_dtype,  # noqa: F821 (pypto datatype注)
    )
    # original_image only carries shape/dtype information and is never
    # dereferenced by this kernel.

    yTotal = tiling.lenN * tiling.lenC * tiling.lenSrcH * tiling.lenSrcW
    # Chunk-granular core ownership: element chunk k (of ALIGN_ELEMS elements)
    # is owned by exactly one core. Whole-chunk ownership keeps every scalar
    # store inside one core's >=64 B region (concurrent scalar stores inside a
    # shared 32-byte block are unreliable on A5 — see module docstring), and
    # the *launched* block count drives the split so a stream core limit
    # never leaves chunks unprocessed.
    blockNum = pl.get_block_num()
    coreId = pl.get_block_idx()
    totalChunks = (yTotal + ALIGN_ELEMS - 1) // ALIGN_ELEMS
    chunkFactor = totalChunks // blockNum
    chunkTail = totalChunks - chunkFactor * blockNum
    chunkNum = chunkFactor + pl.min(pl.max(chunkTail - coreId, 0), 1)
    chunkStart = coreId * chunkFactor + pl.min(coreId, chunkTail)
    myEnd = chunkStart + chunkNum
    # The globally last chunk may be partial (yTotal % ALIGN_ELEMS != 0); its
    # owner (the core whose range ends at totalChunks) handles the tail with
    # serial scalar stores — safe because no other core touches that region.
    # ownsLastChunk is 1 exactly when myEnd == totalChunks; the partial chunk
    # is then excluded from the whole-tile stores so a 32-element pl.store
    # never writes past the end of y (and the gather never reads grads at
    # decomposed indices beyond the tensor).
    ownsLastChunk = 1 - pl.min(pl.max(totalChunks - myEnd, 0), 1)
    fullEnd = myEnd - ownsLastChunk * pl.min(yTotal % ALIGN_ELEMS, 1)

    if tiling.isNHWC == 0:
        # NCHW: y[n, c, h, w] at ((n*lenC + c)*lenSrcH + h)*lenSrcW + w
        gStrideN = tiling.lenC * tiling.lenDesH * tiling.lenDesW
        gStrideC = tiling.lenDesH * tiling.lenDesW
        gStrideH = tiling.lenDesW
        gStrideW = 1
    else:
        # NHWC: y[n, h, w, c] at ((n*lenSrcH + h)*lenSrcW + w)*lenC + c
        gStrideN = tiling.lenDesH * tiling.lenDesW * tiling.lenC
        gStrideH = tiling.lenDesW * tiling.lenC
        gStrideW = tiling.lenC
        gStrideC = 1

    # Per-core staging tile in the OUTPUT dtype (y_dtype is a per-compile
    # constant from the datatype schema): the gather accumulates in FP32 and
    # the tile-element write narrows, so pl.store sees matching dtypes. The
    # mutex id is an EXPLICIT list — the mutex_ids="auto" string form needs a
    # newer pypto than the CI's 9.2.0-beta.2, while [0] is accepted by both,
    # and @pl.jit(auto_mutex=True) (default-on in beta.2) makes the framework
    # order the element writes against the tile->GM store, which the backend
    # would otherwise reorder under software pipelining (stale chunk-offset-31
    # stores).
    tile_type = pl.TileType(
        shape=[1, ALIGN_ELEMS],
        dtype=y_dtype,  # noqa: F821 (pypto datatype注入的编译期常量)
        target_memory=pl.MemorySpace.Vec,
    )
    out_group = pl.make_tile_group(
        type=tile_type, addrs=OUT_TILE_ADDR, mutex_ids=[0], depth=1
    )
    out_tile = out_group.current()

    with pl.section_vector():
        if tiling.isNHWC == 0:
            ch = chunkStart
            while ch < fullEnd:
                base = ch * ALIGN_ELEMS
                for j in pl.range(0, ALIGN_ELEMS, 1):
                    idx = base + j
                    tmp = idx
                    w = tmp % tiling.lenSrcW
                    tmp = tmp // tiling.lenSrcW
                    h = tmp % tiling.lenSrcH
                    tmp = tmp // tiling.lenSrcH
                    c = tmp % tiling.lenC
                    n = tmp // tiling.lenC
                    out_tile[0, j] = _gather_value(
                        grads_tensor,
                        idx,
                        n,
                        c,
                        h,
                        w,
                        tiling.lenSrcH,
                        tiling.lenSrcW,
                        tiling.lenDesH,
                        tiling.lenDesW,
                        tiling.numBaseH,
                        tiling.numStepH,
                        tiling.denH,
                        tiling.numBaseW,
                        tiling.numStepW,
                        tiling.denW,
                        gStrideN,
                        gStrideC,
                        gStrideH,
                        gStrideW,
                    )
                pl.store(y_tensor, out_tile, [0, base])
                ch += 1
        else:
            ch = chunkStart
            while ch < fullEnd:
                base = ch * ALIGN_ELEMS
                for j in pl.range(0, ALIGN_ELEMS, 1):
                    idx = base + j
                    tmp = idx
                    c = tmp % tiling.lenC
                    tmp = tmp // tiling.lenC
                    w = tmp % tiling.lenSrcW
                    tmp = tmp // tiling.lenSrcW
                    h = tmp % tiling.lenSrcH
                    n = tmp // tiling.lenSrcH
                    out_tile[0, j] = _gather_value(
                        grads_tensor,
                        idx,
                        n,
                        c,
                        h,
                        w,
                        tiling.lenSrcH,
                        tiling.lenSrcW,
                        tiling.lenDesH,
                        tiling.lenDesW,
                        tiling.numBaseH,
                        tiling.numStepH,
                        tiling.denH,
                        tiling.numBaseW,
                        tiling.numStepW,
                        tiling.denW,
                        gStrideN,
                        gStrideC,
                        gStrideH,
                        gStrideW,
                    )
                pl.store(y_tensor, out_tile, [0, base])
                ch += 1
        # Partial tail chunk (single owner, serial scalar stores — safe).
        if fullEnd < myEnd:
            idx = fullEnd * ALIGN_ELEMS
            while idx < yTotal:
                if tiling.isNHWC == 0:
                    tmp = idx
                    w = tmp % tiling.lenSrcW
                    tmp = tmp // tiling.lenSrcW
                    h = tmp % tiling.lenSrcH
                    tmp = tmp // tiling.lenSrcH
                    c = tmp % tiling.lenC
                    n = tmp // tiling.lenC
                else:
                    tmp = idx
                    c = tmp % tiling.lenC
                    tmp = tmp // tiling.lenC
                    w = tmp % tiling.lenSrcW
                    tmp = tmp // tiling.lenSrcW
                    h = tmp % tiling.lenSrcH
                    n = tmp // tiling.lenSrcH
                y_tensor[0, idx] = _gather_value(
                    grads_tensor,
                    idx,
                    n,
                    c,
                    h,
                    w,
                    tiling.lenSrcH,
                    tiling.lenSrcW,
                    tiling.lenDesH,
                    tiling.lenDesW,
                    tiling.numBaseH,
                    tiling.numStepH,
                    tiling.denH,
                    tiling.numBaseW,
                    tiling.numStepW,
                    tiling.denW,
                    gStrideN,
                    gStrideC,
                    gStrideH,
                    gStrideW,
                )
                idx += 1
