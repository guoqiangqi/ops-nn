/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file abl1_fullload_pipeline.h
 * \brief Abl1FullLoadTiling + Init + Abl1FullLoadKernelPipeline (entry assembly) for tilingKey=448.
 */

#ifndef ABL1_FULLLOAD_PIPELINE_H
#define ABL1_FULLLOAD_PIPELINE_H

#include "abl1_fullload_common.h"
#include "abl1_fullload_block_ctx.h"
#include "abl1_fullload_scheduler.h"
#include "abl1_fullload_processor.h"
#include "../full_mn_kernel/full_mn_kernel_pipeline.h"

namespace abl1_fullload {

// ============ TilingData decoupled struct (design §4: only fields consumed by this kernel) ============
// Zero-consumption fields of the 448 path (mStep/fmapKStride/weightKStride/cinBInCore/strideW/dilationW/
// biasFullLoadFlag/pBufferFlag/...) are excluded per kernel analysis §3.5/§7: biasFullLoadFlag and
// pBufferFlag bit2 are read directly from the host tilingData by the entry runtime sub-guards.
// dtype is carried by template params (DTYPE_X/FILTER/Y/BIAS); k0/k0FmapTail are compile-time derived
// (BlockCtx::GK0 / C0_SIZE/sizeof(FmapT)), no tiling fields.
struct Abl1FullLoadTiling {
    // ---- Scheduler / BatchProcessor ----
    uint64_t batch;
    uint64_t cout;
    uint64_t hout;
    uint64_t wout;
    uint64_t hin;
    uint64_t win;
    uint64_t cin;
    uint64_t kh;
    uint64_t kw;
    uint32_t batchDim;
    uint32_t nDim;
    uint32_t hoDim;
    uint32_t singleCoreBatch;
    uint32_t singleCoreHo;
    uint32_t singleCoreCi;
    uint32_t singleCoreCo;
    // ---- Processor / Tile ----
    uint32_t hoL1; // mAL1 (M-L1 split, rep=3136)
    uint32_t hoL0; // mL0  (M-L0 split, rep=784)
    uint32_t kAL1;
    uint32_t kBL1;
    uint32_t kL0;
    uint32_t nBL1;
    uint32_t nL0;
    uint32_t cinAInCore;     // LoadAL1SegTool dValue non-tail state
    uint32_t cinATailInCore; // LoadAL1SegTool dValue tail state (single full-K segment: always taken)
    uint32_t cinBTailInCore; // LoadBL1FullTool dValue (full-load single segment, tail value)
    uint32_t kStep;          // B-side k0-block step unit (rep=1)
    uint32_t nStep;          // N-L0 pass step (rep=1)
    uint32_t nL1DivBlockSize; // Load2D SrcStride (rep=1)
    uint32_t coutOffsetBlock; // B Dn2Nz srcDnMatrixStride (host = cin*kh*kw)
    uint32_t aL1SpaceSize;    // AL1 per-buffer size in bytes (host field, InitBuffer passthrough)
    uint64_t unionDataXt;     // Load3D xt bitfield (host pre-encoded; W-direction folding carried here)
    uint32_t strideH;        // CalcHiL1Pad (W direction is carried by Load3D hardware via unionDataXt)
    uint32_t dilationH;
    uint32_t padTop;
    uint32_t padLeft;
    uint32_t padRight;
    int8_t offsetx;
    uint8_t hasBias;
    uint8_t hf32Enable;
    uint8_t hf32TransMode;
    uint8_t fixedShiftValue;
};

// Init: field-by-field extraction from the full host tiling struct.
// Templated on the source type on purpose: the named Conv2DTilingData only exists for 9201/9202
// (binary compile cannot name it); on 950 the default GET_TILING_DATA struct matches field-by-field.
template <typename DstTiling, typename SrcTiling>
__aicore__ inline void Init(DstTiling& tiling, const SrcTiling& src)
{
    tiling.batch = src.batch;
    tiling.cout = src.cout;
    tiling.hout = src.hout;
    tiling.wout = src.wout;
    tiling.hin = src.hin;
    tiling.win = src.win;
    tiling.cin = src.cin;
    tiling.kh = src.kh;
    tiling.kw = src.kw;
    tiling.batchDim = src.batchDim;
    tiling.nDim = src.nDim;
    tiling.hoDim = src.hoDim;
    tiling.singleCoreBatch = static_cast<uint32_t>(src.singleCoreBatch);
    tiling.singleCoreHo = static_cast<uint32_t>(src.singleCoreHo);
    tiling.singleCoreCi = src.singleCoreCi;
    tiling.singleCoreCo = src.singleCoreCo;
    tiling.hoL1 = src.hoL1;
    tiling.hoL0 = src.hoL0;
    tiling.kAL1 = src.kAL1;
    tiling.kBL1 = src.kBL1;
    tiling.kL0 = src.kL0;
    tiling.nBL1 = src.nBL1;
    tiling.nL0 = src.nL0;
    tiling.cinAInCore = src.cinAInCore;
    tiling.cinATailInCore = src.cinATailInCore;
    tiling.cinBTailInCore = src.cinBTailInCore;
    tiling.kStep = src.kStep;
    tiling.nStep = src.nStep;
    tiling.nL1DivBlockSize = src.nL1DivBlockSize;
    tiling.coutOffsetBlock = src.coutOffsetBlock;
    tiling.aL1SpaceSize = src.aL1SpaceSize;
    tiling.unionDataXt = src.unionDataXt;
    tiling.strideH = src.strideH;
    tiling.dilationH = src.dilationH;
    tiling.padTop = src.padTop;
    tiling.padLeft = src.padLeft;
    tiling.padRight = src.padRight;
    tiling.offsetx = src.offsetx;
    tiling.hasBias = src.hasBias;
    tiling.hf32Enable = src.hf32Enable;
    tiling.hf32TransMode = src.hf32TransMode;
    tiling.fixedShiftValue = src.fixedShiftValue;
}

// ============ Pipeline: convenience assembly (entry body REUSEs full_mn Conv2dFullMNKernel) ===========
template <typename FmapT, typename WeightT, typename OutputT, typename BiasT, typename TilingData>
struct Abl1FullLoadKernelPipeline {
    using BlockCtxT = BlockCtx<FmapT, WeightT, OutputT, BiasT>;

    __aicore__ inline void operator()(const TilingData& tiling, GM_ADDR x, GM_ADDR filter, GM_ADDR bias,
                                      GM_ADDR y) const
    {
        full_mn::Conv2dFullMNKernel<
            BlockScheduler<BlockCtxT, TilingData>,
            BatchProcessor<BlockCtxT, TilingData, Abl1FullLoadKernelProcessor<BlockCtxT, TilingData>>,
            BlockCtxT, TilingData>
            kernel;
        kernel(tiling, x, filter, bias, y);
    }
};

} // namespace abl1_fullload

#endif // ABL1_FULLLOAD_PIPELINE_H
