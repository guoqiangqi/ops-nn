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
 * \file only_bl1_fullload_pipeline.h
 * \brief OnlyBL1FullLoadTiling + Init + OnlyBL1KernelPipeline (entry assembly) for tilingKey=466.
 */

#ifndef ONLY_BL1_FULLLOAD_PIPELINE_H
#define ONLY_BL1_FULLLOAD_PIPELINE_H

#include "only_bl1_fullload_common.h"
#include "only_bl1_fullload_block_ctx.h"
#include "only_bl1_fullload_scheduler.h"
#include "only_bl1_fullload_processor.h"
#include "../full_mn_kernel/full_mn_kernel_pipeline.h"

namespace only_bl1_fullload {

// ============ TilingData decoupled struct (design §4: only fields consumed by this kernel) ============
// Zero-consumption fields of the 466 path (mStep/fmapKStride/weightKStride/multiNBL1/pBufferFlag/...) are
// excluded per kernel analysis §3.5/§7. dtype is carried by template params (DTYPE_X/FILTER/Y/BIAS);
// k0/k0FmapTail are compile-time derived (BlockCtx::GK0 / C0_SIZE/sizeof(FmapT)), no tiling fields.
struct OnlyBL1FullLoadTiling {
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
    uint32_t hoL1; // mAL1
    uint32_t hoL0; // mL0
    uint32_t kAL1;
    uint32_t kBL1;
    uint32_t kL0;
    uint32_t nBL1;
    uint32_t nL0;
    uint32_t cinAInCore;
    uint32_t cinATailInCore;
    uint32_t cinBInCore;
    uint32_t cinBTailInCore;
    uint32_t kStep;
    uint32_t nStep;
    uint32_t nL1DivBlockSize;
    uint32_t coutOffsetBlock; // B Dn2Nz srcDnMatrixStride (host = cin*kh*kw)
    uint32_t aL1SpaceSize;     // AL1 per-buffer size in bytes (host field, InitBuffer passthrough)
    uint64_t unionDataXt;      // Load3D xt bitfield (host pre-encoded)
    uint32_t strideH;
    uint32_t strideW;
    uint32_t dilationH;
    uint32_t dilationW;
    uint32_t padTop;
    uint32_t padLeft;
    uint32_t padRight;
    int8_t offsetx;
    uint8_t hasBias;
    uint8_t biasFullLoadFlag;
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
    tiling.cinBInCore = src.cinBInCore;
    tiling.cinBTailInCore = src.cinBTailInCore;
    tiling.kStep = src.kStep;
    tiling.nStep = src.nStep;
    tiling.nL1DivBlockSize = src.nL1DivBlockSize;
    tiling.coutOffsetBlock = src.coutOffsetBlock;
    tiling.aL1SpaceSize = src.aL1SpaceSize;
    tiling.unionDataXt = src.unionDataXt;
    tiling.strideH = src.strideH;
    tiling.strideW = src.strideW;
    tiling.dilationH = src.dilationH;
    tiling.dilationW = src.dilationW;
    tiling.padTop = src.padTop;
    tiling.padLeft = src.padLeft;
    tiling.padRight = src.padRight;
    tiling.offsetx = src.offsetx;
    tiling.hasBias = src.hasBias;
    tiling.biasFullLoadFlag = src.biasFullLoadFlag;
    tiling.hf32Enable = src.hf32Enable;
    tiling.hf32TransMode = src.hf32TransMode;
    tiling.fixedShiftValue = src.fixedShiftValue;
}

// ============ Pipeline: convenience assembly (entry body REUSEs full_mn Conv2dFullMNKernel) ===========
template <typename FmapT, typename WeightT, typename OutputT, typename BiasT, typename TilingData>
struct OnlyBL1KernelPipeline {
    using BlockCtxT = BlockCtx<FmapT, WeightT, OutputT, BiasT>;

    __aicore__ inline void operator()(const TilingData& tiling, GM_ADDR x, GM_ADDR filter, GM_ADDR bias,
                                      GM_ADDR y) const
    {
        full_mn::Conv2dFullMNKernel<
            BlockScheduler<BlockCtxT, TilingData>,
            BatchProcessor<BlockCtxT, TilingData, OnlyBL1FullLoadKernelProcessor<BlockCtxT, TilingData>>,
            BlockCtxT, TilingData>
            kernel;
        kernel(tiling, x, filter, bias, y);
    }
};

} // namespace only_bl1_fullload

#endif // ONLY_BL1_FULLLOAD_PIPELINE_H
