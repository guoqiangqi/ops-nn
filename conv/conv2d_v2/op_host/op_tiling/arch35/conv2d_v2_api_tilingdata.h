/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv2d_v2_api_tilingdata.h
 * \brief
 */

#ifndef ASCENDC_TILING_CONV2D_V2_API_TILINGDATA_H
#define ASCENDC_TILING_CONV2D_V2_API_TILINGDATA_H

#include "register/tilingdata_base.h"

// sizeof(TConv2DTiling) must algin with 8Byte, type sort
namespace optiling {

// Bitfield struct for packing tiling flags into a single uint32_t
struct ConvTilingFlags {
    uint32_t biasFullLoadFlag      : 1;  // bit 0
    uint32_t fixpParamsFullLoadFlag: 1;  // bit 1
    uint32_t hf32Enable            : 1;  // bit 2
    uint32_t hf32TransMode         : 1;  // bit 3
    uint32_t hasBias               : 1;  // bit 4
    uint32_t hasScale              : 1;  // bit 5
    uint32_t dualOutput            : 1;  // bit 6
    uint32_t quantMode0            : 2;  // bits 7-8
    uint32_t reluMode0             : 2;  // bits 9-10
    uint32_t clipMode0             : 2;  // bits 11-12
    uint32_t quantMode1            : 2;  // bits 13-14
    uint32_t reluMode1             : 2;  // bits 15-16
    uint32_t clipMode1             : 2;  // bits 17-18
    uint32_t roundMode             : 2;  // bits 19-20
    uint32_t iterateMNOrder        : 1;  // bit 21
    uint32_t reserved              : 10; // bits 22-31
};
BEGIN_TILING_DATA_DEF(TConv2DTiling)
// Hot-path fields (accessed in innermost loops) - placed first for better cache locality
TILING_DATA_FIELD_DEF(uint32_t, kL0);
TILING_DATA_FIELD_DEF(uint32_t, nL0);
TILING_DATA_FIELD_DEF(uint32_t, multiKAL1);  // CeilDiv(kAL1, kL0)
TILING_DATA_FIELD_DEF(uint32_t, multiKBL1);  // CeilDiv(kBL1, kL0)
TILING_DATA_FIELD_DEF(uint32_t, flags);
TILING_DATA_FIELD_DEF(uint64_t, load3dConfig1Base);
TILING_DATA_FIELD_DEF(uint32_t, hoL0);
TILING_DATA_FIELD_DEF(uint32_t, woL0);
TILING_DATA_FIELD_DEF(uint32_t, kAL1);
TILING_DATA_FIELD_DEF(uint32_t, kBL1);
TILING_DATA_FIELD_DEF(uint32_t, nBL1);
TILING_DATA_FIELD_DEF(uint32_t, hoL1);
TILING_DATA_FIELD_DEF(uint32_t, woL1);
TILING_DATA_FIELD_DEF(uint32_t, multiNBL1);
// Frequently accessed fields
TILING_DATA_FIELD_DEF(uint32_t, singleCoreCi);
TILING_DATA_FIELD_DEF(uint32_t, singleCoreCo);
TILING_DATA_FIELD_DEF(uint32_t, singleCoreHo);
TILING_DATA_FIELD_DEF(uint32_t, singleCoreWo);
TILING_DATA_FIELD_DEF(uint32_t, singleCoreBatch);
TILING_DATA_FIELD_DEF(uint32_t, kernelHxkernelW);
TILING_DATA_FIELD_DEF(uint32_t, kernelH);
TILING_DATA_FIELD_DEF(uint32_t, kernelW);
TILING_DATA_FIELD_DEF(uint32_t, strideH);
TILING_DATA_FIELD_DEF(uint32_t, strideW);
TILING_DATA_FIELD_DEF(uint32_t, dilationH);
TILING_DATA_FIELD_DEF(uint32_t, dilationW);
TILING_DATA_FIELD_DEF(uint32_t, mStep);
TILING_DATA_FIELD_DEF(uint32_t, kStep);
TILING_DATA_FIELD_DEF(uint32_t, nStep);
TILING_DATA_FIELD_DEF(uint32_t, fmapKStride);
TILING_DATA_FIELD_DEF(uint32_t, weightKStride);
TILING_DATA_FIELD_DEF(uint32_t, innerBatch);
// Pre-computed K-direction values (computed in host to reduce kernel scalar ops)
// Note: ddr2l0LoopK, maxKL0Iter, kL0Tail depend on singleCoreCi which may vary per-core
// We pre-compute for the common case (non-tail cores) using singleCoreCi from tiling
TILING_DATA_FIELD_DEF(uint32_t, ddr2l0LoopK);  // CeilDiv(totalKAlignK0, kL0) for common case
TILING_DATA_FIELD_DEF(uint32_t, maxKL0Iter);  // ddr2l0LoopK - 1 for common case
TILING_DATA_FIELD_DEF(uint32_t, kL0Tail);      // totalKAlignK0 % kL0 for common case
// Pre-computed batch sizes and dilated kernel sizes
TILING_DATA_FIELD_DEF(uint64_t, fmapOneBatchSize);    // orgCi * orgHi * orgWi
TILING_DATA_FIELD_DEF(uint64_t, outputOneBatchSize);  // orgCo * orgHo * orgWo
TILING_DATA_FIELD_DEF(uint32_t, dilatedKernelH);      // 1 + (kernelH - 1) * dilationH
TILING_DATA_FIELD_DEF(uint32_t, dilatedKernelW);       // 1 + (kernelW - 1) * dilationW
// Less frequently accessed fields
TILING_DATA_FIELD_DEF(uint32_t, orgCi);
TILING_DATA_FIELD_DEF(uint32_t, orgCo);
TILING_DATA_FIELD_DEF(uint32_t, orgHi);
TILING_DATA_FIELD_DEF(uint32_t, orgWi);
TILING_DATA_FIELD_DEF(uint32_t, orgHo);
TILING_DATA_FIELD_DEF(uint32_t, orgWo);
TILING_DATA_FIELD_DEF(uint32_t, orgHixWi);
TILING_DATA_FIELD_DEF(uint32_t, pBufferFlag);
TILING_DATA_FIELD_DEF(uint32_t, groups);
TILING_DATA_FIELD_DEF(uint32_t, enlarge);
TILING_DATA_FIELD_DEF(uint32_t, singleCoreGroups);
TILING_DATA_FIELD_DEF(uint32_t, singleCoreGroupOpt);
TILING_DATA_FIELD_DEF(uint32_t, bUbNStep);
TILING_DATA_FIELD_DEF(uint32_t, bUbKStep);
TILING_DATA_FIELD_DEF(uint32_t, khUb);
TILING_DATA_FIELD_DEF(uint32_t, kwUb);
TILING_DATA_FIELD_DEF(uint32_t, khL1);
TILING_DATA_FIELD_DEF(uint32_t, kwL1);
TILING_DATA_FIELD_DEF(uint32_t, kernelHxkernelWxkernelD);
TILING_DATA_FIELD_DEF(uint32_t, aL1SpaceSize);
TILING_DATA_FIELD_DEF(uint32_t, cinAInCore);
TILING_DATA_FIELD_DEF(uint32_t, cinATailInCore);
TILING_DATA_FIELD_DEF(uint32_t, cinBInCore);
TILING_DATA_FIELD_DEF(uint32_t, cinBTailInCore);
TILING_DATA_FIELD_DEF(uint32_t, cinOffsetBlockInGM);
TILING_DATA_FIELD_DEF(uint32_t, coutOffsetBlock);
TILING_DATA_FIELD_DEF(uint32_t, nL1DivBlockSize);
// Rarely accessed fields (padding, offsets) - placed last
TILING_DATA_FIELD_DEF(uint32_t, padTop);
TILING_DATA_FIELD_DEF(uint32_t, padBottom);
TILING_DATA_FIELD_DEF(uint32_t, padLeft);
TILING_DATA_FIELD_DEF(uint32_t, padRight);
TILING_DATA_FIELD_DEF(int8_t, offsetx);

END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(TConv2DTilingOp, TConv2DTiling);
}
#endif // ASCENDC_TILING_CONV2D_V2_API_TILINGDATA_H