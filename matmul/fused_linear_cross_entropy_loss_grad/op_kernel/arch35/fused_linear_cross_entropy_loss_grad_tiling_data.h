/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_linear_cross_entropy_loss_grad_tiling_data.h
 * \brief Shared host/device tiling data for fused_linear_cross_entropy_loss_grad.
 *
 * Filled by host via the kernel-side overload of MatmulApiTiling::GetTiling and
 * passed to Matmul::Init by stack pointer (tiling metadata must never go via UB/L1).
 */

#ifndef FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_TILING_DATA_H
#define FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_TILING_DATA_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

using FlcegTCubeTiling = AscendC::tiling::TCubeTiling;

constexpr uint32_t FLCEG_STRIPES_PER_WAVE = 2;

#pragma pack(push, 8)
struct alignas(8) FusedLinearCrossEntropyLossGradTilingData {
    int64_t bt;               // Token count (BT=0 empty tensor allowed)
    int64_t v;                // Vocab shard size
    int64_t h;                // Hidden dim (H=0 empty output allowed)
    // Target mask layout: 1 = uint8 bitmap (LSB-first unpacking), 0 = bool per-element
    uint32_t maskIsBitmap;
    uint32_t blockDim;        // Core group count, obtained at runtime (never hardcode)
    // Stage 2 Vector: U = (P - onehot * (1 - maskBit)) * grad (subtract first, then multiply)
    uint32_t vecBtTile;       // Row tile rb (16; <=32 due to 2D strided DataCopy blockCount limit)
    uint32_t vecVTile;        // Col tile cb (host adaptive, 16-aligned)
    uint32_t vecRowCnt;       // ceil(BT / rb)
    uint32_t vecRowTail;      
    uint32_t vecColCnt;       // ceil(V / cb)
    uint32_t vecColTail;      
    uint32_t vecTileCnt;      // vecRowCnt * vecColCnt
    // Stage 3 dual backward GEMMs (K not split across cores, enAtomic=0, FP32 L0C accumulation)
    FlcegTCubeTiling dgradT;  // SetShape(M=BT, N=H, K=V): A=U (transA=false), B=weight
    FlcegTCubeTiling wgradT;  // SetShape(M=V, N=H, K=BT): A=U (transA=true), B=input
    FlcegTCubeTiling fwdT;    // memSave only: SetShape(M=stripeRows, N=V, K=H): A=input, B=weight (transB)
    uint32_t dgradBlockCnt;   // dgradMIdxCnt * dgradNIdxCnt
    uint32_t wgradBlockCnt;   // wgradMIdxCnt * wgradNIdxCnt
    uint32_t dgradMIdxCnt;    // ceil(BT / dgradT.singleCoreM)
    uint32_t dgradNIdxCnt;    // ceil(H / dgradT.singleCoreN)
    uint32_t wgradMIdxCnt;    // ceil(V / wgradT.singleCoreM)
    uint32_t wgradNIdxCnt;    // ceil(H / wgradT.singleCoreN)
    int32_t dgradTailM;       
    int32_t dgradTailN;       
    int32_t wgradTailM;       
    int32_t wgradTailN;       
    // Stage 1 fwd GEMM stripes (memSave mode only; zero in high-perf mode)
    uint32_t stripeRows;      // Rows per stripe R (128; 16-aligned, >= rb, multiple of rb)
    uint32_t stripeCnt;       // ceil(BT / R)
    uint32_t stripeTailRows;  
    uint32_t waveCnt;         // ceil(stripeCnt / 2), double-buffer slots (slot = stripe % 2)
    uint32_t fwdMIdxCnt;      // ceil(R / fwdT.singleCoreM)
    uint32_t fwdNIdxCnt;      // ceil(V / fwdT.singleCoreN)
    // Workspace layout (GM, host computed, 32B aligned); logits slots sit right after U
    int64_t wsUSize;          // U size: BT * V * sizeof(inDtype); 0 when BT=0
};
#pragma pack(pop)

#endif  // FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_TILING_DATA_H
