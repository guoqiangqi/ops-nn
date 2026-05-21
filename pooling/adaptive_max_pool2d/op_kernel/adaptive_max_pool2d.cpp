/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file adaptive_max_pool2d_arch35.cpp
 * \brief AdaptiveMaxPool2d kernel entry (arch35)
 *
 * Template parameters (matching adaptive_max_pool2d_tiling_key.h):
 *   - D_T_X:   Value data type (float/half/bfloat16_t)
 *   - D_T_IDX: Index type selector (0=int32_t, 1=int64_t)
 */

#include "arch35/adaptive_max_pool2d_compute.h"

using namespace AscendC;
using namespace NsAdaptiveMaxPool2d;

template <typename D_T_X, int D_T_IDX>
__global__ __aicore__ void adaptive_max_pool2d(
    GM_ADDR x, GM_ADDR y, GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AdaptiveMaxPool2dTilingData);
    GET_TILING_DATA_WITH_STRUCT(AdaptiveMaxPool2dTilingData, tilingData, tiling);

    // Map D_T_IDX template param to actual index type
    using T_IDX = typename std::conditional<D_T_IDX == 0, int32_t, int64_t>::type;

    AdaptiveMaxPool2dCompute<D_T_X, T_IDX> op;
    op.Init(x, y, indices, workspace, &tilingData);

    // Main processing loop
    const AdaptiveMaxPool2dTilingData* td = &tilingData;
    uint32_t outBatchSize = td->outBatchSize;

    for (uint32_t globalIdx = op.beginIdx_; globalIdx < op.endIdx_; globalIdx++) {
        uint32_t nc, oh, ow;
        op.DecodeOutputIdx(globalIdx, nc, oh, ow);

        uint32_t hStart, hEnd, wStart, wEnd;
        op.CalcWindowBounds(oh, ow, hStart, hEnd, wStart, wEnd);

        uint32_t curKH = hEnd - hStart;
        uint32_t curKW = wEnd - wStart;
        // Use padded row width for UB size check (DataCopyPad pads rows to 32B)
        uint32_t ubRowElems = AlignUpElemsT<D_T_X>(curKW);
        uint32_t ubWindowSize = curKH * ubRowElems;

        if (ubWindowSize <= td->maxCount) {
            // NO_SPLIT path: entire window fits in UB
            op.ProcessNoSplit(nc, hStart, curKH, wStart, curKW);
        } else if (ubRowElems <= td->maxCount) {
            // SPLIT_H path: single row fits, split along H
            op.ProcessSplitH(nc, hStart, curKH, wStart, curKW);
        } else {
            // SPLIT_W path: single row does not fit, split along W
            op.ProcessSplitW(nc, hStart, curKH, wStart, curKW);
        }

        op.outCount_++;

        // Flush when output buffer is full
        if (op.outCount_ >= outBatchSize) {
            op.CopyOut();
        }
    }

    // Flush remaining results
    op.CopyOut();

    // Free output tensors
    op.outputValQue_.FreeTensor(op.outputValLocal_);
    op.outputIdxQue_.FreeTensor(op.outputIdxLocal_);
}
