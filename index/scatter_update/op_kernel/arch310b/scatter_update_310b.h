/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SCATTER_UPDATE_310B_H_
#define SCATTER_UPDATE_310B_H_

#include "kernel_operator.h"
#include "scatter_update_tiling_data.h"

using namespace AscendC;

template <typename VAR_T, typename IDX_T>
class ScatterUpdate310B {
public:
    __aicore__ ScatterUpdate310B(const ScatterUpdateTilingData310B& tilingData) : tilingData_(tilingData) {}

    __aicore__ void Init(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR varRef)
    {
        varGm_.SetGlobalBuffer((__gm__ VAR_T*)(var));
        indicesGm_.SetGlobalBuffer((__gm__ IDX_T*)(indices));
        updatesGm_.SetGlobalBuffer((__gm__ VAR_T*)(updates));
        outGm_.SetGlobalBuffer((__gm__ VAR_T*)(varRef));

        uint64_t colUbBytes = tilingData_.colUbFactor * sizeof(VAR_T);
        uint64_t alignedColUbBytes = (colUbBytes + 31) / 32 * 32;
        if (alignedColUbBytes == 0) {
            alignedColUbBytes = 32;
        }
        pipe_.InitBuffer(rowBuf_, alignedColUbBytes);

        eventIDMTE2ToMTE3_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
        eventIDMTE3ToMTE2_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    }

    __aicore__ void Process()
    {
        // Single-block AIV-only on DAV_3002: CopyAll()'s MTE3 writes
        // are drained by the in-core SetFlag/WaitFlag<MTE3_MTE2>
        // before Scatter() starts. The hardware cross-core barrier is
        // an assert stub on dav_m310, and no cross-core race exists
        // with one block, so no barrier is issued here by design.
        CopyAll();
        Scatter();
    }

private:
    __aicore__ void CopyAll()
    {
        int32_t coreId = GetBlockIdx();
        int32_t rowStart = coreId * static_cast<int32_t>(tilingData_.tileSize);
        int32_t rowEnd = rowStart + static_cast<int32_t>(tilingData_.tileSize);
        if (rowEnd > static_cast<int32_t>(tilingData_.dataAxisDim)) {
            rowEnd = static_cast<int32_t>(tilingData_.dataAxisDim);
        }

        LocalTensor<VAR_T> ub = rowBuf_.template Get<VAR_T>();

        for (int32_t row = rowStart; row < rowEnd; row++) {
            for (uint64_t col = 0; col < tilingData_.colLoop; col++) {
                uint64_t colLen = (col == tilingData_.colLoop - 1) ? tilingData_.colTail : tilingData_.colUbFactor;
                DataCopyExtParams params;
                params.blockCount = 1;
                params.blockLen = static_cast<uint32_t>(colLen * sizeof(VAR_T));
                params.srcStride = 0;
                params.dstStride = 0;
                DataCopyPadExtParams<VAR_T> padParams{false, 0, 0, static_cast<VAR_T>(0)};
                DataCopyPad(ub, varGm_[row * tilingData_.dataPostDim + col * tilingData_.colUbFactor], params,
                            padParams);
                SetFlag<HardEvent::MTE2_MTE3>(eventIDMTE2ToMTE3_);
                WaitFlag<HardEvent::MTE2_MTE3>(eventIDMTE2ToMTE3_);
                DataCopyPad(outGm_[row * tilingData_.dataPostDim + col * tilingData_.colUbFactor], ub, params);
                SetFlag<HardEvent::MTE3_MTE2>(eventIDMTE3ToMTE2_);
                WaitFlag<HardEvent::MTE3_MTE2>(eventIDMTE3ToMTE2_);
            }
        }
    }

    __aicore__ void Scatter()
    {
        int32_t coreId = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        if (coreNum <= 0) {
            return;
        }
        uint64_t idxPerCore = (tilingData_.idxLen + coreNum - 1) / coreNum;
        uint64_t idxStart = coreId * idxPerCore;
        uint64_t idxEnd = idxStart + idxPerCore;
        if (idxEnd > tilingData_.idxLen) {
            idxEnd = tilingData_.idxLen;
        }

        LocalTensor<VAR_T> ub = rowBuf_.template Get<VAR_T>();

        for (uint64_t j = idxStart; j < idxEnd; j++) {
            IDX_T idx = indicesGm_.GetValue(j);
            if (idx < 0 || static_cast<uint64_t>(idx) >= tilingData_.dataAxisDim) {
                continue;
            }

            for (uint64_t col = 0; col < tilingData_.colLoop; col++) {
                uint64_t colLen = (col == tilingData_.colLoop - 1) ? tilingData_.colTail : tilingData_.colUbFactor;
                DataCopyExtParams params;
                params.blockCount = 1;
                params.blockLen = static_cast<uint32_t>(colLen * sizeof(VAR_T));
                params.srcStride = 0;
                params.dstStride = 0;
                DataCopyPadExtParams<VAR_T> padParams{false, 0, 0, static_cast<VAR_T>(0)};
                DataCopyPad(ub, updatesGm_[j * tilingData_.dataPostDim + col * tilingData_.colUbFactor], params,
                            padParams);
                SetFlag<HardEvent::MTE2_MTE3>(eventIDMTE2ToMTE3_);
                WaitFlag<HardEvent::MTE2_MTE3>(eventIDMTE2ToMTE3_);
                DataCopyPad(outGm_[idx * tilingData_.dataPostDim + col * tilingData_.colUbFactor], ub, params);
                SetFlag<HardEvent::MTE3_MTE2>(eventIDMTE3ToMTE2_);
                WaitFlag<HardEvent::MTE3_MTE2>(eventIDMTE3ToMTE2_);
            }
        }
    }

private:
    const ScatterUpdateTilingData310B& tilingData_;
    GlobalTensor<VAR_T> varGm_;
    GlobalTensor<IDX_T> indicesGm_;
    GlobalTensor<VAR_T> updatesGm_;
    GlobalTensor<VAR_T> outGm_;
    TPipe pipe_;
    TBuf<QuePosition::VECCALC> rowBuf_;
    int32_t eventIDMTE2ToMTE3_ = 0;
    int32_t eventIDMTE3ToMTE2_ = 0;
};

#endif
