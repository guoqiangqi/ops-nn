/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_tiling_simt.cpp
 * \brief SIMT tiling implementation for Embedding operator.
 */
#include "embedding_tiling_simt.h"

namespace optiling {

const static int64_t SIMD_TWO_DIM_THRES = 2048;
const static int64_t RATIO_THRES = 32;
const static int32_t NUM_TWO = 2;
const static int64_t MAX_THREAD_NUM = 2048;
#ifdef DAVID_FPGA
const static int64_t SMALL_CASE_THREAD_NUM = 64;
#else
const static int64_t SMALL_CASE_THREAD_NUM = 128;
#endif

ge::graphStatus EmbeddingTilingBase::SimtTwoDimTiling()
{
    int16_t threadNum = MAX_THREAD_NUM;
    while ((threadNum >= NUM_TWO * SMALL_CASE_THREAD_NUM) &&
           (Ops::Base::CeilDiv(ySize_, static_cast<int64_t>(threadNum)) < (aivNum_ / NUM_TWO))) {
        threadNum = threadNum / static_cast<int16_t>(NUM_TWO);
    }
    simtTwoDimTilingData_.set_threadNum(threadNum);
    simtTwoDimTilingData_.set_gatherDimSize(gatherDimSize_);
    simtTwoDimTilingData_.set_innerSize(innerSize_);
    int64_t perCoreElements = Ops::Base::CeilDiv(ySize_, aivNum_);
    if (ySize_ < threadNum) {
        simtTwoDimTilingData_.set_needCoreNum(1);
        simtTwoDimTilingData_.set_perCoreElements(ySize_);
        simtTwoDimTilingData_.set_lastCoreElements(ySize_);
        needCoreNum_ = 1;
        return ge::GRAPH_SUCCESS;
    }

    perCoreElements = (perCoreElements + threadNum - 1) / threadNum * threadNum; // 对齐到threadNum_的倍数
    needCoreNum_ = Ops::Base::CeilDiv(ySize_, perCoreElements);
    int64_t lastCoreElements = ySize_ - perCoreElements * (needCoreNum_ - 1);
    simtTwoDimTilingData_.set_needCoreNum(needCoreNum_);
    simtTwoDimTilingData_.set_perCoreElements(perCoreElements);
    simtTwoDimTilingData_.set_lastCoreElements(lastCoreElements);
    return ge::GRAPH_SUCCESS;
}

bool EmbeddingTilingBase::IsSimtTwoDim()
{
    bool isTwoDim = batchSize_ == 1 && outerSize_ == 1;
    bool isSimd = innerSize_ * improveDtypeSize_ >= SIMD_TWO_DIM_THRES &&
                  batchSize_ * outerSize_ * gatherSize_ >= RATIO_THRES;
    return isTwoDim && (!isSimd);
}

void EmbeddingTilingBase::ShowSimtTilingData()
{
    OP_LOGI(opName_,
            "simtTwoDimTilingData is needCoreNum: %d, threadNum is: %d, gatherDimSize: %d,"
            "innerSize: %d, perCoreElements: %d, lastCoreElements: %d",
            simtTwoDimTilingData_.get_needCoreNum(), simtTwoDimTilingData_.get_threadNum(),
            simtTwoDimTilingData_.get_gatherDimSize(), simtTwoDimTilingData_.get_innerSize(),
            simtTwoDimTilingData_.get_perCoreElements(), simtTwoDimTilingData_.get_lastCoreElements());
}

} // namespace optiling
