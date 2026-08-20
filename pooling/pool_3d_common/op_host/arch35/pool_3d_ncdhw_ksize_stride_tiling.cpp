/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file pool_3d_ncdhw_ksize_stride_tiling.cpp
 * \brief ksize==stride(无重叠精确切块)NCDHW 池化专有模板 tiling 实现。
 */

#include "op_api/op_util.h"

#include "pool_tiling_templates_registry.h"
#include "pool_3d_ncdhw_ksize_stride_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "util/math_util.h"

namespace optiling {
namespace {
constexpr int64_t ONE = 1;
constexpr int64_t TWO = 2;
constexpr int64_t SIX = 6;
constexpr int64_t RESERVED_UB = 1024;
} // namespace

bool AvgPool3DNcdhwKsizeStrideTiling::IsCapable()
{
    if (inputData_.inputFormat != ge::Format::FORMAT_NCDHW) {
        return false;
    }
    const int64_t kD = inputData_.kernelSize[D_DIM];
    const int64_t kH = inputData_.kernelSize[H_DIM];
    const int64_t kW = inputData_.kernelSize[W_DIM];
    // 仅支持三维 stride==kernel 且 dilation==1
    if (inputData_.stride[D_DIM] != kD || inputData_.stride[H_DIM] != kH || inputData_.stride[W_DIM] != kW) {
        return false;
    }
    if (inputData_.dilation[D_DIM] != ONE || inputData_.dilation[H_DIM] != ONE || inputData_.dilation[W_DIM] != ONE) {
        return false;
    }
    // 仅支持无 pad
    if (inputData_.pad[FRONT_PAD_INDEX] != 0 || inputData_.pad[BACKEND_PAD_INDEX] != 0 ||
        inputData_.pad[TOP_PAD_INDEX] != 0 || inputData_.pad[BOTTOM_PAD_INDEX] != 0 ||
        inputData_.pad[LEFT_PAD_INDEX] != 0 || inputData_.pad[RIGHT_PAD_INDEX] != 0) {
        return false;
    }
    if (kD < ONE || kH < ONE || kW < ONE) {
        return false;
    }
    // UB 预算: 整行输入(in) + 滚动窗和(D) + cast + 输出行累计(acc) + gather暂存(tmp) + 输出(out)
    const int64_t wIn = inputData_.inputShape[W_DIM];
    const int64_t wOut = inputData_.outShape[W_DIM];
    const int64_t wInAlign = ((wIn + 31) / 32) * 32;
    const int64_t wOutAlign = ((wOut + 31) / 32) * 32;
    const int64_t dtypeSize = inputData_.dtypeSize;
    int64_t needBytes = wInAlign * dtypeSize + wInAlign * sizeof(float) + wOutAlign * sizeof(float) +
                        wOutAlign * sizeof(float) + wOutAlign * dtypeSize +
                        (dtypeSize == TWO ? wInAlign * sizeof(float) : 0);
    return (needBytes + RESERVED_UB) <= static_cast<int64_t>(ubSize_);
}

ge::graphStatus AvgPool3DNcdhwKsizeStrideTiling::DoOpTiling()
{
    // 按输出行 (n*dOut*hOut) 切分到各核, 每行输出 wOut 连续
    int64_t rows = static_cast<int64_t>(inputData_.batches) * inputData_.outShape[D_DIM] * inputData_.outShape[H_DIM];
    totalIdx_ = rows;
    coreNums_ = (rows == 0) ? 1 : rows;
    if (coreNums_ > static_cast<int64_t>(coreNum_)) {
        coreNums_ = coreNum_;
    }
    blockFactor_ = totalIdx_ / coreNums_;
    blockTail_ = totalIdx_ % coreNums_;
    isSigOut_ = 0;
    maxCount_ = (inputData_.kernelSize[D_DIM] * inputData_.kernelSize[H_DIM] * inputData_.kernelSize[W_DIM]);
    enableWSlide_ = 0;
    enableWBatch_ = 0;
    wBatchB_ = 0;
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

uint64_t AvgPool3DNcdhwKsizeStrideTiling::GetTilingKey() const
{
    return POOL_3D_TILING_KEY_KSIZE_STRIDE_NCDHW;
}

REGISTER_POOL_TILING_TEMPLATE("AvgPool3D", AvgPool3DNcdhwKsizeStrideTiling, 11);
} // namespace optiling