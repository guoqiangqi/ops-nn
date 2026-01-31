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
 * \file max_pool_v3_big_kernel_nhwc_tiling.cpp
 * \brief big kernel imply for max_pool_v3 nhwc format
 */

#include "max_pool_v3_simt_tiling.h"

namespace optiling {
int64_t outPutDataCount = 0;
constexpr int64_t MAX_INT32 = 2147483647;
static constexpr uint64_t MAX_POOL_V3_TILING_KEY_SIMT_NHWC_INT32 = 511110;
static constexpr uint64_t MAX_POOL_V3_TILING_KEY_SIMT_NCHW_INT32 = 611110;
static constexpr uint64_t MAX_POOL_V3_TILING_KEY_SIMT_NHWC_INT64 = 711110;
static constexpr uint64_t MAX_POOL_V3_TILING_KEY_SIMT_NCHW_INT64 = 811110;



bool MaxPoolV3SIMTTiling::IsCapable()
{   
    if (inputData.inputFormat == ge::Format::FORMAT_NHWC || inputData.inputFormat == ge::Format::FORMAT_NCHW) {
        return true;
    }
    return false;
}

uint64_t MaxPoolV3SIMTTiling::GetTilingKey() const
{   
    outPutDataCount = inputData.batches * inputData.channels * inputData.inputShape[H_DIM] * inputData.inputShape[W_DIM];
    if (inputData.inputFormat == ge::Format::FORMAT_NHWC && outPutDataCount <= MAX_INT32) {
        return MAX_POOL_V3_TILING_KEY_SIMT_NHWC_INT32;
    } else if (inputData.inputFormat == ge::Format::FORMAT_NHWC && outPutDataCount > MAX_INT32) {
        return MAX_POOL_V3_TILING_KEY_SIMT_NHWC_INT64;
    } else if (inputData.inputFormat == ge::Format::FORMAT_NCHW && outPutDataCount <= MAX_INT32) {
        return MAX_POOL_V3_TILING_KEY_SIMT_NCHW_INT32;
    } else if (inputData.inputFormat == ge::Format::FORMAT_NCHW && outPutDataCount > MAX_INT32) {
        return MAX_POOL_V3_TILING_KEY_SIMT_NCHW_INT64;
    }
    return false;
}

void MaxPoolV3SIMTTiling::GetBlockNum()
{
    totalIdx_ = inputData.batches * inputData.outShape[H_DIM] * inputData.outShape[W_DIM];
    blockFactor_ = totalIdx_ / coreNum;
    blockTail_ = totalIdx_ % coreNum;
    if (blockFactor_ == 0) {
        coreNums_ = totalIdx_;
    } else {
        coreNums_ = coreNum;
    }
}

void MaxPoolV3SIMTTiling::SetTilingData()
{
    tiling.set_hInDim(inputData.inputShape[H_DIM]);
    tiling.set_wInDim(inputData.inputShape[W_DIM]);
    tiling.set_hOutDim(inputData.outShape[H_DIM]);
    tiling.set_wOutDim(inputData.outShape[W_DIM]);
    tiling.set_kH(inputData.kernelSize[H_DIM]);
    tiling.set_kW(inputData.kernelSize[W_DIM]);
    tiling.set_sH(inputData.stride[H_DIM]);
    tiling.set_sW(inputData.stride[W_DIM]);
    tiling.set_tPad(inputData.pad[TOP_PAD_INDEX]);
    tiling.set_bPad(inputData.pad[BOTTOM_PAD_INDEX]);
    tiling.set_lPad(inputData.pad[LEFT_PAD_INDEX]);
    tiling.set_rPad(inputData.pad[RIGHT_PAD_INDEX]);
    tiling.set_channel(inputData.channels);
    tiling.set_batches(inputData.batches);
    tiling.set_coreNums(coreNums_);
}

ge::graphStatus MaxPoolV3SIMTTiling::DoOpTiling()
{
    GetBlockNum();
    SetTilingData();
    DumpTilingInfo();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolV3SIMTTiling::PostTiling()
{
    context_->SetBlockDim(coreNums_);
    tiling.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void MaxPoolV3SIMTTiling::DumpTilingInfo()
{
    std::string str;
    str += " hInDim:" + std::to_string(tiling.get_hInDim());
    str += " wInDim:" + std::to_string(tiling.get_wInDim());
    str += " hOutDim:" + std::to_string(tiling.get_hOutDim());
    str += " wOutDim:" + std::to_string(tiling.get_wOutDim());
    str += " kH:" + std::to_string(tiling.get_kH());
    str += " kW:" + std::to_string(tiling.get_kW());
    str += " sH:" + std::to_string(tiling.get_sH());
    str += " sW:" + std::to_string(tiling.get_sW());
    str += " tPad:" + std::to_string(tiling.get_tPad());
    str += " bPad:" + std::to_string(tiling.get_bPad());
    str += " lPad:" + std::to_string(tiling.get_lPad());
    str += " rPad:" + std::to_string(tiling.get_rPad());
    str += " channel:" + std::to_string(tiling.get_channel());
    str += " batches:" + std::to_string(tiling.get_batches());
    str += " coreNums:" + std::to_string(tiling.get_coreNums());
    OP_LOGI(context_->GetNodeName(), "%s", str.c_str());
}

REGISTER_OPS_TILING_TEMPLATE(MaxPoolV3, MaxPoolV3SIMTTiling, 0);

} // namespace optiling
