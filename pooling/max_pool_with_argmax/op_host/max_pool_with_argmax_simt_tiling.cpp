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
 * \file max_pool_with_argmax_simt_tiling.cpp
 * \brief
 */
#include <cctype>
#include <algorithm>
#include "tiling_base/tiling_templates_registry.h"
#include "max_pool_with_argmax_simt_tiling.h"

using namespace AscendC;
using namespace ge;
namespace optiling {
static constexpr int64_t NAN_BASE = 100;

ge::graphStatus MaxPoolWithArgmaxTilingSIMT::DoOpTiling()
{
    tiling.set_nDim(inputData.nInput);
    tiling.set_cDim(inputData.cInput);
    tiling.set_hInDim(inputData.inputShape[H_IDX_]);
    tiling.set_wInDim(inputData.inputShape[W_IDX_]);
    tiling.set_hOutDim(inputData.outShape[H_IDX_]);
    tiling.set_wOutDim(inputData.outShape[W_IDX_]);
    tiling.set_kSizeH(inputData.kernelSize[H_IDX_]);
    tiling.set_kSizeW(inputData.kernelSize[W_IDX_]);
    tiling.set_stridesH(inputData.stride[H_IDX_]);
    tiling.set_stridesW(inputData.stride[W_IDX_]);
    tiling.set_padH(inputData.pad[H_IDX_]);
    tiling.set_padW(inputData.pad[W_IDX_]);
    tiling.set_includeBatchInIndex(inputData.includeBatchInIndex);

    outputDataCount = tiling.get_nDim() * tiling.get_cDim() * tiling.get_hOutDim() * tiling.get_wOutDim();
    int64_t threads = std::min(outputDataCount, MAX_THREAD_NUM);
    int64_t blockNum = Ops::Base::CeilDiv(outputDataCount, threads);
    blockNum = std::min(blockNum, static_cast<int64_t>(coreNum));
    context_->SetBlockDim(blockNum);
    tiling.set_threadNums(threads);
    tiling.set_blockNums(blockNum);

    return ge::GRAPH_SUCCESS;
}

uint64_t MaxPoolWithArgmaxTilingSIMT::GetTilingKey() const
{
    uint64_t tilingKey = 0;
    if (inputData.inputFormat == ge::Format::FORMAT_NHWC && outputDataCount <= MAX_INT32) {
        tilingKey = SIMT_NHWC_TILING_KEY_INT32; // 500002
    } else if (inputData.inputFormat == ge::Format::FORMAT_NCHW && outputDataCount <= MAX_INT32) {
        tilingKey = SIMT_NCHW_TILING_KEY_INT32; // 500001
    } else if (inputData.inputFormat == ge::Format::FORMAT_NHWC && outputDataCount > MAX_INT32) {
        tilingKey = SIMT_NHWC_TILING_KEY_INT64; // 500012
    } else if (inputData.inputFormat == ge::Format::FORMAT_NCHW && outputDataCount > MAX_INT32) {
        tilingKey = SIMT_NCHW_TILING_KEY_INT64; // 500011
    } 

    return tilingKey + NAN_BASE * static_cast<uint64_t>(inputData.nanProp);
}

ge::graphStatus MaxPoolWithArgmaxTilingSIMT::PostTiling()
{
    OP_CHECK_IF(
        context_->GetRawTilingData()->GetCapacity() < tiling.GetDataSize(),
        OP_LOGE(
            context_, "tiling data's[%zu] is larger than capacity[%zu].", tiling.GetDataSize(),
            context_->GetRawTilingData()->GetCapacity()),
        return ge::GRAPH_FAILED);
    tiling.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void MaxPoolWithArgmaxTilingSIMT::DumpTilingInfo()
{
    std::ostringstream info;
    info << "nDim: " << tiling.get_nDim();
    info << ", hInDim: " << tiling.get_hInDim();
    info << ", wInDim: " << tiling.get_wInDim();
    info << ", cDim: " << tiling.get_cDim();
    info << ", hOutDim: " << tiling.get_hOutDim();
    info << ", wOutDim: " << tiling.get_wOutDim();
    info << ", kSizeH: " << tiling.get_kSizeH();
    info << ", kSizeW: " << tiling.get_kSizeW();
    info << ", stridesH: " << tiling.get_stridesH();
    info << ", stridesW: " << tiling.get_stridesW();
    info << ", padH: " << tiling.get_padH();
    info << ", padW: " << tiling.get_padH();
    info << ", includeBatchInIndex: " << tiling.get_includeBatchInIndex();
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}


REGISTER_TILING_TEMPLATE("MaxPoolWithArgmax", MaxPoolWithArgmaxTilingSIMT, 100);
} // namespace optiling