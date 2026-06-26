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
 * \file adaptive_avg_pool3d_split_c_tiling.cpp
 * \brief
 */

#include <cstdint>
#include <sstream>
#include "adaptive_avg_pool3d_split_c_tiling.h"

namespace optiling {

constexpr uint64_t SPLIT_C_RESERVE_UB_SIZE = 10UL * 1024UL;
// UB size cap for template selection compatibility with 910 (128KB UB)
constexpr uint64_t SPLIT_C_COMPAT_UB_CAP = 128UL * 1024UL;
constexpr uint64_t SPLIT_C_COMPAT_INDEX_BUF_SIZE = 3UL * 1024UL;

bool AdaptiveAvgPool3dSplitCTiling::IsCapable()
{
    OP_TILING_CHECK(
        GetAndCheckDataFormat() != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetAndCheckDataFormat fail."), return false);
    if (input_.dataFormat != ge::Format::FORMAT_NDHWC) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitCTiling only support NDHWC format");
        return false;
    }

    if (ge::GetSizeByDataType(input_.xDtype) == 0) {
        return false;
    }

    splitCInfo_.alignNum = Ops::Base::GetUbBlockSize(context_) / ge::GetSizeByDataType(input_.xDtype);
    uint64_t cappedUbSize = input_.ubSize > SPLIT_C_COMPAT_UB_CAP ? SPLIT_C_COMPAT_UB_CAP : input_.ubSize;
    splitCInfo_.availableUbSize = cappedUbSize - SPLIT_C_RESERVE_UB_SIZE - SPLIT_C_COMPAT_INDEX_BUF_SIZE;

    int32_t dataTypeSize = ge::GetSizeByDataType(input_.xDtype);
    int32_t needCast = (input_.xDtype == ge::DT_FLOAT) ? 0 : 1;

    uint64_t alignC = Ops::Base::CeilAlign(input_.cIn, splitCInfo_.alignNum);

    // split_c mode: UB can hold at most tileLen elements for C dimension
    // Need: input tile (dataTypeSize) + sum buf (float) + cast buf (float * needCast) + output tile (dataTypeSize)
    uint64_t tileLen =
        splitCInfo_.availableUbSize /
        (2UL * static_cast<uint64_t>(dataTypeSize) + sizeof(float) * static_cast<uint64_t>(1 + needCast)) /
        splitCInfo_.alignNum * splitCInfo_.alignNum;

    if (tileLen == 0UL) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitCTiling: UB too small");
        return false;
    }

    // split_c is used when 2*alignC > tileLen (C is too large to fit 2 copies)
    uint64_t doubleC = 2UL * alignC;
    if (doubleC <= tileLen) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitCTiling: C fits in UB, not split_c mode");
        return false;
    }

    splitCInfo_.cTileLength = alignC > tileLen ? tileLen : alignC;

    bool isCapable = splitCInfo_.cTileLength > 0;
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitCTiling IsCapable: %s", isCapable ? "true" : "false");
    return isCapable;
}

void AdaptiveAvgPool3dSplitCTiling::ComputeCoreTiling()
{
    uint64_t outputNum = input_.nIn * input_.dOut * input_.hOut * input_.wOut;
    if (outputNum <= input_.coreNum) {
        splitCInfo_.formerNum = outputNum;
        splitCInfo_.formerLength = 1UL;
        splitCInfo_.tailLength = 0UL;
        splitCInfo_.useCoreNum = outputNum;
    } else if (outputNum % input_.coreNum == 0UL) {
        splitCInfo_.formerNum = input_.coreNum;
        splitCInfo_.formerLength = outputNum / input_.coreNum;
        splitCInfo_.tailLength = 0UL;
        splitCInfo_.useCoreNum = input_.coreNum;
    } else {
        splitCInfo_.formerNum = outputNum % input_.coreNum;
        splitCInfo_.formerLength = outputNum / input_.coreNum + 1UL;
        splitCInfo_.tailLength = outputNum / input_.coreNum;
        splitCInfo_.useCoreNum = input_.coreNum;
    }
}

void AdaptiveAvgPool3dSplitCTiling::ComputeUBTiling()
{
    // cTileLength already computed in IsCapable
}

void AdaptiveAvgPool3dSplitCTiling::SetTilingData()
{
    AdaptivePool3DTiling::AdaptivePool3dSplitCTilingData* tilingData =
        context_->GetTilingData<AdaptivePool3dSplitCTilingData>();
    OP_CHECK_IF(tilingData == nullptr, OP_LOGE(context_->GetNodeName(), "tilingData is null"), return);

    tilingData->dimC = input_.cIn;
    tilingData->cTileLength = splitCInfo_.cTileLength;
    tilingData->inD = input_.dIn;
    tilingData->inH = input_.hIn;
    tilingData->inW = input_.wIn;
    tilingData->outD = input_.dOut;
    tilingData->outH = input_.hOut;
    tilingData->outW = input_.wOut;
    tilingData->formerLength = splitCInfo_.formerLength;
    tilingData->formerNum = splitCInfo_.formerNum;
    tilingData->tailLength = splitCInfo_.tailLength;
    tilingData->useCoreNum = splitCInfo_.useCoreNum;
}

void AdaptiveAvgPool3dSplitCTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "dimC: " << input_.cIn;
    info << ", cTileLength: " << splitCInfo_.cTileLength;
    info << ", useCoreNum: " << splitCInfo_.useCoreNum;
    info << ", inD: " << input_.dIn;
    info << ", inH: " << input_.hIn;
    info << ", inW: " << input_.wIn;
    info << ", outD: " << input_.dOut;
    info << ", outH: " << input_.hOut;
    info << ", outW: " << input_.wOut;
    info << ", formerLength: " << splitCInfo_.formerLength;
    info << ", formerNum: " << splitCInfo_.formerNum;
    info << ", tailLength: " << splitCInfo_.tailLength;
    info << std::endl;

    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

ge::graphStatus AdaptiveAvgPool3dSplitCTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitCTiling DoOpTiling start.");
    ComputeCoreTiling();
    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool3dSplitCTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(TPL_MODE_4, TPL_DTYPE_0, TPL_MULTI_MODE_0, TPL_DATA_FORMAT_MODE_0);
}

ge::graphStatus AdaptiveAvgPool3dSplitCTiling::PostTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitCTiling PostTiling start.");
    context_->SetBlockDim(splitCInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3d, AdaptiveAvgPool3dSplitCTiling, 5);
} // namespace optiling
