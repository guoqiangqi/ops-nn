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
 * \file adaptive_avg_pool3d_multi_w_tiling.cpp
 * \brief
 */

#include <cstdint>
#include <sstream>
#include "adaptive_avg_pool3d_multi_w_tiling.h"

namespace optiling {

constexpr uint64_t MULTI_W_RESERVE_UB_SIZE = 10UL * 1024UL;
constexpr uint64_t MULTI_W_MAX_INPUT_W_NUM = 4095;
// UB size cap for template selection compatibility with 910 (128KB UB)
constexpr uint64_t MULTI_W_COMPAT_UB_CAP = 128UL * 1024UL;
constexpr uint64_t MULTI_W_COMPAT_INDEX_BUF_SIZE = 3UL * 1024UL;

bool AdaptiveAvgPool3dMultiWTiling::IsCapable()
{
    OP_TILING_CHECK(
        GetAndCheckDataFormat() != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetAndCheckDataFormat fail."), return false);
    if (input_.dataFormat != ge::Format::FORMAT_NDHWC) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dMultiWTiling only support NDHWC format");
        return false;
    }

    if (ge::GetSizeByDataType(input_.xDtype) == 0) {
        return false;
    }

    multiWInfo_.vfLen = Ops::Base::GetVRegSize(context_) / ge::GetSizeByDataType(input_.xDtype);
    multiWInfo_.alignNum = Ops::Base::GetUbBlockSize(context_) / ge::GetSizeByDataType(input_.xDtype);
    uint64_t cappedUbSize = input_.ubSize > MULTI_W_COMPAT_UB_CAP ? MULTI_W_COMPAT_UB_CAP : input_.ubSize;
    multiWInfo_.availableUbSize = cappedUbSize - MULTI_W_RESERVE_UB_SIZE - MULTI_W_COMPAT_INDEX_BUF_SIZE;

    int32_t dataTypeSize = ge::GetSizeByDataType(input_.xDtype);
    int32_t needCast = (input_.xDtype == ge::DT_FLOAT) ? 0 : 1;

    uint64_t cLengthAligned = Ops::Base::CeilAlign(input_.cIn, multiWInfo_.alignNum);
    multiWInfo_.maxWindowWLength = (input_.wOut + input_.wIn + input_.wOut - 1UL) / input_.wOut;

    uint64_t windowWNum = (multiWInfo_.availableUbSize / cLengthAligned - sizeof(float) * needCast) /
        ((multiWInfo_.maxWindowWLength + 1UL) * static_cast<uint64_t>(dataTypeSize) + sizeof(float));

    if (windowWNum == 0UL) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dMultiWTiling: UB too small for multi_w mode");
        return false;
    }

    windowWNum = windowWNum * multiWInfo_.maxWindowWLength < MULTI_W_MAX_INPUT_W_NUM ?
        windowWNum : MULTI_W_MAX_INPUT_W_NUM / multiWInfo_.maxWindowWLength;
    multiWInfo_.windowWNum = windowWNum < input_.wOut ? windowWNum : input_.wOut;

    bool isCapable = multiWInfo_.windowWNum > 0;
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dMultiWTiling IsCapable: %s", isCapable ? "true" : "false");
    return isCapable;
}

void AdaptiveAvgPool3dMultiWTiling::ComputeCoreTiling()
{
    uint64_t outputNum = input_.nIn * input_.dOut * input_.hOut * input_.wOut;
    if (outputNum <= input_.coreNum) {
        multiWInfo_.formerNum = outputNum;
        multiWInfo_.formerLength = 1UL;
        multiWInfo_.tailLength = 0UL;
        multiWInfo_.useCoreNum = outputNum;
    } else if (outputNum % input_.coreNum == 0UL) {
        multiWInfo_.formerNum = input_.coreNum;
        multiWInfo_.formerLength = outputNum / input_.coreNum;
        multiWInfo_.tailLength = 0UL;
        multiWInfo_.useCoreNum = input_.coreNum;
    } else {
        multiWInfo_.formerNum = outputNum % input_.coreNum;
        multiWInfo_.formerLength = outputNum / input_.coreNum + 1UL;
        multiWInfo_.tailLength = outputNum / input_.coreNum;
        multiWInfo_.useCoreNum = input_.coreNum;
    }
}

void AdaptiveAvgPool3dMultiWTiling::ComputeUBTiling()
{
    // windowWNum already computed in IsCapable
}

void AdaptiveAvgPool3dMultiWTiling::SetTilingData()
{
    AdaptivePool3DTiling::AdaptivePool3dMultiWTilingData* tilingData =
        context_->GetTilingData<AdaptivePool3dMultiWTilingData>();
    OP_CHECK_IF(tilingData == nullptr, OP_LOGE(context_->GetNodeName(), "tilingData is null"), return);

    tilingData->dimC = input_.cIn;
    tilingData->inD = input_.dIn;
    tilingData->inH = input_.hIn;
    tilingData->inW = input_.wIn;
    tilingData->outD = input_.dOut;
    tilingData->outH = input_.hOut;
    tilingData->outW = input_.wOut;
    tilingData->formerLength = multiWInfo_.formerLength;
    tilingData->formerNum = multiWInfo_.formerNum;
    tilingData->tailLength = multiWInfo_.tailLength;
    tilingData->windowWNum = multiWInfo_.windowWNum;
    tilingData->maxWindowWLength = multiWInfo_.maxWindowWLength;
    tilingData->useCoreNum = multiWInfo_.useCoreNum;
}

void AdaptiveAvgPool3dMultiWTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "dimC: " << input_.cIn;
    info << ", useCoreNum: " << multiWInfo_.useCoreNum;
    info << ", inD: " << input_.dIn;
    info << ", inH: " << input_.hIn;
    info << ", inW: " << input_.wIn;
    info << ", outD: " << input_.dOut;
    info << ", outH: " << input_.hOut;
    info << ", outW: " << input_.wOut;
    info << ", formerLength: " << multiWInfo_.formerLength;
    info << ", formerNum: " << multiWInfo_.formerNum;
    info << ", tailLength: " << multiWInfo_.tailLength;
    info << ", windowWNum: " << multiWInfo_.windowWNum;
    info << ", maxWindowWLength: " << multiWInfo_.maxWindowWLength;
    info << std::endl;

    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

ge::graphStatus AdaptiveAvgPool3dMultiWTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dMultiWTiling DoOpTiling start.");
    ComputeCoreTiling();
    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool3dMultiWTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(TPL_MODE_3, TPL_DTYPE_0, TPL_MULTI_MODE_1, TPL_DATA_FORMAT_MODE_0);
}

ge::graphStatus AdaptiveAvgPool3dMultiWTiling::PostTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dMultiWTiling PostTiling start.");
    context_->SetBlockDim(multiWInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3d, AdaptiveAvgPool3dMultiWTiling, 3);
} // namespace optiling
