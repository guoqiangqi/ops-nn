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
 * \file max_pool_grad_tiling_simt.cpp.cpp
 * \brief
 */
#include <cctype>
#include <algorithm>
#include "log/log.h"
#include "util/math_util.h"
#include "error_util.h"
#include "tiling_base/tiling_base.h"
#include "tiling_base/tiling_templates_registry.h"
#include "max_pool_grad_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "platform/platform_info.h"
#include "tiling_base/tiling_util.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace optiling {
static constexpr uint64_t DCACHE_SIZE = 128 * 1024UL;

bool MaxPoolGradTiling::IsCapable()
{
    return true;
}

ge::graphStatus MaxPoolGradTiling::DoLibApiTiling()
{
    tilingData_->nDim = inputData.nX;
    tilingData_->cDim = inputData.cX;
    tilingData_->hInDim = inputData.hX;
    tilingData_->wInDim = inputData.wX;
    tilingData_->hOutDim = inputData.hGrad;
    tilingData_->wOutDim = inputData.wGrad;
    tilingData_->kSizeH = inputData.hKernel;
    tilingData_->kSizeW = inputData.wKernel;
    tilingData_->stridesH = inputData.hStride;
    tilingData_->stridesW = inputData.wStride;
    tilingData_->padH = inputData.hPad;
    tilingData_->padW = inputData.wPad;
    tilingData_->dilationH = inputData.hDilation;
    tilingData_->dilationW = inputData.wDilation;
    tilingData_->ceilMode = inputData.ceilMode;

    outputDataCount = tilingData_->nDim * tilingData_->cDim * tilingData_->hOutDim * tilingData_->wOutDim;
    int64_t threads = std::min(outputDataCount, MAX_THREAD_NUM);
    int64_t blockNum = Ops::Base::CeilDiv(outputDataCount, threads);
    blockNum = std::min(blockNum, static_cast<int64_t>(coreNum));
    context_->SetBlockDim(blockNum);
    tilingData_->threadNums = threads;
    tilingData_->blockNums = blockNum;
    return ge::GRAPH_SUCCESS;
}

uint64_t MaxPoolGradTiling::GetTilingKey() const
{
    int64_t planeSize = (inputData.inputFormat = ge::Format::FORMAT_NHWC) ? = inputData.cX * inputData.hX * inputData.wX : inputData.hX * inputData.wX
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.hX * inputData.wX;
    uint32_t idxDtype = planeSize <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isBiggerThanInt32 = outDataCount > static_cast<int64_t>(MAX_INT32) ? TPL_INT32 :TPL_INT64;
    uint32_t isChannelLast = (inputData.inputFormat == ge::Format::FORMAT_NHWC) ? 1 : 0;
    uint32_t isSimt = 1;
    uint32_t isCheckRange = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, isCheckRange, isBiggerThanInt32);
}

ge::graphStatus MaxPoolGradTiling::PostTiling()
{
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.hX * inputData.wX;
    int64_t threads = std::min(outDataCount, MAX_THREAD_NUM);
    int64_t blockNum = Ops::Base::CeilDiv(outDataCount, threads);
    blockNum = std::min(blockNum, static_cast<int64_t>(coreNum));
    context_->SetBlockDim(blockNum);
    context_->SetLocalMemorySize(ubSize - DCACHE_SIZE);
    return ge::GRAPH_SUCCESS;
}

void MaxPoolGradTiling::DumpTilingInfo()
{
    std::string str;
    str += " threadNums:" + std::to_string(tilingData_->threadNums);
    str += " blockNums:" + std::to_string(tilingData_->blockNums);
    str += " nDim:" + std::to_string(tilingData_->nDim);
    str += " cDim:" + std::to_string(tilingData_->cDim);
    str += " hInDim:" + std::to_string(tilingData_->hInDim);
    str += " wInDim:" + std::to_string(tilingData_->wInDim);
    str += " hOutDim:" + std::to_string(tilingData_->hOutDim);
    str += " wOutDim:" + std::to_string(tilingData_->wOutDim);
    str += " kSizeH:" + std::to_string(tilingData_->kSizeH);
    str += " kSizeW:" + std::to_string(tilingData_->kSizeW);
    str += " stridesH:" + std::to_string(tilingData_->stridesH);
    str += " stridesW:" + std::to_string(tilingData_->stridesW);
    str += " padH:" + std::to_string(tilingData_->padH);
    str += " padW:" + std::to_string(tilingData_->padW);
    str += " dilationH:" + std::to_string(tilingData_->dilationH);
    str += " dilationW:" + std::to_string(tilingData_->dilationW);
    str += " ceilMode:" + std::to_string(tilingData_->ceilMode);
    str += " idxDtype:" + std::to_string(tilingData_->idxDtype);
    str += " isChannelLast:" + std::to_string(tilingData_->isChannelLast);
    OP_LOGI(context_, "%s", str.c_str());
}

REGISTER_OPS_TILING_TEMPLATE(MaxPoolGrad, MaxPoolGradTiling, 0);
} // namespace optiling