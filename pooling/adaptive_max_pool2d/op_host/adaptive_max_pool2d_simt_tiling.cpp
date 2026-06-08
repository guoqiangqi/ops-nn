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
 * \file max_pool2d_with_argmax_v2_simt_tiling.cpp
 * \brief
 */

#include <cctype>
#include <algorithm>
#include "log/log.h"
#include "util/math_util.h"
#include "error_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "adaptive_max_pool2d_simt_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "register/op_impl_registry.h"

namespace optiling{

bool AdaMaxPool2dTilingSIMT::IsCapable()
{
    return true;
}

ge::graphStatus AdaMaxPool2dTilingSIMT::DoOpTiling()
{
    tilingData_.N = input_.N;
    tilingData_.C = input_.C;
    tilingData_.Hi = input_.Hi;
    tilingData_.Wi = input_.Wi;
    tilingData_.Ho = input_.Ho;
    tilingData_.Wo = input_.Wo;
    tilingData_.kMaxSizeH = 0;
    tilingData_.kMaxSizeW = 0;
    tilingData_.coreNums = 0;
    tilingData_.useCoreNum = 0;
    tilingData_.totalIdx = 0;
    tilingData_.blockFactor = 0;
    tilingData_.blockTail = 0;
    tilingData_.ncFactor = 0;
    tilingData_.hoFactor = 0;
    tilingData_.woFactor = 0;
    tilingData_.ncOuter = 0;
    tilingData_.hoOuter = 0;
    tilingData_.woOuter = 0;
    tilingData_.ncTail = 0;
    tilingData_.hoTail = 0;
    tilingData_.woTail = 0;
    int64_t outputDataCount = tilingData_.N * tilingData_.C * tilingData_.Hi * tilingData_.Wi;
    int64_t threads = std::min(outputDataCount, MAX_THREAD_NUM);
    int64_t blockNum = Ops::Base::CeilDiv(outputDataCount, threads);
    blockNum = std::min(blockNum, static_cast<int64_t>(input_.coreNum));
    context_->SetBlockDim(blockNum);
    tilingData_.threadNums = threads;
    tilingData_.blockNums = blockNum;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaMaxPool2dTilingSIMT::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaMaxPool2dTilingSIMT::GetTilingKey() const
{
    uint32_t templateMode = static_cast<uint32_t>(TEMPLATE_MODE_SIMT);
    return GET_TPL_TILING_KEY(templateMode);
}

ge::graphStatus AdaMaxPool2dTilingSIMT::GetWorkspaceSize()
{
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaMaxPool2dTilingSIMT::PostTiling()
{
    AdaptiveMaxPool2dTilingDataSimt* tilingPtr = context_->GetTilingData<AdaptiveMaxPool2dTilingDataSimt>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingPtr);
    *tilingPtr = tilingData_;
    return ge::GRAPH_SUCCESS;
}

void AdaMaxPool2dTilingSIMT::DumpTilingInfo()
{
    std::string str;
    str += " threadNums:" + std::to_string(tilingData_.threadNums);
    str += " blockNums:" + std::to_string(tilingData_.blockNums);
    str += " nDim:" + std::to_string(tilingData_.N);
    str += " cDim:" + std::to_string(tilingData_.C);
    str += " hInDim:" + std::to_string(tilingData_.Hi);
    str += " wInDim:" + std::to_string(tilingData_.Wi);
    str += " hOutDim:" + std::to_string(tilingData_.Ho);
    str += " wOutDim:" + std::to_string(tilingData_.Wo);
    str += " kMaxSizeH:" + std::to_string(tilingData_.kMaxSizeH);
    str += " kMaxSizeW:" + std::to_string(tilingData_.kMaxSizeW);
}

REGISTER_TILING_TEMPLATE("AdaptiveMaxPool2d", AdaMaxPool2dTilingSIMT, 1);
}  // namespace optiling