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
 * \file max_pool3d_with_argmax_v2_simt_tiling.cpp
 * \brief
 */

#include <cctype>
#include <algorithm>
#include "log/log.h"
#include "util/math_util.h"
#include "error_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool3d_with_argmax_v2_simt_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "platform/platform_info.h"
#include "op_host/tiling_util.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace optiling{

static const gert::Shape g_vec_1_shape = {1};
static const int32_t MP_MAX_3D_DIM_ZERO = 0;
static const int32_t MP_MAX_3D_DIM_ONE = 1;
static const int32_t MP_MAX_3D_DIM_TWO = 2;
static const int32_t MP_MAX_3D_DIM_THREE = 3;
static const int32_t MP_MAX_3D_DIM_FOUR = 4;
constexpr uint64_t H_LOCATION = 1;
constexpr uint64_t W_LOCATION = 2;

static const gert::Shape& EnsureNotScalar(const gert::Shape &inShape) {
  if (inShape.IsScalar()) {
    return g_vec_1_shape;
  }
  return inShape;
}

bool MaxPool3DWithArgmaxV2TilingSIMT::IsCapable()
{
    return true;
}

ge::graphStatus MaxPool3DWithArgmaxV2TilingSIMT::GetPlatformInfo()
{
    auto platformPtr = context_->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr = static_cast<const MaxPool3DWithArgmaxV2CompileInfo*>(context_->GetCompileInfo());
        OP_CHECK_IF(
            compileInfoPtr == nullptr, OP_LOGE(context_->GetNodeName(), "compile info is null"),
            return ge::GRAPH_FAILED);
        coreNum = compileInfoPtr->coreNum;

        ubSize = compileInfoPtr->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        coreNum = ascendcPlatform.GetCoreNumAiv();

        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize = ubSizePlatform;
    }
    OP_CHECK_IF(
        coreNum == 0, OP_LOGE(context_->GetNodeName(), "coreNum is 0"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DWithArgmaxV2TilingSIMT::GetShapeAttrsInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    return ge::GRAPH_PARAM_INVALID;
}

ge::graphStatus MaxPool3DWithArgmaxV2TilingSIMT::DoOpTiling()
{
    tilingData_->nDim = inputData.inputShape[N_DIM_];
    tilingData_->cDim = inputData.inputShape[C_DIM_];
    tilingData_->dInDim = inputData.inputShape[D_DIM_];
    tilingData_->hInDim = inputData.inputShape[H_DIM_];
    tilingData_->wInDim = inputData.inputShape[W_DIM_];
    tilingData_->dOutDim = inputData.outShape[D_DIM_];
    tilingData_->hOutDim = inputData.outShape[H_DIM_];
    tilingData_->wOutDim = inputData.outShape[W_DIM_];
    tilingData_->kSizeD = inputData.kernelSize[D_IDX_];
    tilingData_->kSizeH = inputData.kernelSize[H_IDX_];
    tilingData_->kSizeW = inputData.kernelSize[W_IDX_];
    tilingData_->stridesD = inputData.stride[D_IDX_];
    tilingData_->stridesH = inputData.stride[H_IDX_];
    tilingData_->stridesW = inputData.stride[W_IDX_];
    tilingData_->padD = inputData.pad[D_IDX_];
    tilingData_->padH = inputData.pad[H_IDX_];
    tilingData_->padW = inputData.pad[W_IDX_];
    tilingData_->dilationD = inputData.dilation[D_IDX_];
    tilingData_->dilationH = inputData.dilation[H_IDX_];
    tilingData_->dilationW = inputData.dilation[W_IDX_];
    tilingData_->ceilMode = inputData.ceilMode;
    outputDataCount = tilingData_->nDim * tilingData_->cDim * tilingData_->dOutDim * tilingData_->hOutDim * tilingData_->wOutDim;
    int64_t threads = std::min(outputDataCount, MAX_THREAD_NUM);
    int64_t blockNum = Ops::Base::CeilDiv(outputDataCount, threads);
    blockNum = std::min(blockNum, static_cast<int64_t>(coreNum));
    context_->SetBlockDim(blockNum);
    tilingData_->threadNums = threads;
    tilingData_->blockNums = blockNum;
    return ge::GRAPH_SUCCESS;
}

uint64_t MaxPool3DWithArgmaxV2TilingSIMT::GetTilingKey() const
{
    if (inputData.data_format == "ncdhw" && outputDataCount <= MAX_INT32) {
        return SIMT_NCDHW_TILING_KEY_INT32;
    } else if (inputData.data_format == "ndhwc" && outputDataCount <= MAX_INT32) {
        return SIMT_NDHWC_TILING_KEY_INT32;
    } else if (inputData.data_format == "ncdhw" && outputDataCount > MAX_INT32) {
        return SIMT_NCDHW_TILING_KEY_INT64;
    } else if (inputData.data_format == "ndhwc" && outputDataCount > MAX_INT32) {
        return SIMT_NDHWC_TILING_KEY_INT64;
    }
    return SIMT_NCDHW_TILING_KEY_INT32;
}

ge::graphStatus MaxPool3DWithArgmaxV2TilingSIMT::GetWorkspaceSize()
{
    auto sys_workspace = SYS_WORKSPACE_SIZE;
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = static_cast<size_t>(sys_workspace);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DWithArgmaxV2TilingSIMT::PostTiling()
{
    return ge::GRAPH_SUCCESS;
}

void MaxPool3DWithArgmaxV2TilingSIMT::DumpTilingInfo()
{
    std::string str;
    str += " threadNums:" + std::to_string(tilingData_->threadNums);
    str += " blockNums:" + std::to_string(tilingData_->blockNums);
    str += " nDim:" + std::to_string(tilingData_->nDim);
    str += " cDim:" + std::to_string(tilingData_->cDim);
    str += " dInDim:" + std::to_string(tilingData_->dInDim);
    str += " hInDim:" + std::to_string(tilingData_->hInDim);
    str += " wInDim:" + std::to_string(tilingData_->wInDim);
    str += " dOutDim:" + std::to_string(tilingData_->dOutDim);
    str += " hOutDim:" + std::to_string(tilingData_->hOutDim);
    str += " wOutDim:" + std::to_string(tilingData_->wOutDim);
    str += " kSizeD:" + std::to_string(tilingData_->kSizeD);
    str += " kSizeH:" + std::to_string(tilingData_->kSizeH);
    str += " kSizeW:" + std::to_string(tilingData_->kSizeW);
    str += " stridesD:" + std::to_string(tilingData_->stridesD);
    str += " stridesH:" + std::to_string(tilingData_->stridesH);
    str += " stridesW:" + std::to_string(tilingData_->stridesW);
    str += " padD:" + std::to_string(tilingData_->padD);
    str += " padH:" + std::to_string(tilingData_->padH);
    str += " padW:" + std::to_string(tilingData_->padW);
    str += " dilationD:" + std::to_string(tilingData_->dilationD);
    str += " dilationH:" + std::to_string(tilingData_->dilationH);
    str += " dilationW:" + std::to_string(tilingData_->dilationW);
    str += " ceilMode:" + std::to_string(tilingData_->ceilMode);
    OP_LOGI(context_, "%s", str.c_str());
}
REGISTER_TILING_TEMPLATE("MaxPool3DWithArgmaxV2", MaxPool3DWithArgmaxV2TilingSIMT, 2);
}  // namespace optiling