/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License")
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

/*!
* \file scatter_add_with_sorted_simt_tiling.cpp
* \brief scatter_add_with_sorted_simt_tiling
*/

#include "scatter_add_with_sorted_simt_tiling.h"


namespace optiling {

static constexpr int64_t SIMT_INNER_THRES = 128;
static constexpr int64_t COL_TILING_THRES = 8 * 1024;
static constexpr int64_t DOUBLE = 2;
static constexpr int64_t TEN = 10;
static uint64_t SIMT_SCATTER_ADD_WITH_SORTED_KEY = 30000;

bool ScatterAddWithSortedSimtTiling::IsCapable() 
{
    bool isFloat = (varDtype_ == ge::DT_FLOAT || varDtype_ == ge::DT_FLOAT16 || varDtype_ == ge::DT_BF16);
    if (context_->GetDeterministic() && !isUpdateScalar_ && isFloat) {
        isDeterminTemplate_ = 1;
    }
    bool isSimt = varShape_[1] * updatesDtypeSize_ < SIMT_INNER_THRES;
    return isSimt;
}

void ScatterAddWithSortedSimtTiling::SetTilingData()
{
    tilingData_ = context_->GetTilingData<ScatterAddWithSortedSimtTilingData>();
    tilingData_->varShape[0] = varShape_[0];
    tilingData_->varShape[1] = varShape_[1];
    tilingData_->normBlockIndices = normBlockIndices_;
    tilingData_->tailBlockIndices = tailBlockIndices_;
    tilingData_->isDeterminTemplate = isDeterminTemplate_;
    tilingData_->usedCoreNum = usedCoreNum_;

    return;
}

ge::graphStatus ScatterAddWithSortedSimtTiling::DoOpTiling()

{
    normBlockIndices_ = Ops::Base::CeilDiv(indicesNum_, totalCoreNum_);
    usedCoreNum_ = Ops::Base::CeilDiv(static_cast<int64_t>(indicesNum_), normBlockIndices_);
    tailBlockIndices_ = indicesNum_ - (usedCoreNum_ - 1) * normBlockIndices_;
    SetTilingData();

    return ge::GRAPH_SUCCESS;
}

uint64_t ScatterAddWithSortedSimtTiling::GetTilingKey() const
{
    uint32_t sizeAddrType = ((varShape_[1] * indicesNum_ > INT32_MAX) || (varSize_ > INT32_MAX)) ? 1 : 0;

    uint64_t tilingKey = SIMT_SCATTER_ADD_WITH_SORTED_KEY;
    return tilingKey + sizeAddrType * TEN + isUpdateScalar_;
}

ge::graphStatus ScatterAddWithSortedSimtTiling::GetWorkspaceSize()
{ 
    // auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    // workspacesSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();
    // if (isDeterminTemplate_) {
    //     uint32_t userWorkspacesSize = (usedCoreNum_ * DOUBLE * varShape_[1]) * varTypeSize_ +
    //                                   usedCoreNum_ * DOUBLE * indicesDtypeSize_;
    //     workspacesSize_ += userWorkspacesSize;
    // }

    size_t useWorkspace = 0;
    if (isDeterminTemplate_) {
        useWorkspace += (usedCoreNum_ * DOUBLE * varShape_[1]) * varTypeSize_ + usedCoreNum_ * DOUBLE * indicesDtypeSize_;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = useWorkspace + sysWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterAddWithSortedSimtTiling::PostTiling()
{
    OP_LOGD(context_->GetNodeName(), "ScatterAddWithSortedSimtTiling simt PostTiling enter.");
    // auto workspaces = context_->GetWorkspaceSizes(1);
    // OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    // workspaces[0] = workspacesSize_;

    context_->SetBlockDim(usedCoreNum_);
    context_->SetScheduleMode(1);
    // auto res = context_->SetLocalMemorySize(ubSize_);
    // OP_CHECK_IF(
    //     (res != ge::GRAPH_SUCCESS), OP_LOGE(opName, "SetLocalMemorySize ubSize = %ld failed.", ubSize_),
    //     return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void ScatterAddWithSortedSimtTiling::DumpTilingInfo()
{
    std::ostringstream info;
    info << "tilingKey: " << GetTilingKey();
    info << ", UB Size: " << ubSize_;
    info << ", usedCoreNum: " << tilingData_->usedCoreNum;
    info << ", varShape[0]: " << tilingData_->varShape[0];
    info << ", varShape[1]: " << tilingData_->varShape[1];
    info << ", normBlockIndices: " << tilingData_->normBlockIndices;
    info << ", indicesNum: " << tilingData_->tailBlockIndices;

    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

REGISTER_TILING_TEMPLATE("ScatterAddWithSorted", ScatterAddWithSortedSimtTiling, 1);
}