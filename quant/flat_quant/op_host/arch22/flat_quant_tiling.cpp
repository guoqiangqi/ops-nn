/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "flat_quant_tiling.h"

namespace optiling {

ge::graphStatus FlatQuantArch22Tiling::InitializeInputsAndAttributes()
{
    if (!CheckCommonTensorNull()) {
        return ge::GRAPH_FAILED;
    }
    auto groupListTensor = tilingContext_->GetOptionalInputTensor(INDEX_THREE);
    hasGroupList_ = groupListTensor != nullptr;

    if (ReadCommonInputsAndAttrs() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (hasGroupList_) {
        auto groupListShape = tilingContext_->GetInputShape(INDEX_THREE);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, groupListShape);
        groupListShape_ = groupListShape->GetOriginShape();
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlatQuantArch22Tiling::SetBasicTilingData()
{
    CalcAlignMN();
    if (!ValidateAll()) {
        return ge::GRAPH_FAILED;
    }
    tilingData_.hasP2 = hasP2_ ? 1 : 0;
    tilingData_.groupNum = groupNum_;
    tilingData_.groupListType = *groupListType_;
    tilingData_.K = xShape_.GetDim(INDEX_ZERO);
    tilingData_.M = xShape_.GetDim(INDEX_ONE);
    tilingData_.N = xShape_.GetDim(INDEX_TWO);
    tilingData_.clipRatio = *clipRatio_;
    SetDstTypeMax();
    return ge::GRAPH_SUCCESS;
}

void FlatQuantArch22Tiling::DetermineMmMode(ge::DataType outDtype)
{
    (void)outDtype;
    int64_t N = xShape_.GetDim(INDEX_TWO);
    int64_t M = xShape_.GetDim(INDEX_ONE);
    int64_t K = xShape_.GetDim(INDEX_ZERO);

    FlatQuantKernelType kernelType;
    FlatQuantShapeMode shapeMode;

    if (M == 1 && N % NUM_EIGHT == 0) {
        kernelType = FlatQuantKernelType::BASIC;
        shapeMode = FlatQuantShapeMode::ONE;
        mmMode_ = MM_ONE_MODE;
    } else if (mAlign_ <= BASE_SIZE / FACTOR_TWO && nAlign_ <= BASE_SIZE && K > 1) {
        kernelType = FlatQuantKernelType::BASIC;
        shapeMode = FlatQuantShapeMode::DOUBLE;
        mmMode_ = MM_DOUBLE_MODE;
    } else if (mAlign_ * mAlign_ + nAlign_ * nAlign_ + FACTOR_TWO * FACTOR_TWO * mAlign_ * nAlign_ >
               L1_SIZE / BYTE_LEN_2) {
        kernelType = FlatQuantKernelType::HIGH_API;
        shapeMode = FlatQuantShapeMode::DEFAULT;
        mmMode_ = MM_HIGH_MODE;
    } else if (mAlign_ > BASE_SIZE || nAlign_ > BASE_SIZE) {
        kernelType = FlatQuantKernelType::BASIC;
        shapeMode = FlatQuantShapeMode::SPLIT;
        mmMode_ = MM_SPLIT_MODE;
    } else {
        kernelType = FlatQuantKernelType::BASIC;
        shapeMode = FlatQuantShapeMode::DEFAULT;
        mmMode_ = MM_BASE_MODE;
    }

    tilingKey_.SetVersion(FlatQuantVersion::ARCH22)
        .SetKernelType(kernelType)
        .SetOutDtype(FlatQuantOutDtype::INT4)
        .SetShapeMode(shapeMode);
}

ge::graphStatus FlatQuantArch22Tiling::CalculateWorkspace(int64_t aivNum, ge::DataType outDtype)
{
    (void)outDtype;
    int64_t N = xShape_.GetDim(INDEX_TWO);
    int64_t M = xShape_.GetDim(INDEX_ONE);
    int64_t K = xShape_.GetDim(INDEX_ZERO);

    size_t* workspaces = tilingContext_->GetWorkspaceSizes(WORKSPACE_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, workspaces);

    int64_t alignedK = K;
    if (mmMode_ == MM_HIGH_MODE) {
        int64_t useAivNum = CeilA2B(K, K_PER_VEC) <= aivNum ? CeilA2B(K, K_PER_VEC) : aivNum;
        workspaces[0] = useAivNum *
                            (K_PER_VEC * M * N * BYTE_LEN_2 + FACTOR_TWO * K_PER_VEC * mAlign_ * N * BYTE_LEN_4) +
                        WORK_SPACE_SIZE;
    } else if (mmMode_ == MM_DOUBLE_MODE) {
        alignedK += (alignedK % FACTOR_TWO);
        workspaces[0] = (alignedK * mAlign_ * N + mAlign_ * mAlign_) * BYTE_LEN_2 + WORK_SPACE_SIZE;
    } else if (mmMode_ == MM_ONE_MODE) {
        workspaces[0] = alignedK * mAlign_ * nAlign_ * BYTE_LEN_2 + WORK_SPACE_SIZE;
    } else {
        workspaces[0] = (alignedK * mAlign_ * N) * BYTE_LEN_2 + WORK_SPACE_SIZE;
    }
    return ge::GRAPH_SUCCESS;
}

bool FlatQuantArch22Tiling::CheckGroupList()
{
    groupNum_ = 0;
    auto compileInfo = tilingContext_->GetCompileInfo<FlatQuantCompileInfo>();
    if (compileInfo != nullptr && compileInfo->npuArch == NpuArch::DAV_2201 && hasGroupList_) {
        OP_CHECK_IF(*groupListType_ < 0 || *groupListType_ > GROUPLIST_SPARSE_TYPE,
                    OP_LOGE(tilingContext_->GetNodeName(), "group_list_type must be one of [0, 1, 2], got %ld.",
                            *groupListType_),
                    return false);
        OP_CHECK_IF(
            *groupListType_ == GROUPLIST_SPARSE_TYPE && (groupListShape_.GetDimNum() != GROUPLIST_SPARSE_DIM ||
                                                         groupListShape_.GetDim(INDEX_ONE) != GROUPLIST_SPARSE_DIM),
            OP_LOGE(tilingContext_->GetNodeName(), "group_list shape must be [G, 2] when group_list_type is 2."),
            return false);
        OP_CHECK_IF(
            *groupListType_ != GROUPLIST_SPARSE_TYPE && groupListShape_.GetDimNum() != GROUPLIST_DENSE_DIM,
            OP_LOGE(tilingContext_->GetNodeName(), "group_list shape must be [G] when group_list_type is 0 or 1."),
            return false);
        groupNum_ = groupListShape_.GetDim(INDEX_ZERO);
        OP_CHECK_IF(groupNum_ > MAX_GROUP_LIST_SIZE,
                    OP_LOGE(tilingContext_->GetNodeName(), "group_list dim0[%ld] should be less than or equal to 1024.",
                            groupNum_),
                    return false);
    }
    return true;
}

bool FlatQuantArch22Tiling::CheckDstDtype(ge::DataType outDtype) const
{
    (void)outDtype;
    return true;
}

bool FlatQuantArch22Tiling::CheckDstTypeMax(ge::DataType outDtype) const
{
    (void)outDtype;
    return true;
}

bool FlatQuantArch22Tiling::ValidateAll()
{
    if (!CheckShapes()) {
        return false;
    }
    if (!CheckClipRatio()) {
        return false;
    }
    if (!CheckGroupList()) {
        return false;
    }
    auto outDesc = tilingContext_->GetOutputDesc(INDEX_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, outDesc);
    auto outDtype = outDesc->GetDataType();
    if (!CheckDstDtype(outDtype)) {
        return false;
    }
    if (!CheckDstTypeMax(outDtype)) {
        return false;
    }
    return true;
}

static ge::graphStatus Tiling4FlatQuantTiling(gert::TilingContext* context)
{
    OP_TILING_CHECK(context == nullptr, "FlatQuant context is null", return ge::GRAPH_FAILED);
    OP_LOGI("FlatQuant", "FlatQuantArch22Tiling entered, soc arch22.");
    FlatQuantArch22Tiling tilingObject(context);
    return tilingObject.RunBigKernelTiling();
}

static ge::graphStatus TilingPrepareTiling(gert::TilingParseContext* context)
{
    OP_TILING_CHECK(context == nullptr, "FlatQuant context is null", return ge::GRAPH_FAILED);
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_TILING_CHECK(platformInfo == nullptr, "FlatQuant platformInfoPtr is null", return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    auto compileInfo = context->GetCompiledInfo<FlatQuantCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    compileInfo->aicNum = ascendcPlatform.GetCoreNumAic();
    compileInfo->aivNum = ascendcPlatform.GetCoreNumAiv();
    compileInfo->npuArch = ascendcPlatform.GetCurNpuArch();

    OP_LOGI("FlatQuant", "parse compile info success soc:%d, aicNum:%ld, aivNum:%ld",
            static_cast<int>(ascendcPlatform.GetSocVersion()), compileInfo->aicNum, compileInfo->aivNum);
    OP_CHECK_IF(compileInfo->aicNum <= 0, OP_LOGE(context->GetNodeName(), "FlatQuant is not supported for aicNum <=0 "),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FlatQuant).Tiling(Tiling4FlatQuantTiling).TilingParse<FlatQuantCompileInfo>(TilingPrepareTiling);
} // namespace optiling
