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

ge::graphStatus FlatQuantArch35Tiling::InitializeInputsAndAttributes()
{
    if (!CheckCommonTensorNull()) {
        return ge::GRAPH_FAILED;
    }
    if (ReadCommonInputsAndAttrs() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlatQuantArch35Tiling::SetBasicTilingData()
{
    CalcAlignMN();
    if (!ValidateAll()) {
        return ge::GRAPH_FAILED;
    }
    tilingData_.hasP2 = hasP2_ ? 1 : 0;
    tilingData_.groupNum = 0;
    tilingData_.groupListType = 0;
    tilingData_.K = xShape_.GetDim(INDEX_ZERO);
    tilingData_.M = xShape_.GetDim(INDEX_ONE);
    tilingData_.N = xShape_.GetDim(INDEX_TWO);
    tilingData_.clipRatio = *clipRatio_;
    SetDstTypeMax();
    return ge::GRAPH_SUCCESS;
}

void FlatQuantArch35Tiling::DetermineMmMode(ge::DataType outDtype)
{
    int64_t N = xShape_.GetDim(INDEX_TWO);
    int64_t M = xShape_.GetDim(INDEX_ONE);

    FlatQuantKernelType kernelType;
    FlatQuantOutDtype outDtypeKey;

    if (outDtype == ge::DT_FLOAT4_E2M1) {
        outDtypeKey = FlatQuantOutDtype::MXFP4;
        if ((N % CEIL_SIZE == 0) && (M % CEIL_SIZE == 0)) {
            kernelType = FlatQuantKernelType::CMCT;
            mmMode_ = MM_HIGH_MODE_ALIGN;
            arch35Mode_ = Arch35Mode::MXFP4_CMCT;
        } else {
            kernelType = FlatQuantKernelType::HIGH_API;
            mmMode_ = MM_HIGH_MODE;
            arch35Mode_ = Arch35Mode::MXFP4_HIGH;
        }
    } else {
        outDtypeKey = FlatQuantOutDtype::INT4;
        kernelType = FlatQuantKernelType::HIGH_API;
        mmMode_ = MM_HIGH_MODE;
        arch35Mode_ = Arch35Mode::INT4_HIGH;
    }

    tilingKey_.SetVersion(FlatQuantVersion::ARCH35)
        .SetKernelType(kernelType)
        .SetOutDtype(outDtypeKey)
        .SetShapeMode(FlatQuantShapeMode::DEFAULT);
}

ge::graphStatus FlatQuantArch35Tiling::CalculateWorkspace(int64_t aivNum, ge::DataType outDtype)
{
    int64_t N = xShape_.GetDim(INDEX_TWO);
    int64_t M = xShape_.GetDim(INDEX_ONE);
    int64_t K = xShape_.GetDim(INDEX_ZERO);

    size_t* workspaces = tilingContext_->GetWorkspaceSizes(WORKSPACE_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, workspaces);

    if (outDtype == ge::DT_FLOAT4_E2M1) {
        int64_t useAivNum = CeilA2B(K, K_PER_VEC) <= aivNum ? CeilA2B(K, K_PER_VEC) : aivNum;
        workspaces[0] = useAivNum *
                            (K_PER_VEC * M * N * BYTE_LEN_2 + FACTOR_TWO * K_PER_VEC * mAlign_ * N * BYTE_LEN_4) +
                        WORK_SPACE_SIZE_APT;
        return ge::GRAPH_SUCCESS;
    }

    int64_t alignedK = K;
    if (mmMode_ == MM_HIGH_MODE) {
        int64_t useAivNum = CeilA2B(K, K_PER_VEC) <= aivNum ? CeilA2B(K, K_PER_VEC) : aivNum;
        workspaces[0] = useAivNum *
                            (K_PER_VEC * M * N * BYTE_LEN_2 + FACTOR_TWO * K_PER_VEC * mAlign_ * N * BYTE_LEN_4) +
                        WORK_SPACE_SIZE;
    } else {
        workspaces[0] = (alignedK * mAlign_ * N) * BYTE_LEN_2 + WORK_SPACE_SIZE;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlatQuantArch35Tiling::CalculateIterBatch()
{
    auto compileInfo = tilingContext_->GetCompileInfo<FlatQuantCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, compileInfo);
    int64_t aicNum = compileInfo->aicNum;
    uint64_t p1Size = nAlign_ * nAlign_ * DATA_TYPE_SIZE;
    uint64_t p2Size = mAlign_ * mAlign_ * DATA_TYPE_SIZE;
    uint64_t xInputSize = mAlign_ * nAlign_ * DATA_TYPE_SIZE;
    uint64_t xL0CSize = mAlign_ * nAlign_ * sizeof(float);
    uint64_t iterBatchL1 = (L1_SIZE - p1Size - p2Size) / xInputSize / FACTOR_TWO;
    uint64_t iterBatchL0 = L0_SIZE / std::max(mAlign_, nAlign_) / BASE_K / DATA_TYPE_SIZE / FACTOR_TWO;
    uint64_t iterBatchL0C = L0C_SIZE / xL0CSize / FACTOR_TWO;
    uint64_t iterBatchK = CeilA2B(xShape_.GetDim(INDEX_ZERO), aicNum);
    iterBatch_ = std::max(std::min({iterBatchL1, iterBatchL0, iterBatchL0C, iterBatchK}), 1UL);
    tilingData_.iterBatch = iterBatch_;
    return ge::GRAPH_SUCCESS;
}

bool FlatQuantArch35Tiling::CheckGroupList()
{
    auto groupListTensor = tilingContext_->GetOptionalInputTensor(INDEX_THREE);
    OP_CHECK_IF(groupListTensor != nullptr,
                OP_LOGE(tilingContext_->GetNodeName(), "For ascend950, group_list only support nullptr."),
                return false);
    return true;
}

bool FlatQuantArch35Tiling::CheckDstDtype(ge::DataType outDtype) const
{
    if (dstDtype_ != nullptr && outDtype == ge::DT_FLOAT4_E2M1) {
        OP_CHECK_IF(*dstDtype_ != ge::DT_FLOAT4_E2M1,
                    OP_LOGE(tilingContext_->GetNodeName(), "dst_dtype mismatch for FLOAT4 output."), return false);
    }
    return true;
}

bool FlatQuantArch35Tiling::CheckDstTypeMax(ge::DataType outDtype) const
{
    if (dstTypeMax_ != nullptr && outDtype == ge::DT_FLOAT4_E2M1) {
        float localDstTypeMax = *dstTypeMax_;
        OP_CHECK_IF(
            localDstTypeMax != ZERO_FLOAT && (localDstTypeMax < SIX_FLOAT || localDstTypeMax > TWELVE_FLOAT),
            OP_LOGE(tilingContext_->GetNodeName(), "dst_type_max[%f] must be 0 or in range [6, 12].", localDstTypeMax),
            return false);
    }
    return true;
}

bool FlatQuantArch35Tiling::ValidateAll()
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
    OP_LOGI("FlatQuant", "FlatQuantArch35Tiling entered, soc arch35.");
    FlatQuantArch35Tiling tilingObject(context);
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
    OP_CHECK_IF(compileInfo->aivNum != (compileInfo->aicNum * 2),
                OP_LOGE(context->GetNodeName(), "FlatQuantTiling is only supported for aivNum == aicNum*2 "),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FlatQuant).Tiling(Tiling4FlatQuantTiling).TilingParse<FlatQuantCompileInfo>(TilingPrepareTiling);
} // namespace optiling
