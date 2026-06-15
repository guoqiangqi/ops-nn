/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file clamped_swiglu_grad_tiling.cpp
 * \brief ClampedSwigluGrad tiling implementation for Ascend950 (DAV_3510)
 */

#include "clamped_swiglu_grad_tiling.h"
#include <algorithm>
#include <iostream>
#include <graph/utils/type_utils.h>
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {

using Ops::NN::Optiling::TilingRegistry;

using namespace ClampedSwigluGradOps;

constexpr uint64_t WS_SYS_SIZE = 0U;

ge::graphStatus ClampedSwigluGradArch35Tiling::GetPlatformInfo()
{
    auto platformInfo = tilingContext->GetPlatformInfo();
    if (platformInfo != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        coreNumAll_ = ascendcPlatform.GetCoreNumAiv();
        uint64_t ubSizePlatform = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize_ = ubSizePlatform;
    } else {
        auto compileInfoPtr = tilingContext->GetCompileInfo<ClampedSwigluGradCompileInfo>();
        OP_CHECK_IF(
            compileInfoPtr == nullptr, OP_LOGE(tilingContext->GetNodeName(), "compileInfoPtr is null"),
            return ge::GRAPH_FAILED);
        coreNumAll_ = static_cast<int64_t>(compileInfoPtr->coreNum);
        ubSize_ = compileInfoPtr->ubSize;
    }

    OP_CHECK_IF(coreNumAll_ == 0, OP_LOGE(tilingContext->GetNodeName(), "coreNumAll is 0"), return ge::GRAPH_FAILED);

    OP_LOGD(
        tilingContext->GetNodeName(), "ClampedSwigluGradArch35Tiling GetPlatformInfo: coreNum=%ld, ubSize=%lu",
        coreNumAll_, ubSize_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ClampedSwigluGradArch35Tiling::CalcDtype()
{
    auto inputDesc = tilingContext->GetInputDesc(GRAD_OUTPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, inputDesc);
    gradOutputDtype = inputDesc->GetDataType();

    if (gradOutputDtype == ge::DT_BF16) {
        dtypeKey_ = static_cast<uint64_t>(C_DT_BF16);
    } else if (gradOutputDtype == ge::DT_FLOAT16) {
        dtypeKey_ = static_cast<uint64_t>(C_DT_FLOAT16);
    } else if (gradOutputDtype == ge::DT_FLOAT) {
        dtypeKey_ = static_cast<uint64_t>(C_DT_FLOAT);
    } else {
        OP_LOGE(
            tilingContext->GetNodeName(), "grad_output dtype[%s] not supported",
            ge::TypeUtils::DataTypeToSerialString(gradOutputDtype).c_str());
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ClampedSwigluGradArch35Tiling::CheckShape()
{
    auto gradOutputStorageShape = tilingContext->GetInputShape(GRAD_OUTPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, gradOutputStorageShape);
    const gert::Shape& gradOutputShape = gradOutputStorageShape->GetStorageShape();

    OP_CHECK_IF(
        gradOutputShape.GetDimNum() != 2,
        OP_LOGE(
            tilingContext->GetNodeName(), "grad_output must be 2D (T, H), got %ld dims.", gradOutputShape.GetDimNum()),
        return ge::GRAPH_FAILED);

    totalRows_ = gradOutputShape.GetDim(0);
    H_ = gradOutputShape.GetDim(1);

    auto xStorageShape = tilingContext->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, xStorageShape);
    const gert::Shape& xShape = xStorageShape->GetStorageShape();

    OP_CHECK_IF(
        xShape.GetDimNum() != 2,
        OP_LOGE(tilingContext->GetNodeName(), "x must be 2D (T, 2H), got %ld dims.", xShape.GetDimNum()),
        return ge::GRAPH_FAILED);

    dim2H_ = xShape.GetDim(1);

    OP_CHECK_IF(
        xShape.GetDim(0) != totalRows_,
        OP_LOGE(
            tilingContext->GetNodeName(), "x.shape[0]=%ld != grad_output.shape[0]=%ld", xShape.GetDim(0), totalRows_),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        dim2H_ != H_ * 2, OP_LOGE(tilingContext->GetNodeName(), "x.shape[1]=%ld != 2*H=%ld", dim2H_, H_ * 2),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(H_ <= 0, OP_LOGE(tilingContext->GetNodeName(), "H=%ld must be > 0", H_), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ClampedSwigluGradArch35Tiling::ParseOptionalInputs()
{
    isWeight_ = 0;
    isYOrigin_ = 0;
    isGroupIndex_ = 0;
    groupIndexG_ = 0;

    isWeight_ = (tilingContext->GetInputShape(WEIGHT_INDEX) != nullptr) ? 1 : 0;
    isYOrigin_ = (tilingContext->GetInputShape(YORIGIN_INDEX) != nullptr) ? 1 : 0;
    isGroupIndex_ = (tilingContext->GetInputShape(GROUP_INDEX_INDEX) != nullptr) ? 1 : 0;

    if (isWeight_ == 1) {
        auto gradWeightOut = tilingContext->GetOutputShape(1);
        OP_CHECK_IF(
            gradWeightOut == nullptr,
            OP_LOGE(tilingContext->GetNodeName(), "grad_weight must be non-null when weight is present"),
            return ge::GRAPH_FAILED);
    }

    if (isGroupIndex_ == 1) {
        auto groupIndexStorageShape = tilingContext->GetInputShape(GROUP_INDEX_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext, groupIndexStorageShape);
        const gert::Shape& groupIndexShape = groupIndexStorageShape->GetStorageShape();

        OP_CHECK_IF(
            groupIndexShape.GetDimNum() != 1,
            OP_LOGE(tilingContext->GetNodeName(), "group_index must be 1D, got %ld dims.", groupIndexShape.GetDimNum()),
            return ge::GRAPH_FAILED);

        groupIndexG_ = groupIndexShape.GetDim(0);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ClampedSwigluGradArch35Tiling::ParseAttrs()
{
    hasClamp_ = 0;
    clampLimit_ = 0.0f;

    auto attrs = tilingContext->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, attrs);
    const float* clampLimitAttr = attrs->GetAttrPointer<float>(CLAMPLIMIT_ATTR_INDEX);
    if (clampLimitAttr != nullptr && *clampLimitAttr > 0) {
        hasClamp_ = 1;
        clampLimit_ = *clampLimitAttr;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ClampedSwigluGradArch35Tiling::CalcTilingStrategy()
{
    int64_t HA = ((H_ + 7) / 8) * 8;
    int64_t dim2HA = HA * 2;
    constexpr int64_t FP32_ALIGN = 8;
    constexpr int64_t FP32_BYTES = 4;

    int64_t dt = 0;
    if (gradOutputDtype == ge::DT_FLOAT) {
        dt = 4;
    } else if (gradOutputDtype == ge::DT_FLOAT16 || gradOutputDtype == ge::DT_BF16) {
        dt = 2;
    } else {
        dt = 4;
    }

    int64_t ubAvailable = static_cast<int64_t>(ubSize_);
    int64_t ubMargin = 8 * 1024;
    int64_t ubUsable = ubAvailable - ubMargin;

    OP_CHECK_IF(
        ubUsable <= 0,
        OP_LOGE(tilingContext->GetNodeName(), "UB too small: available=%ld, margin=%ld", ubAvailable, ubMargin),
        return ge::GRAPH_FAILED);

    int64_t veccalcPerRow = (dt < FP32_BYTES) ? (3 * HA * FP32_BYTES) : 0;
    int64_t ioQueuesPerRow = (2 * HA + 2 * dim2HA + dim2HA) * dt;

    if (isWeight_ && isYOrigin_) {
        if (dt < FP32_BYTES) {
            veccalcPerRow += HA * FP32_BYTES;
        }
        ioQueuesPerRow += HA * dt;
    }

    int64_t totalPerRowNormal = veccalcPerRow + ioQueuesPerRow;
    OP_CHECK_IF(
        totalPerRowNormal <= 0,
        OP_LOGE(tilingContext->GetNodeName(), "totalPerRowNormal is invalid, value=%ld", totalPerRowNormal),
        return ge::GRAPH_FAILED);

    int64_t topkOverhead = isWeight_ ? (((8 + 7) / 8) * 8) * 4 + (((8 + 7) / 8) * 8) * 4 : 0;
    ubUsable -= topkOverhead;

    OP_CHECK_IF(
        ubUsable <= 0,
        OP_LOGE(tilingContext->GetNodeName(), "UB too small after topk overhead: ubUsable=%ld", ubUsable),
        return ge::GRAPH_FAILED);

    int64_t splitHidden = 0;
    int64_t ubChunkH = HA;
    int64_t numChunksPerRow = 1;
    int64_t blkH = 0;

    if (totalPerRowNormal > ubUsable) {
        splitHidden = 1;

        int64_t veccalcBytesPerChunkElement = (dt < FP32_BYTES) ? (3 * FP32_BYTES) : 0;
        int64_t bytesPerChunkElement = veccalcBytesPerChunkElement + 5 * dt;
        if (isWeight_ && isYOrigin_) {
            if (dt < FP32_BYTES) {
                veccalcBytesPerChunkElement += FP32_BYTES;
            }
            bytesPerChunkElement += dt;
        }

        int64_t chunkFixedOverhead = 128;
        OP_CHECK_IF(
            bytesPerChunkElement <= 0 || ubUsable <= chunkFixedOverhead,
            OP_LOGE(
                tilingContext->GetNodeName(),
                "invalid chunk ub params, ubUsable=%ld, chunkFixedOverhead=%ld, bytesPerChunkElement=%ld",
                ubUsable, chunkFixedOverhead, bytesPerChunkElement),
            return ge::GRAPH_FAILED);

        ubChunkH = FloorAlign((ubUsable - chunkFixedOverhead) / bytesPerChunkElement, FP32_ALIGN);
        if (ubChunkH < FP32_ALIGN) {
            ubChunkH = FP32_ALIGN;
        }
        if (ubChunkH > HA) {
            ubChunkH = HA;
        }
        if (ubChunkH >= FP32_ALIGN) {
            ubChunkH = FloorAlign(ubChunkH, FP32_ALIGN);
        }
        if (ubChunkH <= 0) {
            ubChunkH = FP32_ALIGN;
        }

        numChunksPerRow = CeilDiv(HA, ubChunkH);
        blkH = 1;
    } else {
        splitHidden = 0;
        ubChunkH = HA;
        numChunksPerRow = 1;

        blkH = ubUsable / totalPerRowNormal;
        OP_CHECK_IF(
            blkH <= 0,
            OP_LOGE(
                tilingContext->GetNodeName(), "blkH is invalid, ubUsable=%ld, totalPerRowNormal=%ld",
                ubUsable, totalPerRowNormal),
            return ge::GRAPH_FAILED);

        if (blkH > totalRows_) {
            blkH = totalRows_;
        }
        if (blkH >= FP32_ALIGN) {
            blkH = FloorAlign(blkH, FP32_ALIGN);
        }
        if (blkH <= 0) {
            blkH = 1;
        }
    }

    int64_t coreNum = coreNumAll_;
    int64_t rFB = CeilDiv(totalRows_, coreNum);
    rFB = CeilDiv(rFB, blkH) * blkH;
    if (rFB <= 0) {
        rFB = 1;
    }
    int64_t usedCoreNum = CeilDiv(totalRows_, rFB);

    tiling->coreNumAll = coreNum;
    tiling->totalRows = totalRows_;
    tiling->H = H_;
    tiling->blkH = blkH;
    tiling->splitHidden = splitHidden;
    tiling->clampLimit = clampLimit_;
    tiling->groupIndexG = groupIndexG_;
    tiling->ubChunkH = ubChunkH;
    tiling->numChunksPerRow = numChunksPerRow;
    tiling->blockFactor = rFB;

    constexpr int64_t VL_FP32_ARCH35 = 64;
    bool canUseSimt = (isYOrigin_ == 0);
    schMode_ = (canUseSimt && ((totalRows_ < coreNumAll_ / 2) || (H_ < VL_FP32_ARCH35 / 2))) ?
        TPL_SIMT_KERNEL :
        TPL_REGBASE_KERNEL;

    OP_LOGD(
        tilingContext->GetNodeName(),
        "CalcTilingStrategy: coreNum=%ld, T=%ld, H=%ld, HA=%ld, blkH=%ld, rFB=%ld, usedCores=%ld, "
        "splitHidden=%ld, ubChunkH=%ld, numChunksPerRow=%ld, isWeight=%ld, isYOrigin=%ld, isGroupIndex=%ld, "
        "hasClamp=%ld, clampLimit=%.2f, schMode=%ld",
        coreNum, totalRows_, H_, HA, blkH, rFB, usedCoreNum, splitHidden, ubChunkH, numChunksPerRow, isWeight_,
        isYOrigin_, isGroupIndex_, hasClamp_, clampLimit_, schMode_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ClampedSwigluGradArch35Tiling::SetTilingData() const
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ClampedSwigluGradArch35Tiling::GetShapeAttrsInfo()
{
    OP_CHECK_IF(
        GetPlatformInfo() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "GetPlatformInfo failed"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        CalcDtype() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "CalcDtype failed"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        CheckShape() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "CheckShape failed"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        ParseOptionalInputs() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "ParseOptionalInputs failed"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        ParseAttrs() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "ParseAttrs failed"),
        return ge::GRAPH_FAILED);

    tiling = tilingContext->GetTilingData<ClampedSwigluGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(ClampedSwigluGradTilingData), 0, sizeof(ClampedSwigluGradTilingData)) != EOK,
        OP_LOGE(tilingContext->GetNodeName(), "memset tiling data error"), return ge::GRAPH_FAILED);

    std::cout << "[ClampedSwigluGrad Tiling] Platform: coreNum=" << coreNumAll_ << ", ubSize=" << ubSize_
              << ", T=" << totalRows_ << ", H=" << H_
              << ", dtype=" << ge::TypeUtils::DataTypeToSerialString(gradOutputDtype).c_str()
              << ", clampLimit=" << clampLimit_
              << ", flags(isWeight=" << isWeight_ << ", isYOrigin=" << isYOrigin_
              << ", isGroupIndex=" << isGroupIndex_ << ", hasClamp=" << hasClamp_ << ")"
              << ", dtypeKey=" << dtypeKey_
              << std::endl;

    return ge::GRAPH_SUCCESS;
}

bool ClampedSwigluGradArch35Tiling::IsCapable()
{
    return true;
}

ge::graphStatus ClampedSwigluGradArch35Tiling::DoOpTiling()
{
    if (totalRows_ == 0 || H_ == 0) {
        tiling->coreNumAll = coreNumAll_;
        tiling->totalRows = 0;
        tiling->H = 0;
        tiling->blkH = 0;
        tiling->splitHidden = 0;
        tiling->clampLimit = 0.0f;
        tiling->blockFactor = 0;
        tiling->groupIndexG = 0;
        tiling->ubChunkH = 0;
        tiling->numChunksPerRow = 0;
        schMode_ = TPL_REGBASE_KERNEL;
        return ge::GRAPH_SUCCESS;
    }

    OP_CHECK_IF(
        CalcTilingStrategy() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "CalcTilingStrategy failed"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ClampedSwigluGradArch35Tiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ClampedSwigluGradArch35Tiling::GetWorkspaceSize()
{
    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ClampedSwigluGradArch35Tiling::PostTiling()
{
    tilingContext->SetTilingKey(GetTilingKey());
    std::cout << "[ClampedSwigluGrad Tiling] Strategy: schMode=" << schMode_
              << ((schMode_ == TPL_SIMT_KERNEL) ? " (SIMT)" : " (REGBASE)")
              << ", blkH=" << tiling->blkH << ", splitHidden=" << tiling->splitHidden
              << ", ubChunkH=" << tiling->ubChunkH
              << ", numChunksPerRow=" << tiling->numChunksPerRow
              << std::endl;
    if (totalRows_ == 0 || H_ == 0) {
        tilingContext->SetBlockDim(1);
    } else if (schMode_ == TPL_SIMT_KERNEL) {
        int64_t simtRowsPerCore = CeilDiv(totalRows_, coreNumAll_);
        if (simtRowsPerCore <= 0) {
            simtRowsPerCore = 1;
        }
        int64_t simtUsedCoreNum = CeilDiv(totalRows_, simtRowsPerCore);
        if (simtUsedCoreNum <= 0) {
            simtUsedCoreNum = 1;
        }
        tilingContext->SetBlockDim(simtUsedCoreNum);
    } else {
        int64_t usedCoreNum = CeilDiv(totalRows_, tiling->blockFactor);
        if (usedCoreNum <= 0) {
            usedCoreNum = 1;
        }
        tilingContext->SetBlockDim(usedCoreNum);
    }
    return ge::GRAPH_SUCCESS;
}

uint64_t ClampedSwigluGradArch35Tiling::GetTilingKey() const
{
    uint64_t key = GET_TPL_TILING_KEY(
        static_cast<uint32_t>(schMode_), static_cast<uint32_t>(hasClamp_),
        static_cast<uint32_t>(isWeight_), static_cast<uint32_t>(isYOrigin_),
        static_cast<uint32_t>(isGroupIndex_), static_cast<uint32_t>(dtypeKey_));
    OP_LOGI(tilingContext->GetNodeName(),
        "GetTilingKey: key=%lu, schMode=%ld, hasClamp=%ld, isWeight=%ld, isYOrigin=%ld, isGroupIndex=%ld, dtypeKey=%lu",
        key, schMode_, hasClamp_, isWeight_, isYOrigin_, isGroupIndex_, dtypeKey_);
    return key;
}

ge::graphStatus Tiling4ClampedSwigluGradArch35(gert::TilingContext* tilingContextGen)
{
    return TilingRegistry::GetInstance().DoTilingImpl(tilingContextGen);
}

ge::graphStatus TilingPrepare4ClampedSwigluGradArch35(gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr,
        OP_LOGE("ClampedSwigluGradTiling", "TilingParse context is null."),
        return ge::GRAPH_FAILED);
    auto compileInfo = context->GetCompiledInfo<ClampedSwigluGradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ClampedSwigluGrad)
    .Tiling(Tiling4ClampedSwigluGradArch35)
    .TilingParse<ClampedSwigluGradCompileInfo>(TilingPrepare4ClampedSwigluGradArch35);

REGISTER_OPS_TILING_TEMPLATE(ClampedSwigluGrad, ClampedSwigluGradArch35Tiling, 10);

} // namespace optiling