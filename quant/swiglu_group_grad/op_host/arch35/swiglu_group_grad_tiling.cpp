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
 * \file swiglu_group_grad_tiling.cpp
 * \brief SwigluGroupGrad tiling implementation for Ascend950 (DAV_3510)
 */

#include "swiglu_group_grad_tiling.h"
#include <algorithm>
#include <graph/utils/type_utils.h>
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {

using Ops::NN::Optiling::TilingRegistry;

constexpr uint64_t WS_SYS_SIZE = 0U;

ge::graphStatus SwigluGroupGradArch35Tiling::GetPlatformInfo()
{
    auto platformInfo = tilingContext->GetPlatformInfo();
    if (platformInfo != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        coreNumAll_ = ascendcPlatform.GetCoreNumAiv();
        uint64_t ubSizePlatform = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize_ = ubSizePlatform;
    } else {
        auto compileInfoPtr = tilingContext->GetCompileInfo<SwigluGroupGradCompileInfo>();
        OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(tilingContext->GetNodeName(), "compileInfoPtr is null"), return ge::GRAPH_FAILED);
        coreNumAll_ = static_cast<int64_t>(compileInfoPtr->coreNum);
        ubSize_ = compileInfoPtr->ubSize;
    }

    OP_CHECK_IF(coreNumAll_ == 0, OP_LOGE(tilingContext->GetNodeName(), "coreNumAll is 0"), return ge::GRAPH_FAILED);
    OP_LOGD(tilingContext->GetNodeName(), "SwigluGroupGradArch35Tiling GetPlatformInfo: coreNum=%ld, ubSize=%lu", coreNumAll_, ubSize_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::CalcDtype()
{
    auto inputDesc = tilingContext->GetInputDesc(GRAD_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, inputDesc);
    gradYDtype = inputDesc->GetDataType();

    if (gradYDtype != ge::DT_BF16 && gradYDtype != ge::DT_FLOAT16 && gradYDtype != ge::DT_FLOAT) {
        OP_LOGE(tilingContext->GetNodeName(), "grad_y dtype[%s] not supported", ge::TypeUtils::DataTypeToSerialString(gradYDtype).c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::CheckShape()
{
    auto gradYStorageShape = tilingContext->GetInputShape(GRAD_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, gradYStorageShape);
    const gert::Shape& gradYShape = gradYStorageShape->GetStorageShape();

    OP_CHECK_IF(gradYShape.GetDimNum() != 2, OP_LOGE(tilingContext->GetNodeName(), "grad_y must be 2D (T, H), got %ld dims.", gradYShape.GetDimNum()), return ge::GRAPH_FAILED);
    totalRows_ = gradYShape.GetDim(0);
    H_ = gradYShape.GetDim(1);

    auto xStorageShape = tilingContext->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, xStorageShape);
    const gert::Shape& xShape = xStorageShape->GetStorageShape();

    OP_CHECK_IF(xShape.GetDimNum() != 2, OP_LOGE(tilingContext->GetNodeName(), "x must be 2D (T, 2H), got %ld dims.", xShape.GetDimNum()), return ge::GRAPH_FAILED);
    dim2H_ = xShape.GetDim(1);

    OP_CHECK_IF(xShape.GetDim(0) != totalRows_, OP_LOGE(tilingContext->GetNodeName(), "x.shape[0]=%ld != grad_y.shape[0]=%ld", xShape.GetDim(0), totalRows_), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dim2H_ != H_ * 2, OP_LOGE(tilingContext->GetNodeName(), "x.shape[1]=%ld != 2*H=%ld", dim2H_, H_ * 2), return ge::GRAPH_FAILED);
    OP_CHECK_IF(H_ <= 0, OP_LOGE(tilingContext->GetNodeName(), "H=%ld must be > 0", H_), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::ParseOptionalInputs()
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
        OP_CHECK_IF(gradWeightOut == nullptr, OP_LOGE(tilingContext->GetNodeName(), "grad_weight must be non-null when weight is present"), return ge::GRAPH_FAILED);
    }

    if (isGroupIndex_ == 1) {
        auto groupIndexStorageShape = tilingContext->GetInputShape(GROUP_INDEX_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext, groupIndexStorageShape);
        const gert::Shape& groupIndexShape = groupIndexStorageShape->GetStorageShape();
        OP_CHECK_IF(groupIndexShape.GetDimNum() != 1, OP_LOGE(tilingContext->GetNodeName(), "group_index must be 1D, got %ld dims.", groupIndexShape.GetDimNum()), return ge::GRAPH_FAILED);
        groupIndexG_ = groupIndexShape.GetDim(0);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::ParseAttrs()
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

ge::graphStatus SwigluGroupGradArch35Tiling::CalcTilingStrategy()
{
    constexpr int64_t FP32_ALIGN = 8;
    constexpr int64_t VL_FP32_ARCH35 = 64;
    constexpr int64_t FP32_BYTES = 4;
    int64_t HA = ((H_ + VL_FP32_ARCH35 - 1) / VL_FP32_ARCH35) * VL_FP32_ARCH35;
    int64_t dim2HA = HA * 2;

    int64_t dt = 0;
    if (gradYDtype == ge::DT_FLOAT) {
        dt = 4;
    } else if (gradYDtype == ge::DT_FLOAT16 || gradYDtype == ge::DT_BF16) {
        dt = 2;
    } else {
        dt = 4;
    }

    int64_t ubAvailable = static_cast<int64_t>(ubSize_);
    int64_t ubMargin = 8 * 1024;
    int64_t ubUsable = ubAvailable - ubMargin;
    OP_CHECK_IF(ubUsable <= 0, OP_LOGE(tilingContext->GetNodeName(), "UB too small: available=%ld, margin=%ld", ubAvailable, ubMargin), return ge::GRAPH_FAILED);

    int64_t veccalcPerRow = (dt < FP32_BYTES) ? (3 * HA * FP32_BYTES) : 0;
    int64_t ioQueuesPerRow = (2 * HA + 2 * dim2HA + dim2HA) * dt;

    if (isWeight_ && isYOrigin_) {
        if (dt < FP32_BYTES) {
            veccalcPerRow += HA * FP32_BYTES;
        }
        ioQueuesPerRow += HA * dt;
    }
    if (isWeight_) {
        ioQueuesPerRow += 2 * FP32_BYTES;
    }

    int64_t totalPerRowNormal = veccalcPerRow + ioQueuesPerRow;
    OP_CHECK_IF(totalPerRowNormal <= 0, OP_LOGE(tilingContext->GetNodeName(), "totalPerRowNormal is invalid, value=%ld", totalPerRowNormal), return ge::GRAPH_FAILED);

    int64_t splitHidden = 0;
    int64_t ubChunkH = HA;
    int64_t numChunksPerRow = 1;
    int64_t blkH = 0;

    if (totalPerRowNormal > ubUsable) {
        splitHidden = 1;
        int64_t veccalcBytesPerChunkElement = (dt < FP32_BYTES) ? (3 * FP32_BYTES) : 0;
        if (isWeight_ && isYOrigin_ && dt < FP32_BYTES) {
            veccalcBytesPerChunkElement += FP32_BYTES;
        }
        int64_t bytesPerChunkElement = veccalcBytesPerChunkElement + 5 * dt;
        if (isWeight_ && isYOrigin_) {
            bytesPerChunkElement += dt;
        }

        int64_t chunkFixedOverhead = 128;
        OP_CHECK_IF(bytesPerChunkElement <= 0 || ubUsable <= chunkFixedOverhead,
            OP_LOGE(tilingContext->GetNodeName(), "invalid chunk ub params, ubUsable=%ld, chunkFixedOverhead=%ld, bytesPerChunkElement=%ld", ubUsable, chunkFixedOverhead, bytesPerChunkElement),
            return ge::GRAPH_FAILED);

        int64_t rawUbChunkH = (ubUsable - chunkFixedOverhead) / bytesPerChunkElement;
        ubChunkH = FloorAlign(rawUbChunkH, VL_FP32_ARCH35);
        if (ubChunkH < VL_FP32_ARCH35) {
            ubChunkH = VL_FP32_ARCH35;
        }
        if (ubChunkH > HA) {
            ubChunkH = HA;
        }
        if (ubChunkH >= VL_FP32_ARCH35) {
            ubChunkH = FloorAlign(ubChunkH, VL_FP32_ARCH35);
        }
        if (ubChunkH <= 0) {
            ubChunkH = VL_FP32_ARCH35;
        }

        numChunksPerRow = CeilDiv(HA, ubChunkH);
        int64_t dwAccumBytes = ((numChunksPerRow * FP32_BYTES + 31) / 32) * 32;
        int64_t weightDwBytes = isWeight_ ? 64 : 0;
        int64_t actualFixedOverhead = dwAccumBytes + weightDwBytes;
        if (actualFixedOverhead > 128) {
            int64_t correctedAvailable = ubUsable - actualFixedOverhead;
            if (correctedAvailable > 0 && bytesPerChunkElement > 0) {
                int64_t correctedRawUbChunkH = correctedAvailable / bytesPerChunkElement;
                int64_t correctedUbChunkH = FloorAlign(correctedRawUbChunkH, VL_FP32_ARCH35);
                if (correctedUbChunkH < VL_FP32_ARCH35) {
                    correctedUbChunkH = VL_FP32_ARCH35;
                }
                if (correctedUbChunkH > HA) {
                    correctedUbChunkH = HA;
                }
                if (correctedUbChunkH > 0) {
                    ubChunkH = correctedUbChunkH;
                    numChunksPerRow = CeilDiv(HA, ubChunkH);
                }
            }
        }
        blkH = 1;
    } else {
        splitHidden = 0;
        ubChunkH = HA;
        numChunksPerRow = 1;
        int64_t rawBlkH = ubUsable / totalPerRowNormal;
        blkH = rawBlkH;
        OP_CHECK_IF(blkH <= 0, OP_LOGE(tilingContext->GetNodeName(), "blkH is invalid, ubUsable=%ld, totalPerRowNormal=%ld", ubUsable, totalPerRowNormal), return ge::GRAPH_FAILED);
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

    bool canUseSimt = (isYOrigin_ == 0);
    schMode_ = (canUseSimt && ((totalRows_ < coreNumAll_ / 2) || (H_ < VL_FP32_ARCH35 / 2))) ? TPL_SIMT_KERNEL : TPL_REGBASE_KERNEL;

    OP_LOGD(tilingContext->GetNodeName(),
        "CalcTilingStrategy: coreNum=%ld, T=%ld, H=%ld, HA=%ld, blkH=%ld, rFB=%ld, usedCores=%ld, splitHidden=%ld, ubChunkH=%ld, numChunksPerRow=%ld, isWeight=%ld, isYOrigin=%ld, isGroupIndex=%ld, hasClamp=%ld, clampLimit=%.2f, schMode=%ld",
        coreNum, totalRows_, H_, HA, blkH, rFB, usedCoreNum, splitHidden, ubChunkH, numChunksPerRow, isWeight_, isYOrigin_, isGroupIndex_, hasClamp_, clampLimit_, schMode_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::SetTilingData() const
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::GetShapeAttrsInfo()
{
    OP_CHECK_IF(GetPlatformInfo() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "GetPlatformInfo failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(CalcDtype() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "CalcDtype failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckShape() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "CheckShape failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ParseOptionalInputs() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "ParseOptionalInputs failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ParseAttrs() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "ParseAttrs failed"), return ge::GRAPH_FAILED);

    tiling = tilingContext->GetTilingData<SwigluGroupGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(SwigluGroupGradTilingData), 0, sizeof(SwigluGroupGradTilingData)) != EOK,
        OP_LOGE(tilingContext->GetNodeName(), "memset tiling data error"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool SwigluGroupGradArch35Tiling::IsCapable()
{
    return true;
}

ge::graphStatus SwigluGroupGradArch35Tiling::DoOpTiling()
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

    OP_CHECK_IF(CalcTilingStrategy() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "CalcTilingStrategy failed"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::GetWorkspaceSize()
{
    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::PostTiling()
{
    uint64_t tilingKey = GetTilingKey();
    tilingContext->SetTilingKey(tilingKey);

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

uint64_t SwigluGroupGradArch35Tiling::GetTilingKey() const
{
    uint64_t key = GET_TPL_TILING_KEY(static_cast<uint32_t>(schMode_), static_cast<uint32_t>(hasClamp_), static_cast<uint32_t>(isWeight_), static_cast<uint32_t>(isYOrigin_), static_cast<uint32_t>(isGroupIndex_));
    OP_LOGI(tilingContext->GetNodeName(), "GetTilingKey: key=%lu, schMode=%ld, hasClamp=%ld, isWeight=%ld, isYOrigin=%ld, isGroupIndex=%ld", key, schMode_, hasClamp_, isWeight_, isYOrigin_, isGroupIndex_);
    return key;
}

ge::graphStatus Tiling4SwigluGroupGradArch35(gert::TilingContext* tilingContextGen)
{
    return TilingRegistry::GetInstance().DoTilingImpl(tilingContextGen);
}

ge::graphStatus TilingPrepare4SwigluGroupGradArch35(gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("SwigluGroupGradTiling", "TilingParse context is null."), return ge::GRAPH_FAILED);
    auto compileInfo = context->GetCompiledInfo<SwigluGroupGradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SwigluGroupGrad)
    .Tiling(Tiling4SwigluGroupGradArch35)
    .TilingParse<SwigluGroupGradCompileInfo>(TilingPrepare4SwigluGroupGradArch35);

REGISTER_OPS_TILING_TEMPLATE(SwigluGroupGrad, SwigluGroupGradArch35Tiling, 10);

} // namespace optiling
