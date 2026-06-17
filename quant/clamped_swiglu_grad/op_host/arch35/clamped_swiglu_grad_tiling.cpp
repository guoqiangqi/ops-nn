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
        std::cout << "[ClampedSwigluGrad Tiling Debug] GetPlatformInfo from platformInfo, coreNumAll="
                  << coreNumAll_ << ", ubSize=" << ubSize_ << std::endl;
    } else {
        auto compileInfoPtr = tilingContext->GetCompileInfo<ClampedSwigluGradCompileInfo>();
        OP_CHECK_IF(
            compileInfoPtr == nullptr, OP_LOGE(tilingContext->GetNodeName(), "compileInfoPtr is null"),
            return ge::GRAPH_FAILED);
        coreNumAll_ = static_cast<int64_t>(compileInfoPtr->coreNum);
        ubSize_ = compileInfoPtr->ubSize;
        std::cout << "[ClampedSwigluGrad Tiling Debug] GetPlatformInfo from compileInfo, coreNumAll="
                  << coreNumAll_ << ", ubSize=" << ubSize_ << std::endl;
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

    if (gradOutputDtype != ge::DT_BF16 && gradOutputDtype != ge::DT_FLOAT16 && gradOutputDtype != ge::DT_FLOAT) {
        OP_LOGE(
            tilingContext->GetNodeName(), "grad_output dtype[%s] not supported",
            ge::TypeUtils::DataTypeToSerialString(gradOutputDtype).c_str());
        return ge::GRAPH_FAILED;
    }

    std::cout << "[ClampedSwigluGrad Tiling Debug] CalcDtype: grad_output dtype="
              << ge::TypeUtils::DataTypeToSerialString(gradOutputDtype).c_str()
              << std::endl;

    auto xDesc = tilingContext->GetInputDesc(X_INDEX);
    if (xDesc != nullptr) {
        std::cout << "[ClampedSwigluGrad Tiling Debug] CalcDtype: x dtype="
                  << ge::TypeUtils::DataTypeToSerialString(xDesc->GetDataType()).c_str() << std::endl;
    } else {
        std::cout << "[ClampedSwigluGrad Tiling Debug] CalcDtype: x desc is null" << std::endl;
    }

    auto weightDesc = tilingContext->GetInputDesc(WEIGHT_INDEX);
    if (weightDesc != nullptr) {
        std::cout << "[ClampedSwigluGrad Tiling Debug] CalcDtype: weight dtype="
                  << ge::TypeUtils::DataTypeToSerialString(weightDesc->GetDataType()).c_str() << std::endl;
    } else {
        std::cout << "[ClampedSwigluGrad Tiling Debug] CalcDtype: weight desc is null" << std::endl;
    }

    auto yOriginDesc = tilingContext->GetInputDesc(YORIGIN_INDEX);
    if (yOriginDesc != nullptr) {
        std::cout << "[ClampedSwigluGrad Tiling Debug] CalcDtype: y_origin dtype="
                  << ge::TypeUtils::DataTypeToSerialString(yOriginDesc->GetDataType()).c_str() << std::endl;
    } else {
        std::cout << "[ClampedSwigluGrad Tiling Debug] CalcDtype: y_origin desc is null" << std::endl;
    }

    auto groupIndexDesc = tilingContext->GetInputDesc(GROUP_INDEX_INDEX);
    if (groupIndexDesc != nullptr) {
        std::cout << "[ClampedSwigluGrad Tiling Debug] CalcDtype: group_index dtype="
                  << ge::TypeUtils::DataTypeToSerialString(groupIndexDesc->GetDataType()).c_str() << std::endl;
    } else {
        std::cout << "[ClampedSwigluGrad Tiling Debug] CalcDtype: group_index desc is null" << std::endl;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ClampedSwigluGradArch35Tiling::CheckShape()
{
    auto gradOutputStorageShape = tilingContext->GetInputShape(GRAD_OUTPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, gradOutputStorageShape);
    const gert::Shape& gradOutputShape = gradOutputStorageShape->GetStorageShape();

    std::cout << "[ClampedSwigluGrad Tiling Debug] grad_output shape=[";
    for (int64_t i = 0; i < gradOutputShape.GetDimNum(); ++i) {
        std::cout << gradOutputShape.GetDim(i);
        if (i + 1 < gradOutputShape.GetDimNum()) {
            std::cout << ", ";
        }
    }
    std::cout << "], dimNum=" << gradOutputShape.GetDimNum() << std::endl;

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

    std::cout << "[ClampedSwigluGrad Tiling Debug] x shape=[";
    for (int64_t i = 0; i < xShape.GetDimNum(); ++i) {
        std::cout << xShape.GetDim(i);
        if (i + 1 < xShape.GetDimNum()) {
            std::cout << ", ";
        }
    }
    std::cout << "], dimNum=" << xShape.GetDimNum() << std::endl;

    OP_CHECK_IF(
        xShape.GetDimNum() != 2,
        OP_LOGE(tilingContext->GetNodeName(), "x must be 2D (T, 2H), got %ld dims.", xShape.GetDimNum()),
        return ge::GRAPH_FAILED);

    dim2H_ = xShape.GetDim(1);

    std::cout << "[ClampedSwigluGrad Tiling Debug] CheckShape: totalRows=" << totalRows_
              << ", H=" << H_ << ", dim2H=" << dim2H_
              << ", expect2H=" << H_ * 2 << std::endl;

    OP_CHECK_IF(
        xShape.GetDim(0) != totalRows_,
        OP_LOGE(
            tilingContext->GetNodeName(), "x.shape[0]=%ld != grad_output.shape[0]=%ld", xShape.GetDim(0), totalRows_),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        dim2H_ != H_ * 2, OP_LOGE(tilingContext->GetNodeName(), "x.shape[1]=%ld != 2*H=%ld", dim2H_, H_ * 2),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(H_ <= 0, OP_LOGE(tilingContext->GetNodeName(), "H=%ld must be > 0", H_), return ge::GRAPH_FAILED);

    auto gradXOut = tilingContext->GetOutputShape(0);
    if (gradXOut != nullptr) {
        const gert::Shape& gradXShape = gradXOut->GetStorageShape();
        std::cout << "[ClampedSwigluGrad Tiling Debug] output_grad_x shape=[";
        for (int64_t i = 0; i < gradXShape.GetDimNum(); ++i) {
            std::cout << gradXShape.GetDim(i);
            if (i + 1 < gradXShape.GetDimNum()) {
                std::cout << ", ";
            }
        }
        std::cout << "], dimNum=" << gradXShape.GetDimNum() << std::endl;
    } else {
        std::cout << "[ClampedSwigluGrad Tiling Debug] output_grad_x shape is null" << std::endl;
    }

    auto gradWeightOut = tilingContext->GetOutputShape(1);
    if (gradWeightOut != nullptr) {
        const gert::Shape& gradWeightShape = gradWeightOut->GetStorageShape();
        std::cout << "[ClampedSwigluGrad Tiling Debug] output_grad_weight shape=[";
        for (int64_t i = 0; i < gradWeightShape.GetDimNum(); ++i) {
            std::cout << gradWeightShape.GetDim(i);
            if (i + 1 < gradWeightShape.GetDimNum()) {
                std::cout << ", ";
            }
        }
        std::cout << "], dimNum=" << gradWeightShape.GetDimNum() << std::endl;
    } else {
        std::cout << "[ClampedSwigluGrad Tiling Debug] output_grad_weight shape is null" << std::endl;
    }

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

    std::cout << "[ClampedSwigluGrad Tiling Debug] ParseOptionalInputs: isWeight=" << isWeight_
              << ", isYOrigin=" << isYOrigin_ << ", isGroupIndex=" << isGroupIndex_ << std::endl;

    if (isWeight_ == 1) {
        auto weightStorageShape = tilingContext->GetInputShape(WEIGHT_INDEX);
        if (weightStorageShape != nullptr) {
            const gert::Shape& weightShape = weightStorageShape->GetStorageShape();
            std::cout << "[ClampedSwigluGrad Tiling Debug] weight shape=[";
            for (int64_t i = 0; i < weightShape.GetDimNum(); ++i) {
                std::cout << weightShape.GetDim(i);
                if (i + 1 < weightShape.GetDimNum()) {
                    std::cout << ", ";
                }
            }
            std::cout << "], dimNum=" << weightShape.GetDimNum() << std::endl;
        }

        auto gradWeightOut = tilingContext->GetOutputShape(1);
        OP_CHECK_IF(
            gradWeightOut == nullptr,
            OP_LOGE(tilingContext->GetNodeName(), "grad_weight must be non-null when weight is present"),
            return ge::GRAPH_FAILED);

        const gert::Shape& gradWeightShape = gradWeightOut->GetStorageShape();
        std::cout << "[ClampedSwigluGrad Tiling Debug] grad_weight_out shape=[";
        for (int64_t i = 0; i < gradWeightShape.GetDimNum(); ++i) {
            std::cout << gradWeightShape.GetDim(i);
            if (i + 1 < gradWeightShape.GetDimNum()) {
                std::cout << ", ";
            }
        }
        std::cout << "], dimNum=" << gradWeightShape.GetDimNum() << std::endl;
    }

    if (isYOrigin_ == 1) {
        auto yOriginStorageShape = tilingContext->GetInputShape(YORIGIN_INDEX);
        if (yOriginStorageShape != nullptr) {
            const gert::Shape& yOriginShape = yOriginStorageShape->GetStorageShape();
            std::cout << "[ClampedSwigluGrad Tiling Debug] y_origin shape=[";
            for (int64_t i = 0; i < yOriginShape.GetDimNum(); ++i) {
                std::cout << yOriginShape.GetDim(i);
                if (i + 1 < yOriginShape.GetDimNum()) {
                    std::cout << ", ";
                }
            }
            std::cout << "], dimNum=" << yOriginShape.GetDimNum() << std::endl;
        }
    }

    if (isGroupIndex_ == 1) {
        auto groupIndexStorageShape = tilingContext->GetInputShape(GROUP_INDEX_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext, groupIndexStorageShape);
        const gert::Shape& groupIndexShape = groupIndexStorageShape->GetStorageShape();

        std::cout << "[ClampedSwigluGrad Tiling Debug] group_index shape=[";
        for (int64_t i = 0; i < groupIndexShape.GetDimNum(); ++i) {
            std::cout << groupIndexShape.GetDim(i);
            if (i + 1 < groupIndexShape.GetDimNum()) {
                std::cout << ", ";
            }
        }
        std::cout << "], dimNum=" << groupIndexShape.GetDimNum() << std::endl;

        OP_CHECK_IF(
            groupIndexShape.GetDimNum() != 1,
            OP_LOGE(tilingContext->GetNodeName(), "group_index must be 1D, got %ld dims.", groupIndexShape.GetDimNum()),
            return ge::GRAPH_FAILED);

        groupIndexG_ = groupIndexShape.GetDim(0);
    }

    std::cout << "[ClampedSwigluGrad Tiling Debug] ParseOptionalInputs done: groupIndexG="
              << groupIndexG_ << std::endl;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ClampedSwigluGradArch35Tiling::ParseAttrs()
{
    hasClamp_ = 0;
    clampLimit_ = 0.0f;

    auto attrs = tilingContext->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, attrs);
    const float* clampLimitAttr = attrs->GetAttrPointer<float>(CLAMPLIMIT_ATTR_INDEX);

    std::cout << "[ClampedSwigluGrad Tiling Debug] ParseAttrs: clampLimitAttr="
              << (clampLimitAttr == nullptr ? "nullptr" : "not null") << std::endl;

    if (clampLimitAttr != nullptr && *clampLimitAttr > 0) {
        hasClamp_ = 1;
        clampLimit_ = *clampLimitAttr;
    }

    std::cout << "[ClampedSwigluGrad Tiling Debug] ParseAttrs done: hasClamp=" << hasClamp_
              << ", clampLimit=" << clampLimit_ << std::endl;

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

    std::cout << "[ClampedSwigluGrad Tiling Debug] CalcTilingStrategy begin: T=" << totalRows_
              << ", H=" << H_ << ", HA=" << HA << ", dim2H=" << dim2H_
              << ", dim2HA=" << dim2HA << ", dtype="
              << ge::TypeUtils::DataTypeToSerialString(gradOutputDtype).c_str()
              << ", dt=" << dt << ", coreNumAll=" << coreNumAll_
              << ", ubAvailable=" << ubAvailable << ", ubMargin=" << ubMargin
              << ", ubUsableBeforeTopk=" << ubUsable << std::endl;

    OP_CHECK_IF(
        ubUsable <= 0,
        OP_LOGE(tilingContext->GetNodeName(), "UB too small: available=%ld, margin=%ld", ubAvailable, ubMargin),
        return ge::GRAPH_FAILED);

    int64_t veccalcPerRow = (dt < FP32_BYTES) ? (3 * HA * FP32_BYTES) : 0;
    int64_t ioQueuesPerRow = (2 * HA + 2 * dim2HA + dim2HA) * dt;

    std::cout << "[ClampedSwigluGrad Tiling Debug] CalcTilingStrategy normal before optional: veccalcPerRow="
              << veccalcPerRow << ", ioQueuesPerRow=" << ioQueuesPerRow << std::endl;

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

    std::cout << "[ClampedSwigluGrad Tiling Debug] CalcTilingStrategy normal after optional: veccalcPerRow="
              << veccalcPerRow << ", ioQueuesPerRow=" << ioQueuesPerRow
              << ", totalPerRowNormal=" << totalPerRowNormal
              << ", isWeight=" << isWeight_ << ", isYOrigin=" << isYOrigin_ << std::endl;

    OP_CHECK_IF(
        totalPerRowNormal <= 0,
        OP_LOGE(tilingContext->GetNodeName(), "totalPerRowNormal is invalid, value=%ld", totalPerRowNormal),
        return ge::GRAPH_FAILED);

    std::cout << "[ClampedSwigluGrad Tiling Debug] CalcTilingStrategy: ubUsable=" << ubUsable << std::endl;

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

        std::cout << "[ClampedSwigluGrad Tiling Debug] CalcTilingStrategy splitHidden branch before check: "
                  << "veccalcBytesPerChunkElement=" << veccalcBytesPerChunkElement
                  << ", bytesPerChunkElement=" << bytesPerChunkElement
                  << ", chunkFixedOverhead=" << chunkFixedOverhead
                  << ", ubUsable=" << ubUsable << std::endl;

        OP_CHECK_IF(
            bytesPerChunkElement <= 0 || ubUsable <= chunkFixedOverhead,
            OP_LOGE(
                tilingContext->GetNodeName(),
                "invalid chunk ub params, ubUsable=%ld, chunkFixedOverhead=%ld, bytesPerChunkElement=%ld",
                ubUsable, chunkFixedOverhead, bytesPerChunkElement),
            return ge::GRAPH_FAILED);

        int64_t rawUbChunkH = (ubUsable - chunkFixedOverhead) / bytesPerChunkElement;
        ubChunkH = FloorAlign(rawUbChunkH, FP32_ALIGN);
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

        int64_t dwAccumBytes = ((numChunksPerRow * FP32_BYTES + 31) / 32) * 32;
        int64_t weightDwBytes = isWeight_ ? 64 : 0;
        int64_t actualFixedOverhead = dwAccumBytes + weightDwBytes;
        if (actualFixedOverhead > 128) {
            int64_t correctedAvailable = ubUsable - actualFixedOverhead;
            if (correctedAvailable > 0 && bytesPerChunkElement > 0) {
                int64_t correctedRawUbChunkH = correctedAvailable / bytesPerChunkElement;
                int64_t correctedUbChunkH = FloorAlign(correctedRawUbChunkH, FP32_ALIGN);
                if (correctedUbChunkH < FP32_ALIGN) {
                    correctedUbChunkH = FP32_ALIGN;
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

        std::cout << "[ClampedSwigluGrad Tiling Debug] CalcTilingStrategy splitHidden branch result: "
                  << "rawUbChunkH=" << rawUbChunkH
                  << ", ubChunkH=" << ubChunkH
                  << ", numChunksPerRow=" << numChunksPerRow
                  << ", blkH=" << blkH << std::endl;
    } else {
        splitHidden = 0;
        ubChunkH = HA;
        numChunksPerRow = 1;

        int64_t rawBlkH = ubUsable / totalPerRowNormal;
        blkH = rawBlkH;

        std::cout << "[ClampedSwigluGrad Tiling Debug] CalcTilingStrategy normal branch before align: rawBlkH="
                  << rawBlkH << ", totalRows=" << totalRows_ << std::endl;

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

        std::cout << "[ClampedSwigluGrad Tiling Debug] CalcTilingStrategy normal branch result: blkH="
                  << blkH << ", ubChunkH=" << ubChunkH
                  << ", numChunksPerRow=" << numChunksPerRow << std::endl;
    }

    int64_t coreNum = coreNumAll_;
    int64_t rFB = CeilDiv(totalRows_, coreNum);
    rFB = CeilDiv(rFB, blkH) * blkH;
    if (rFB <= 0) {
        rFB = 1;
    }
    int64_t usedCoreNum = CeilDiv(totalRows_, rFB);

    std::cout << "[ClampedSwigluGrad Tiling Debug] CalcTilingStrategy core split: coreNum="
              << coreNum << ", totalRows=" << totalRows_ << ", blkH=" << blkH
              << ", blockFactor(rFB)=" << rFB << ", usedCoreNum=" << usedCoreNum << std::endl;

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

    std::cout << "[ClampedSwigluGrad Tiling Debug] CalcTilingStrategy schedule select: canUseSimt="
              << canUseSimt << ", totalRows=" << totalRows_
              << ", coreNumAll/2=" << coreNumAll_ / 2
              << ", H=" << H_ << ", VL_FP32_ARCH35/2=" << VL_FP32_ARCH35 / 2
              << ", schMode=" << schMode_
              << ((schMode_ == TPL_SIMT_KERNEL) ? " (SIMT)" : " (REGBASE)") << std::endl;

    std::cout << "[ClampedSwigluGrad Tiling Debug] TilingData final in CalcTilingStrategy: coreNumAll="
              << tiling->coreNumAll << ", totalRows=" << tiling->totalRows
              << ", H=" << tiling->H << ", blkH=" << tiling->blkH
              << ", splitHidden=" << tiling->splitHidden
              << ", clampLimit=" << tiling->clampLimit
              << ", groupIndexG=" << tiling->groupIndexG
              << ", ubChunkH=" << tiling->ubChunkH
              << ", numChunksPerRow=" << tiling->numChunksPerRow
              << ", blockFactor=" << tiling->blockFactor << std::endl;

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
    std::cout << "[ClampedSwigluGrad Tiling Debug] SetTilingData called" << std::endl;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ClampedSwigluGradArch35Tiling::GetShapeAttrsInfo()
{
    std::cout << "[ClampedSwigluGrad Tiling Debug] GetShapeAttrsInfo begin, node="
              << tilingContext->GetNodeName() << std::endl;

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
              << std::endl;

    std::cout << "[ClampedSwigluGrad Tiling Debug] GetShapeAttrsInfo done, tiling data memset finished" << std::endl;

    return ge::GRAPH_SUCCESS;
}

bool ClampedSwigluGradArch35Tiling::IsCapable()
{
    std::cout << "[ClampedSwigluGrad Tiling Debug] IsCapable called, return true" << std::endl;
    return true;
}

ge::graphStatus ClampedSwigluGradArch35Tiling::DoOpTiling()
{
    std::cout << "[ClampedSwigluGrad Tiling Debug] DoOpTiling begin: totalRows=" << totalRows_
              << ", H=" << H_ << std::endl;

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

        std::cout << "[ClampedSwigluGrad Tiling Debug] DoOpTiling zero shape branch: coreNumAll="
                  << tiling->coreNumAll << ", totalRows=" << tiling->totalRows
                  << ", H=" << tiling->H << ", blkH=" << tiling->blkH
                  << ", splitHidden=" << tiling->splitHidden
                  << ", blockFactor=" << tiling->blockFactor
                  << ", groupIndexG=" << tiling->groupIndexG
                  << ", ubChunkH=" << tiling->ubChunkH
                  << ", numChunksPerRow=" << tiling->numChunksPerRow
                  << ", schMode=" << schMode_ << std::endl;

        return ge::GRAPH_SUCCESS;
    }

    OP_CHECK_IF(
        CalcTilingStrategy() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "CalcTilingStrategy failed"),
        return ge::GRAPH_FAILED);

    std::cout << "[ClampedSwigluGrad Tiling Debug] DoOpTiling done: coreNumAll="
              << tiling->coreNumAll << ", totalRows=" << tiling->totalRows
              << ", H=" << tiling->H << ", blkH=" << tiling->blkH
              << ", splitHidden=" << tiling->splitHidden
              << ", clampLimit=" << tiling->clampLimit
              << ", blockFactor=" << tiling->blockFactor
              << ", groupIndexG=" << tiling->groupIndexG
              << ", ubChunkH=" << tiling->ubChunkH
              << ", numChunksPerRow=" << tiling->numChunksPerRow
              << ", schMode=" << schMode_ << std::endl;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ClampedSwigluGradArch35Tiling::DoLibApiTiling()
{
    std::cout << "[ClampedSwigluGrad Tiling Debug] DoLibApiTiling called" << std::endl;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ClampedSwigluGradArch35Tiling::GetWorkspaceSize()
{
    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;

    std::cout << "[ClampedSwigluGrad Tiling Debug] GetWorkspaceSize: workspace[0]="
              << currentWorkspace[0] << std::endl;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ClampedSwigluGradArch35Tiling::PostTiling()
{
    uint64_t tilingKey = GetTilingKey();
    tilingContext->SetTilingKey(tilingKey);

    std::cout << "[ClampedSwigluGrad Tiling] Strategy: schMode=" << schMode_
              << ((schMode_ == TPL_SIMT_KERNEL) ? " (SIMT)" : " (REGBASE)")
              << ", blkH=" << tiling->blkH << ", splitHidden=" << tiling->splitHidden
              << ", ubChunkH=" << tiling->ubChunkH
              << ", numChunksPerRow=" << tiling->numChunksPerRow
              << ", tilingKey=" << tilingKey
              << std::endl;

    if (totalRows_ == 0 || H_ == 0) {
        tilingContext->SetBlockDim(1);
        std::cout << "[ClampedSwigluGrad Tiling Debug] PostTiling set blockDim=1 for zero shape" << std::endl;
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

        std::cout << "[ClampedSwigluGrad Tiling Debug] PostTiling SIMT blockDim: totalRows="
                  << totalRows_ << ", coreNumAll=" << coreNumAll_
                  << ", simtRowsPerCore=" << simtRowsPerCore
                  << ", simtUsedCoreNum=" << simtUsedCoreNum << std::endl;
    } else {
        int64_t usedCoreNum = CeilDiv(totalRows_, tiling->blockFactor);
        if (usedCoreNum <= 0) {
            usedCoreNum = 1;
        }
        tilingContext->SetBlockDim(usedCoreNum);

        std::cout << "[ClampedSwigluGrad Tiling Debug] PostTiling REGBASE blockDim: totalRows="
                  << totalRows_ << ", blockFactor=" << tiling->blockFactor
                  << ", usedCoreNum=" << usedCoreNum << std::endl;
    }

    std::cout << "[ClampedSwigluGrad Tiling Debug] PostTiling final tiling data: coreNumAll="
              << tiling->coreNumAll << ", totalRows=" << tiling->totalRows
              << ", H=" << tiling->H << ", blkH=" << tiling->blkH
              << ", splitHidden=" << tiling->splitHidden
              << ", clampLimit=" << tiling->clampLimit
              << ", blockFactor=" << tiling->blockFactor
              << ", groupIndexG=" << tiling->groupIndexG
              << ", ubChunkH=" << tiling->ubChunkH
              << ", numChunksPerRow=" << tiling->numChunksPerRow
              << ", tilingKey=" << tilingKey
              << ", flags(isWeight=" << isWeight_
              << ", isYOrigin=" << isYOrigin_
              << ", isGroupIndex=" << isGroupIndex_
              << ", hasClamp=" << hasClamp_ << ")" << std::endl;

    return ge::GRAPH_SUCCESS;
}

uint64_t ClampedSwigluGradArch35Tiling::GetTilingKey() const
{
    uint64_t key = GET_TPL_TILING_KEY(
        static_cast<uint32_t>(schMode_), static_cast<uint32_t>(hasClamp_),
        static_cast<uint32_t>(isWeight_), static_cast<uint32_t>(isYOrigin_),
        static_cast<uint32_t>(isGroupIndex_));

    std::cout << "[ClampedSwigluGrad Tiling Debug] GetTilingKey: key=" << key
              << ", schMode=" << schMode_
              << ((schMode_ == TPL_SIMT_KERNEL) ? " (SIMT)" : " (REGBASE)")
              << ", hasClamp=" << hasClamp_
              << ", isWeight=" << isWeight_
              << ", isYOrigin=" << isYOrigin_
              << ", isGroupIndex=" << isGroupIndex_
              << std::endl;

    OP_LOGI(tilingContext->GetNodeName(),
        "GetTilingKey: key=%lu, schMode=%ld, hasClamp=%ld, isWeight=%ld, isYOrigin=%ld, isGroupIndex=%ld",
        key, schMode_, hasClamp_, isWeight_, isYOrigin_, isGroupIndex_);
    return key;
}

ge::graphStatus Tiling4ClampedSwigluGradArch35(gert::TilingContext* tilingContextGen)
{
    std::cout << "[ClampedSwigluGrad Tiling Debug] Tiling4ClampedSwigluGradArch35 called" << std::endl;
    return TilingRegistry::GetInstance().DoTilingImpl(tilingContextGen);
}

ge::graphStatus TilingPrepare4ClampedSwigluGradArch35(gert::TilingParseContext* context)
{
    std::cout << "[ClampedSwigluGrad Tiling Debug] TilingPrepare4ClampedSwigluGradArch35 begin" << std::endl;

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

    std::cout << "[ClampedSwigluGrad Tiling Debug] TilingPrepare4ClampedSwigluGradArch35 done: coreNum="
              << compileInfo->coreNum << ", ubSize=" << compileInfo->ubSize << std::endl;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ClampedSwigluGrad)
    .Tiling(Tiling4ClampedSwigluGradArch35)
    .TilingParse<ClampedSwigluGradCompileInfo>(TilingPrepare4ClampedSwigluGradArch35);

REGISTER_OPS_TILING_TEMPLATE(ClampedSwigluGrad, ClampedSwigluGradArch35Tiling, 10);

} // namespace optiling
