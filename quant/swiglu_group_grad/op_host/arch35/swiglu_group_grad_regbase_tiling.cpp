/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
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

#include "swiglu_group_grad_regbase_tiling.h"
#include <algorithm>
#include <iostream>
#include <limits>
#include <graph/utils/type_utils.h>
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {

constexpr uint64_t WS_SYS_SIZE = 0U;
constexpr int64_t FP32_BYTES_HOST = 4;
constexpr int64_t FP32_ALIGN_HOST = 8;
constexpr int64_t VEC_ALIGN_HOST = 64;
constexpr int64_t UB_MARGIN_BYTES = 8 * 1024;
constexpr int64_t HIDDEN_MULTICORE_MIN_ELEMENTS = 2048;

namespace {
inline int64_t AlignUpHost(int64_t n, int64_t a)
{
    if (a <= 0) {
        return n;
    }
    return ((n + a - 1) / a) * a;
}

inline int64_t FloorAlignHost(int64_t n, int64_t a)
{
    if (a <= 0) {
        return n;
    }
    return (n / a) * a;
}

inline int64_t CeilDivHost(int64_t a, int64_t b)
{
    if (b <= 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

} // namespace

ge::graphStatus SwigluGroupGradArch35Tiling::GetPlatformInfo()
{
    std::cout << "[SGG_TILING][GetPlatformInfo][BEGIN] node=" << tilingContext->GetNodeName() << std::endl;
    auto platformInfo = tilingContext->GetPlatformInfo();
    if (platformInfo != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        coreNumAll_ = ascendcPlatform.GetCoreNumAiv();
        uint64_t ubSizePlatform = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize_ = ubSizePlatform;
        std::cout << "[SGG_TILING][GetPlatformInfo] source=platformInfo" << std::endl;
    } else {
        auto compileInfoPtr = tilingContext->GetCompileInfo<SwigluGroupGradCompileInfo>();
        OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(tilingContext->GetNodeName(), "compileInfoPtr is null"),
                    return ge::GRAPH_FAILED);
        coreNumAll_ = static_cast<int64_t>(compileInfoPtr->coreNum);
        ubSize_ = compileInfoPtr->ubSize;
        std::cout << "[SGG_TILING][GetPlatformInfo] source=compileInfo" << std::endl;
    }
    OP_CHECK_IF(coreNumAll_ == 0, OP_LOGE(tilingContext->GetNodeName(), "coreNumAll is 0"), return ge::GRAPH_FAILED);
    OP_LOGD(tilingContext->GetNodeName(), "SwigluGroupGradArch35Tiling GetPlatformInfo: coreNum=%ld, ubSize=%lu",
            coreNumAll_, ubSize_);
    std::cout << "[SGG_TILING][GetPlatformInfo][END] coreNumAll=" << coreNumAll_
              << ", ubSize=" << ubSize_ << ", ubMargin=" << UB_MARGIN_BYTES
              << ", ubUsable=" << (static_cast<int64_t>(ubSize_) - UB_MARGIN_BYTES) << std::endl;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::CalcDtype()
{
    auto inputDesc = tilingContext->GetInputDesc(GRAD_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, inputDesc);
    gradYDtype = inputDesc->GetDataType();
    if (gradYDtype != ge::DT_BF16 && gradYDtype != ge::DT_FLOAT16 && gradYDtype != ge::DT_FLOAT) {
        OP_LOGE(tilingContext->GetNodeName(), "grad_y dtype[%s] not supported",
                ge::TypeUtils::DataTypeToSerialString(gradYDtype).c_str());
        return ge::GRAPH_FAILED;
    }
    std::cout << "[SGG_TILING][CalcDtype] gradYDtypeEnum=" << static_cast<int64_t>(gradYDtype)
              << ", gradYDtype=" << ge::TypeUtils::DataTypeToSerialString(gradYDtype)
              << ", dtypeBytes=" << (gradYDtype == ge::DT_FLOAT ? 4 : 2) << std::endl;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::CheckShape()
{
    auto gradYStorageShape = tilingContext->GetInputShape(GRAD_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, gradYStorageShape);
    const gert::Shape& gradYShape = gradYStorageShape->GetStorageShape();
    std::cout << "[SGG_TILING][CheckShape] gradYShape=[";
    for (int64_t i = 0; i < static_cast<int64_t>(gradYShape.GetDimNum()); ++i) {
        std::cout << (i == 0 ? "" : ",") << gradYShape.GetDim(i);
    }
    std::cout << "], gradYDimNum=" << gradYShape.GetDimNum() << std::endl;
    OP_CHECK_IF(gradYShape.GetDimNum() != DIM_TWO && gradYShape.GetDimNum() != DIM_THREE,
                OP_LOGE(tilingContext->GetNodeName(), "grad_y must be 2D (T, H) or 3D (B, S, H), got %ld dims.",
                        gradYShape.GetDimNum()),
                return ge::GRAPH_FAILED);

    if (gradYShape.GetDimNum() == DIM_TWO) {
        totalRows_ = gradYShape.GetDim(0);
    } else {
        const int64_t gradYDim0 = gradYShape.GetDim(0);
        const int64_t gradYDim1 = gradYShape.GetDim(1);
        OP_CHECK_IF(
            gradYDim0 > 0 && gradYDim1 > std::numeric_limits<int64_t>::max() / gradYDim0,
            OP_LOGE(tilingContext->GetNodeName(), "grad_y rows overflow: dim0=%ld, dim1=%ld", gradYDim0, gradYDim1),
            return ge::GRAPH_FAILED);
        totalRows_ = gradYDim0 * gradYDim1;
    }
    H_ = gradYShape.GetDim(gradYShape.GetDimNum() - 1);

    auto xStorageShape = tilingContext->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, xStorageShape);
    const gert::Shape& xShape = xStorageShape->GetStorageShape();
    std::cout << "[SGG_TILING][CheckShape] xShape=[";
    for (int64_t i = 0; i < static_cast<int64_t>(xShape.GetDimNum()); ++i) {
        std::cout << (i == 0 ? "" : ",") << xShape.GetDim(i);
    }
    std::cout << "], xDimNum=" << xShape.GetDimNum() << std::endl;
    OP_CHECK_IF(xShape.GetDimNum() != gradYShape.GetDimNum(),
                OP_LOGE(tilingContext->GetNodeName(), "x dims=%ld must match grad_y dims=%ld", xShape.GetDimNum(),
                        gradYShape.GetDimNum()),
                return ge::GRAPH_FAILED);

    int64_t xTotalRows = xShape.GetDim(0);
    if (xShape.GetDimNum() == DIM_THREE) {
        const int64_t xDim0 = xShape.GetDim(0);
        const int64_t xDim1 = xShape.GetDim(1);
        OP_CHECK_IF(xDim0 != gradYShape.GetDim(0) || xDim1 != gradYShape.GetDim(1),
                    OP_LOGE(tilingContext->GetNodeName(), "x [B,S] must match grad_y [B,S]"), return ge::GRAPH_FAILED);
        OP_CHECK_IF(xDim0 > 0 && xDim1 > std::numeric_limits<int64_t>::max() / xDim0,
                    OP_LOGE(tilingContext->GetNodeName(), "x rows overflow: dim0=%ld, dim1=%ld", xDim0, xDim1),
                    return ge::GRAPH_FAILED);
        xTotalRows = xDim0 * xDim1;
    }
    dim2H_ = xShape.GetDim(xShape.GetDimNum() - 1);

    OP_CHECK_IF(xTotalRows != totalRows_,
                OP_LOGE(tilingContext->GetNodeName(), "x rows=%ld != grad_y rows=%ld", xTotalRows, totalRows_),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dim2H_ != H_ * DIM_TWO,
                OP_LOGE(tilingContext->GetNodeName(), "x.shape[-1]=%ld != 2*H=%ld", dim2H_, H_ * DIM_TWO),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(H_ <= 0, OP_LOGE(tilingContext->GetNodeName(), "H=%ld must be > 0", H_), return ge::GRAPH_FAILED);
    std::cout << "[SGG_TILING][CheckShape][END] totalRows=" << totalRows_ << ", H=" << H_
              << ", dim2H=" << dim2H_ << ", xTotalRows=" << xTotalRows << std::endl;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::ParseOptionalInputs()
{
    isWeight_ = 0;
    isYOrigin_ = 0;
    isGroupIndex_ = 0;
    groupIndexG_ = 0;

    auto weightStorageShape = tilingContext->GetOptionalInputShape(WEIGHT_INDEX);
    auto yOriginStorageShape = tilingContext->GetOptionalInputShape(YORIGIN_INDEX);
    auto groupIndexStorageShape = tilingContext->GetOptionalInputShape(GROUP_INDEX_INDEX);
    isWeight_ = (weightStorageShape != nullptr && weightStorageShape->GetStorageShape().GetDimNum() > 0) ? 1 : 0;
    isYOrigin_ = (yOriginStorageShape != nullptr && yOriginStorageShape->GetStorageShape().GetDimNum() > 0) ? 1 : 0;
    isGroupIndex_ = (groupIndexStorageShape != nullptr && groupIndexStorageShape->GetStorageShape().GetDimNum() > 0) ?
                        1 :
                        0;
    std::cout << "[SGG_TILING][ParseOptionalInputs] isWeight=" << isWeight_
              << ", isYOrigin=" << isYOrigin_ << ", isGroupIndex=" << isGroupIndex_ << std::endl;

    if (isWeight_ == 1) {
        const gert::Shape& weightShapeForPrint = weightStorageShape->GetStorageShape();
        std::cout << "[SGG_TILING][ParseOptionalInputs] weightShape=[";
        for (int64_t i = 0; i < static_cast<int64_t>(weightShapeForPrint.GetDimNum()); ++i) {
            std::cout << (i == 0 ? "" : ",") << weightShapeForPrint.GetDim(i);
        }
        std::cout << "]" << std::endl;
    }
    if (isYOrigin_ == 1) {
        const gert::Shape& yOriginShapeForPrint = yOriginStorageShape->GetStorageShape();
        std::cout << "[SGG_TILING][ParseOptionalInputs] yOriginShape=[";
        for (int64_t i = 0; i < static_cast<int64_t>(yOriginShapeForPrint.GetDimNum()); ++i) {
            std::cout << (i == 0 ? "" : ",") << yOriginShapeForPrint.GetDim(i);
        }
        std::cout << "]" << std::endl;
    }
    if (isGroupIndex_ == 1) {
        const gert::Shape& groupIndexShapeForPrint = groupIndexStorageShape->GetStorageShape();
        std::cout << "[SGG_TILING][ParseOptionalInputs] groupIndexShape=[";
        for (int64_t i = 0; i < static_cast<int64_t>(groupIndexShapeForPrint.GetDimNum()); ++i) {
            std::cout << (i == 0 ? "" : ",") << groupIndexShapeForPrint.GetDim(i);
        }
        std::cout << "]" << std::endl;
    }

    OP_CHECK_IF(isWeight_ != isYOrigin_,
                OP_LOGE(tilingContext->GetNodeName(), "weight and y_origin must be provided together"),
                return ge::GRAPH_FAILED);

    if (isWeight_ == 1) {
        const gert::Shape& weightShape = weightStorageShape->GetStorageShape();
        const gert::Shape& gradYShape = tilingContext->GetInputShape(GRAD_Y_INDEX)->GetStorageShape();
        OP_CHECK_IF(weightShape.GetDimNum() != gradYShape.GetDimNum(),
                    OP_LOGE(tilingContext->GetNodeName(), "weight dims=%ld must match grad_y dims=%ld",
                            weightShape.GetDimNum(), gradYShape.GetDimNum()),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(weightShape.GetDim(weightShape.GetDimNum() - 1) != 1,
                    OP_LOGE(tilingContext->GetNodeName(), "weight.shape[-1]=%ld must be 1",
                            weightShape.GetDim(weightShape.GetDimNum() - 1)),
                    return ge::GRAPH_FAILED);
        if (gradYShape.GetDimNum() == DIM_THREE) {
            OP_CHECK_IF(weightShape.GetDim(0) != gradYShape.GetDim(0) || weightShape.GetDim(1) != gradYShape.GetDim(1),
                        OP_LOGE(tilingContext->GetNodeName(), "weight [B,S] must match grad_y [B,S]"),
                        return ge::GRAPH_FAILED);
        } else {
            OP_CHECK_IF(weightShape.GetDim(0) != totalRows_,
                        OP_LOGE(tilingContext->GetNodeName(), "weight.shape[0]=%ld != totalRows=%ld",
                                weightShape.GetDim(0), totalRows_),
                        return ge::GRAPH_FAILED);
        }
        auto gradWeightOut = tilingContext->GetOutputShape(1);
        OP_CHECK_IF(gradWeightOut == nullptr,
                    OP_LOGE(tilingContext->GetNodeName(), "grad_weight must be non-null when weight is present"),
                    return ge::GRAPH_FAILED);
    }

    if (isYOrigin_ == 1) {
        const gert::Shape& yOriginShape = yOriginStorageShape->GetStorageShape();
        const gert::Shape& gradYShape = tilingContext->GetInputShape(GRAD_Y_INDEX)->GetStorageShape();
        OP_CHECK_IF(yOriginShape.GetDimNum() != gradYShape.GetDimNum(),
                    OP_LOGE(tilingContext->GetNodeName(), "y_origin dims=%ld must match grad_y dims=%ld",
                            yOriginShape.GetDimNum(), gradYShape.GetDimNum()),
                    return ge::GRAPH_FAILED);
        for (int64_t i = 0; i < static_cast<int64_t>(gradYShape.GetDimNum()); ++i) {
            OP_CHECK_IF(
                yOriginShape.GetDim(i) != gradYShape.GetDim(i),
                OP_LOGE(tilingContext->GetNodeName(), "y_origin.shape[%ld]=%ld must match grad_y.shape[%ld]=%ld", i,
                        yOriginShape.GetDim(i), i, gradYShape.GetDim(i)),
                return ge::GRAPH_FAILED);
        }
    }

    if (isGroupIndex_ == 1) {
        const gert::Shape& groupIndexShape = groupIndexStorageShape->GetStorageShape();
        OP_CHECK_IF(groupIndexShape.GetDimNum() != 1 || groupIndexShape.GetDim(0) < 1,
                    OP_LOGE(tilingContext->GetNodeName(), "group_index must be a non-empty 1D tensor"),
                    return ge::GRAPH_FAILED);
        groupIndexG_ = groupIndexShape.GetDim(0);
    }
    std::cout << "[SGG_TILING][ParseOptionalInputs][END] groupIndexG=" << groupIndexG_ << std::endl;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::ParseAttrs()
{
    hasClamp_ = 0;
    clampLimit_ = 0.0f;
    auto attrs = tilingContext->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, attrs);
    const float* clampLimitAttr = attrs->GetAttrPointer<float>(CLAMPLIMIT_ATTR_INDEX);
    if (clampLimitAttr != nullptr) {
        OP_CHECK_IF(!(*clampLimitAttr >= 0.0f),
                    OP_LOGE(tilingContext->GetNodeName(), "clamp_limit must be greater than or equal to 0, but got %f",
                            *clampLimitAttr),
                    return ge::GRAPH_FAILED);
        if (*clampLimitAttr > 0.0f) {
            hasClamp_ = 1;
            clampLimit_ = *clampLimitAttr;
        }
    }
    std::cout << "[SGG_TILING][ParseAttrs] attrPresent=" << (clampLimitAttr != nullptr ? 1 : 0)
              << ", hasClamp=" << hasClamp_ << ", clampLimit=" << clampLimit_ << std::endl;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::CalcTilingStrategy()
{
    int64_t HA = AlignUpHost(H_, VEC_ALIGN_HOST);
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
    int64_t ubUsable = ubAvailable - UB_MARGIN_BYTES;
    std::cout << "[SGG_TILING][CalcTilingStrategy][BEGIN] node=" << tilingContext->GetNodeName()
              << ", totalRows=" << totalRows_ << ", H=" << H_ << ", dim2H=" << dim2H_
              << ", HA=" << HA << ", dim2HA=" << dim2HA << ", dtypeBytes=" << dt
              << ", coreNumAll=" << coreNumAll_ << ", ubAvailable=" << ubAvailable
              << ", ubMargin=" << UB_MARGIN_BYTES << ", ubUsable=" << ubUsable << std::endl;
    OP_CHECK_IF(
        ubUsable <= 0,
        OP_LOGE(tilingContext->GetNodeName(), "UB too small: available=%ld, margin=%ld", ubAvailable, UB_MARGIN_BYTES),
        return ge::GRAPH_FAILED);

    auto calcNormalBytes = [&](int64_t rows) -> int64_t {
        int64_t dyQBytes = 2 * rows * HA * dt;
        int64_t xQBytes = 2 * rows * dim2HA * dt;
        int64_t dxOutQBytes = rows * dim2HA * dt;
        int64_t veccalcBytes = 0;
        if (dt < FP32_BYTES_HOST) {
            veccalcBytes += rows * HA * FP32_BYTES_HOST;
            veccalcBytes += rows * dim2HA * FP32_BYTES_HOST;
        }
        int64_t yOriginBytes = 0;
        if (isWeight_ && isYOrigin_) {
            // The normal SIMD path prefetches the next y_origin tile while
            // computing the current tile, so VECIN uses two buffers.
            yOriginBytes += 2 * rows * HA * dt;
            if (dt < FP32_BYTES_HOST) {
                yOriginBytes += rows * HA * FP32_BYTES_HOST;
            }
        }
        int64_t weightSingleBufferBytes = AlignUpHost(rows * FP32_BYTES_HOST, 32);
        int64_t weightBytes = isWeight_ ? 2 * weightSingleBufferBytes : 0;
        int64_t dwOutBytes = isWeight_ ? weightSingleBufferBytes : 0;
        return dyQBytes + xQBytes + dxOutQBytes + veccalcBytes + yOriginBytes + weightBytes + dwOutBytes;
    };

    int64_t dyQPerRow = 2 * HA * dt;
    int64_t xQPerRow = 2 * dim2HA * dt;
    int64_t dxOutQPerRow = dim2HA * dt;
    int64_t veccalcPerRow = 0;
    if (dt < FP32_BYTES_HOST) {
        veccalcPerRow += HA * FP32_BYTES_HOST;
        veccalcPerRow += dim2HA * FP32_BYTES_HOST;
    }
    int64_t yOriginPerRow = 0;
    if (isWeight_ && isYOrigin_) {
        yOriginPerRow += 2 * HA * dt;
        if (dt < FP32_BYTES_HOST) {
            yOriginPerRow += HA * FP32_BYTES_HOST;
        }
    }
    int64_t totalPerRowNormalLowerBound = dyQPerRow + xQPerRow + dxOutQPerRow + veccalcPerRow + yOriginPerRow +
                                          (isWeight_ ? 3 * FP32_BYTES_HOST : 0);
    std::cout << "[SGG_TILING][CalcTilingStrategy][NormalMemoryPerRow] dyQ=" << dyQPerRow
              << ", xQ=" << xQPerRow << ", gradXQ=" << dxOutQPerRow
              << ", vecCalc=" << veccalcPerRow << ", yOrigin=" << yOriginPerRow
              << ", weightAndGradWeightLowerBound=" << (isWeight_ ? 3 * FP32_BYTES_HOST : 0)
              << ", totalLowerBound=" << totalPerRowNormalLowerBound << std::endl;
    OP_CHECK_IF(
        totalPerRowNormalLowerBound <= 0,
        OP_LOGE(tilingContext->GetNodeName(), "totalPerRowNormal is invalid, value=%ld", totalPerRowNormalLowerBound),
        return ge::GRAPH_FAILED);

    int64_t splitHidden = 0;
    int64_t ubChunkH = HA;
    int64_t numChunksPerRow = 1;
    int64_t blkH = 0;
    int64_t selectedUbBytes = 0;

    // Follow the target-core-first strategy used by the reference tiling:
    // first determine how many hidden tiles are required to supplement the
    // row axis, then keep at least one vector of work in every hidden tile.
    int64_t hiddenSlicesNeededForTargetCore = CeilDivHost(coreNumAll_, totalRows_);
    int64_t maxHiddenSlicesByVector = CeilDivHost(HA, VEC_ALIGN_HOST);
    int64_t targetHiddenSlices = std::min(hiddenSlicesNeededForTargetCore, maxHiddenSlicesByVector);
    if (targetHiddenSlices <= 0) {
        targetHiddenSlices = 1;
    }
    bool hiddenCoreSplitRequested = targetHiddenSlices > 1;
    // Hidden splitting parallelizes gradX. When weight is present, the kernel
    // keeps gradWeight row-owned and performs its ordered partial reduction in
    // UB, so no cross-core workspace is required.
    bool forceHiddenCoreSplit = hiddenCoreSplitRequested;

    int64_t rawBlkH = ubUsable / totalPerRowNormalLowerBound;
    int64_t rowParallelCoreNum = std::min(coreNumAll_, totalRows_);
    int64_t maxRowsPerCore = CeilDivHost(totalRows_, rowParallelCoreNum);
    std::cout << "[SGG_TILING][CalcTilingStrategy][SplitDecision] hiddenSlicesNeededForTargetCore="
              << hiddenSlicesNeededForTargetCore << ", maxHiddenSlicesByVector=" << maxHiddenSlicesByVector
              << ", targetHiddenSlices=" << targetHiddenSlices
              << ", hiddenCoreSplitRequested=" << (hiddenCoreSplitRequested ? 1 : 0)
              << ", forceHiddenCoreSplit=" << (forceHiddenCoreSplit ? 1 : 0)
              << ", rawBlkH=" << rawBlkH << ", rowParallelCoreNum=" << rowParallelCoreNum
              << ", maxRowsPerCore=" << maxRowsPerCore << std::endl;
    if (forceHiddenCoreSplit || rawBlkH <= 0) {
        splitHidden = 1;
    } else {
        // A core never owns more than maxRowsPerCore rows. Capping blkH here
        // avoids reserving UB for rows that cannot occur in the balanced
        // row partition, especially when T is close to the physical core count.
        blkH = std::min(rawBlkH, maxRowsPerCore);
        if (blkH >= FP32_ALIGN_HOST) {
            blkH = FloorAlignHost(blkH, FP32_ALIGN_HOST);
        }
        if (blkH <= 0) {
            blkH = 1;
        }
        while (blkH > 0 && calcNormalBytes(blkH) > ubUsable) {
            if (blkH > FP32_ALIGN_HOST) {
                blkH = FloorAlignHost(blkH - 1, FP32_ALIGN_HOST);
            } else {
                blkH--;
            }
        }
        if (blkH <= 0) {
            splitHidden = 1;
        }
    }
    std::cout << "[SGG_TILING][CalcTilingStrategy][NormalDecision] splitHidden=" << splitHidden
              << ", blkH=" << blkH
              << ", normalBytesAtBlkH=" << (blkH > 0 ? calcNormalBytes(blkH) : 0) << std::endl;

    if (splitHidden == 1) {
        auto calcSplitBytes = [&](int64_t chunkH) -> int64_t {
            int64_t chunks = CeilDivHost(HA, chunkH);
            int64_t dyQBytes = chunkH * dt;
            int64_t xQBytes = 2 * chunkH * dt;
            int64_t dxOutQBytes = 2 * chunkH * dt;
            int64_t veccalcBytes = 0;
            if (dt < FP32_BYTES_HOST) {
                veccalcBytes += chunkH * FP32_BYTES_HOST;
                veccalcBytes += 2 * chunkH * FP32_BYTES_HOST;
            }
            int64_t yOriginBytes = 0;
            if (isWeight_ && isYOrigin_) {
                yOriginBytes += chunkH * dt;
                if (dt < FP32_BYTES_HOST) {
                    yOriginBytes += chunkH * FP32_BYTES_HOST;
                }
            }
            int64_t gradWeightPartialBytes = isWeight_ ?
                AlignUpHost(chunks * FP32_BYTES_HOST, 32) : 0;
            int64_t weightBytes = isWeight_ ? AlignUpHost(FP32_ALIGN_HOST * FP32_BYTES_HOST, 32) : 0;
            return dyQBytes + xQBytes + dxOutQBytes + veccalcBytes + yOriginBytes +
                   gradWeightPartialBytes + weightBytes;
        };

        int64_t perElementBytes = 5 * dt;
        if (dt < FP32_BYTES_HOST) {
            perElementBytes += 3 * FP32_BYTES_HOST;
        }
        if (isWeight_ && isYOrigin_) {
            perElementBytes += dt;
            if (dt < FP32_BYTES_HOST) {
                perElementBytes += FP32_BYTES_HOST;
            }
        }
        int64_t minFixedBytes = isWeight_ ?
            AlignUpHost(FP32_BYTES_HOST, 32) + AlignUpHost(FP32_ALIGN_HOST * FP32_BYTES_HOST, 32) : 0;
        OP_CHECK_IF(perElementBytes <= 0 || ubUsable <= minFixedBytes,
                    OP_LOGE(tilingContext->GetNodeName(),
                            "invalid chunk ub params, ubUsable=%ld, minFixedBytes=%ld, perElementBytes=%ld", ubUsable,
                            minFixedBytes, perElementBytes),
                    return ge::GRAPH_FAILED);

        int64_t rawUbChunkH = (ubUsable - minFixedBytes) / perElementBytes;
        std::cout << "[SGG_TILING][CalcTilingStrategy][SplitMemory] perElementBytes=" << perElementBytes
                  << ", minFixedBytes=" << minFixedBytes << ", rawUbChunkH=" << rawUbChunkH << std::endl;
        ubChunkH = FloorAlignHost(rawUbChunkH, VEC_ALIGN_HOST);
        if (ubChunkH > HA) {
            ubChunkH = HA;
        }
        if (ubChunkH < VEC_ALIGN_HOST) {
            ubChunkH = VEC_ALIGN_HOST;
        }
        while (ubChunkH >= VEC_ALIGN_HOST && calcSplitBytes(ubChunkH) > ubUsable) {
            ubChunkH -= VEC_ALIGN_HOST;
        }
        OP_CHECK_IF(
            ubChunkH < VEC_ALIGN_HOST,
            OP_LOGE(tilingContext->GetNodeName(), "ubChunkH is invalid, ubUsable=%ld, H=%ld, HA=%ld", ubUsable, H_, HA),
            return ge::GRAPH_FAILED);

        if (forceHiddenCoreSplit) {
            // Choose the largest vector-aligned chunk that still creates at
            // least targetHiddenSlices. This is the one-dimensional equivalent
            // of the reference implementation's target-core + UB candidate
            // selection and maximizes UB usage under that core constraint.
            int64_t targetChunkH = HA;
            if (targetHiddenSlices > 1) {
                targetChunkH = FloorAlignHost((HA - 1) / (targetHiddenSlices - 1), VEC_ALIGN_HOST);
            }
            targetChunkH = std::max(targetChunkH, VEC_ALIGN_HOST);
            targetChunkH = std::min(targetChunkH, HA);
            std::cout << "[SGG_TILING][CalcTilingStrategy][SplitTarget] targetChunkH=" << targetChunkH
                      << ", ubChunkHBeforeTarget=" << ubChunkH << std::endl;
            ubChunkH = std::min(ubChunkH, targetChunkH);
        }

        numChunksPerRow = CeilDivHost(HA, ubChunkH);
        blkH = 1;
        selectedUbBytes = calcSplitBytes(ubChunkH);
        std::cout << "[SGG_TILING][CalcTilingStrategy][SplitFinal] ubChunkH=" << ubChunkH
                  << ", numChunksPerRow=" << numChunksPerRow
                  << ", splitUbBytes=" << selectedUbBytes
                  << ", tailChunkElements=" << (H_ - (numChunksPerRow - 1) * ubChunkH) << std::endl;
    } else {
        ubChunkH = HA;
        numChunksPerRow = 1;
        selectedUbBytes = calcNormalBytes(blkH);
    }

    int64_t coreNum = coreNumAll_;
    int64_t totalTasks = totalRows_;
    if (splitHidden == 1) {
        if (numChunksPerRow > 0 && totalRows_ > std::numeric_limits<int64_t>::max() / numChunksPerRow) {
            totalTasks = std::numeric_limits<int64_t>::max();
        } else {
            totalTasks = totalRows_ * numChunksPerRow;
        }
    }
    // A task is one point in the two-dimensional (row, hiddenChunk) grid.
    // Weight and non-weight paths use the same grid for gradX. The weight path
    // computes gradWeight separately with deterministic row ownership.
    int64_t schedulingTasks = totalTasks;
    int64_t usedCoreNum = std::min(coreNum, schedulingTasks);
    if (usedCoreNum <= 0) {
        usedCoreNum = 1;
    }
    int64_t rowsPerCoreFloor = totalRows_ / usedCoreNum;
    int64_t rowTailCoreNum = totalRows_ % usedCoreNum;
    int64_t tasksPerCoreFloor = schedulingTasks / usedCoreNum;
    int64_t taskTailCoreNum = schedulingTasks % usedCoreNum;
    int64_t normalCoreProcessNum = CeilDivHost(schedulingTasks, usedCoreNum);
    int64_t tailCoreProcessNum = taskTailCoreNum == 0 ? normalCoreProcessNum : tasksPerCoreFloor;
    long double ubUseRate = ubUsable == 0 ? 0.0L :
        static_cast<long double>(selectedUbBytes) / static_cast<long double>(ubUsable);
    long double coreUseRate = coreNum == 0 ? 0.0L :
        static_cast<long double>(usedCoreNum) / static_cast<long double>(coreNum);
    std::cout << "[SGG_TILING][CalcTilingStrategy][CoreDistribution] schedulingTasks=" << schedulingTasks
              << ", usedCoreNum=" << usedCoreNum << ", rowsPerCoreFloor=" << rowsPerCoreFloor
              << ", rowTailCoreNum=" << rowTailCoreNum << ", tasksPerCoreFloor=" << tasksPerCoreFloor
              << ", taskTailCoreNum=" << taskTailCoreNum
              << ", normalCoreProcessNum=" << normalCoreProcessNum
              << ", tailCoreProcessNum=" << tailCoreProcessNum
              << ", coreUseRate=" << static_cast<double>(coreUseRate) << std::endl;
    std::cout << "[SGG_TILING][CalcTilingStrategy][TwoDimSplit] rowTileNum=" << totalRows_
              << ", hiddenTileNum=" << numChunksPerRow << ", totalTileNum=" << totalTasks
              << ", usedCoreNum=" << usedCoreNum << ", selectedUbBytes=" << selectedUbBytes
              << ", availableUbBytes=" << ubUsable
              << ", ubUseRate=" << static_cast<double>(ubUseRate) << std::endl;

    tiling->coreNumAll = coreNum;
    tiling->totalRows = totalRows_;
    tiling->H = H_;
    tiling->blkH = blkH;
    tiling->splitHidden = splitHidden;
    tiling->clampLimit = clampLimit_;
    tiling->groupIndexG = groupIndexG_;
    tiling->ubChunkH = ubChunkH;
    tiling->numChunksPerRow = numChunksPerRow;
    // blockFactor stores the actual used core count. The kernel derives a
    // balanced row range or a row-by-hidden task range from this value.
    tiling->blockFactor = usedCoreNum;

    schMode_ = TPL_REGBASE_KERNEL;

    OP_LOGD(tilingContext->GetNodeName(),
            "CalcTilingStrategy: coreNum=%ld, T=%ld, H=%ld, HA=%ld, blkH=%ld, totalTasks=%ld, usedCores=%ld, splitHidden=%ld, "
            "ubChunkH=%ld, numChunksPerRow=%ld, isWeight=%ld, isYOrigin=%ld, isGroupIndex=%ld, hasClamp=%ld, "
            "clampLimit=%.2f, schMode=%ld",
            coreNum, totalRows_, H_, HA, blkH, totalTasks, usedCoreNum, splitHidden, ubChunkH, numChunksPerRow, isWeight_,
            isYOrigin_, isGroupIndex_, hasClamp_, clampLimit_, schMode_);
    std::cout << "[SGG_TILING][CalcTilingStrategy][FINAL] coreNumAll=" << tiling->coreNumAll
              << ", totalRows=" << tiling->totalRows << ", H=" << tiling->H << ", blkH=" << tiling->blkH
              << ", splitHidden=" << tiling->splitHidden << ", clampLimit=" << tiling->clampLimit
              << ", blockFactor=" << tiling->blockFactor << ", groupIndexG=" << tiling->groupIndexG
              << ", ubChunkH=" << tiling->ubChunkH << ", numChunksPerRow=" << tiling->numChunksPerRow
              << ", totalRowChunkTasks=" << totalTasks << ", schedulingTasks=" << schedulingTasks
              << ", selectedUbBytes=" << selectedUbBytes << ", availableUbBytes=" << ubUsable
              << ", ubUseRate=" << static_cast<double>(ubUseRate)
              << ", coreUseRate=" << static_cast<double>(coreUseRate)
              << ", hiddenPadding=" << (HA - H_)
              << ", isWeight=" << isWeight_ << ", isYOrigin=" << isYOrigin_
              << ", isGroupIndex=" << isGroupIndex_ << ", hasClamp=" << hasClamp_
              << ", schMode=" << schMode_ << std::endl;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::GetShapeAttrsInfo()
{
    std::cout << "[SGG_TILING][GetShapeAttrsInfo][BEGIN] node=" << tilingContext->GetNodeName() << std::endl;
    OP_CHECK_IF(GetPlatformInfo() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "GetPlatformInfo failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(CalcDtype() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "CalcDtype failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckShape() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "CheckShape failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(ParseOptionalInputs() != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext->GetNodeName(), "ParseOptionalInputs failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ParseAttrs() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "ParseAttrs failed"),
                return ge::GRAPH_FAILED);

    tiling = tilingContext->GetTilingData<SwigluGroupGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(SwigluGroupGradTilingData), 0, sizeof(SwigluGroupGradTilingData)) != EOK,
                OP_LOGE(tilingContext->GetNodeName(), "memset tiling data error"), return ge::GRAPH_FAILED);
    std::cout << "[SGG_TILING][GetShapeAttrsInfo][END] tilingDataSize="
              << sizeof(SwigluGroupGradTilingData) << ", totalRows=" << totalRows_ << ", H=" << H_
              << ", dim2H=" << dim2H_ << ", coreNumAll=" << coreNumAll_ << ", ubSize=" << ubSize_
              << ", dtype=" << ge::TypeUtils::DataTypeToSerialString(gradYDtype)
              << ", isWeight=" << isWeight_ << ", isYOrigin=" << isYOrigin_
              << ", isGroupIndex=" << isGroupIndex_ << ", groupIndexG=" << groupIndexG_
              << ", hasClamp=" << hasClamp_ << ", clampLimit=" << clampLimit_ << std::endl;
    return ge::GRAPH_SUCCESS;
}

bool SwigluGroupGradArch35Tiling::IsCapable()
{
    // H below half a vector cannot efficiently use the SIMD lanes. Even when
    // T is very large, the SIMT row path is better because one thread owns a
    // short row and reuses its weight/mask values.
    bool vectorLaneUsable = H_ >= VL_FP32_ARCH35 / 2;

    // A row-parallel SIMD launch is admitted only when every physical AIV can
    // receive at least one row. Small-T/medium-H workloads remain in SIMT,
    // where multiple blocks may cooperate on the hidden axis.
    bool rowsCanFillAllCores = totalRows_ >= coreNumAll_;

    // For large H, admit the two-dimensional RegBase path only when the
    // vector-aligned (row, hiddenChunk) task grid can actually reach the
    // target core count. This mirrors IsMeetTargetCoreNum in the reference.
    int64_t hiddenVectorTileNum = CeilDivHost(H_, VEC_ALIGN_HOST);
    int64_t hiddenTilesNeededForTargetCore = CeilDivHost(coreNumAll_, totalRows_);
    bool hiddenCanFillAllCores = H_ >= HIDDEN_MULTICORE_MIN_ELEMENTS &&
                                 hiddenVectorTileNum >= hiddenTilesNeededForTargetCore;
    bool capable = vectorLaneUsable && (rowsCanFillAllCores || hiddenCanFillAllCores);
    std::cout << "[SGG_TILING][IsCapable] H=" << H_ << ", totalRows=" << totalRows_
              << ", coreNumAll=" << coreNumAll_ << ", vectorLength=" << VL_FP32_ARCH35
              << ", vectorLaneThreshold=" << (VL_FP32_ARCH35 / 2)
              << ", hiddenMulticoreThreshold=" << HIDDEN_MULTICORE_MIN_ELEMENTS
              << ", hiddenVectorTileNum=" << hiddenVectorTileNum
              << ", hiddenTilesNeededForTargetCore=" << hiddenTilesNeededForTargetCore
              << ", vectorLaneUsable=" << (vectorLaneUsable ? 1 : 0)
              << ", rowsCanFillAllCores=" << (rowsCanFillAllCores ? 1 : 0)
              << ", hiddenCanFillAllCores=" << (hiddenCanFillAllCores ? 1 : 0)
              << ", capable=" << (capable ? 1 : 0) << std::endl;
    return capable;
}

ge::graphStatus SwigluGroupGradArch35Tiling::DoOpTiling()
{
    std::cout << "[SGG_TILING][DoOpTiling][BEGIN] totalRows=" << totalRows_ << ", H=" << H_ << std::endl;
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
        std::cout << "[SGG_TILING][DoOpTiling][EMPTY] coreNumAll=" << tiling->coreNumAll
                  << ", totalRows=" << tiling->totalRows << ", H=" << tiling->H
                  << ", blkH=" << tiling->blkH << ", splitHidden=" << tiling->splitHidden
                  << ", blockFactor=" << tiling->blockFactor << ", ubChunkH=" << tiling->ubChunkH
                  << ", numChunksPerRow=" << tiling->numChunksPerRow << std::endl;
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(CalcTilingStrategy() != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext->GetNodeName(), "CalcTilingStrategy failed"), return ge::GRAPH_FAILED);
    std::cout << "[SGG_TILING][DoOpTiling][END] status=GRAPH_SUCCESS" << std::endl;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::DoLibApiTiling()
{
    std::cout << "[SGG_TILING][DoLibApiTiling] status=GRAPH_SUCCESS" << std::endl;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::GetWorkspaceSize()
{
    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    std::cout << "[SGG_TILING][GetWorkspaceSize] workspaceBytes=" << currentWorkspace[0]
              << ", source=WS_SYS_SIZE, simdUserWorkspace=0" << std::endl;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::PostTiling()
{
    uint64_t tilingKey = GetTilingKey();
    tilingContext->SetTilingKey(tilingKey);

    int64_t finalBlockDim = 1;
    if (totalRows_ == 0 || H_ == 0) {
        tilingContext->SetBlockDim(1);
    } else {
        int64_t usedCoreNum = tiling->blockFactor;
        if (usedCoreNum <= 0) {
            usedCoreNum = 1;
        }
        finalBlockDim = usedCoreNum;
        tilingContext->SetBlockDim(usedCoreNum);
    }
    std::cout << "[SGG_TILING][PostTiling] tilingKey=" << tilingKey
              << ", blockDim=" << finalBlockDim << ", scheduleMode=default"
              << ", totalRows=" << totalRows_ << ", H=" << H_
              << ", blkH=" << (tiling == nullptr ? 0 : tiling->blkH)
              << ", splitHidden=" << (tiling == nullptr ? 0 : tiling->splitHidden)
              << ", blockFactor=" << (tiling == nullptr ? 0 : tiling->blockFactor)
              << ", ubChunkH=" << (tiling == nullptr ? 0 : tiling->ubChunkH)
              << ", numChunksPerRow=" << (tiling == nullptr ? 0 : tiling->numChunksPerRow) << std::endl;
    return ge::GRAPH_SUCCESS;
}

uint64_t SwigluGroupGradArch35Tiling::GetTilingKey() const
{
    uint64_t key = GET_TPL_TILING_KEY(static_cast<uint32_t>(schMode_), static_cast<uint32_t>(hasClamp_),
                                      static_cast<uint32_t>(isWeight_), static_cast<uint32_t>(isYOrigin_),
                                      static_cast<uint32_t>(isGroupIndex_));
    OP_LOGI(tilingContext->GetNodeName(),
            "GetTilingKey: key=%lu, schMode=%ld, hasClamp=%ld, isWeight=%ld, isYOrigin=%ld, isGroupIndex=%ld", key,
            schMode_, hasClamp_, isWeight_, isYOrigin_, isGroupIndex_);
    std::cout << "[SGG_TILING][GetTilingKey] key=" << key << ", schMode=" << schMode_
              << ", hasClamp=" << hasClamp_ << ", isWeight=" << isWeight_
              << ", isYOrigin=" << isYOrigin_ << ", isGroupIndex=" << isGroupIndex_ << std::endl;
    return key;
}

REGISTER_OPS_TILING_TEMPLATE(SwigluGroupGrad, SwigluGroupGradArch35Tiling, 0);

} // namespace optiling
