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
 * \file fused_mat_mul_sigmoid_tiling.cpp
 * \brief
 */

#include "fused_mat_mul_sigmoid_tiling.h"

#include <algorithm>
#include <limits>
#include "fused_mat_mul_sigmoid_tiling_key.h"
#include "error_util.h"
#include "securec.h"

namespace optiling {
namespace {
constexpr size_t MATRIX_DIM_NUM = 2;
constexpr size_t BIAS_INDEX = 2;
constexpr uint32_t CORE_RATIO = 2;
constexpr uint32_t ALIGN_SIZE = 16;
constexpr uint32_t BASE_SIZE = 128;
constexpr uint32_t K_L1_SIZE = 256;
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t QUADRUPLE_BUFFER = 4;
constexpr uint64_t INPUT_BYTES = 2;
constexpr uint64_t ACC_BYTES = 4;
constexpr int64_t MAX_DIM_SIZE = std::numeric_limits<int32_t>::max();

uint64_t CeilDiv(uint64_t value, uint64_t divisor) { return (value + divisor - 1) / divisor; }
} // namespace

void InitFusedMatMulSigmoidCompileInfo(fe::PlatFormInfos* platformInfo, FusedMatMulSigmoidCompileInfo& compileInfo)
{
    platform_ascendc::PlatformAscendC platform(platformInfo);
    compileInfo.socVersion = platform.GetSocVersion();
    compileInfo.aicNum = platform.GetCoreNumAic();
    compileInfo.aivNum = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfo.l1Size);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfo.l0aSize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfo.l0bSize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfo.l0cSize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo.ubSize);
}

bool FusedMatMulSigmoidTiling::IsCapable() { return true; }

ge::graphStatus FusedMatMulSigmoidTiling::GetPlatformInfo()
{
    auto* platformInfo = context_->GetPlatformInfo();
    if (platformInfo != nullptr) {
        InitFusedMatMulSigmoidCompileInfo(platformInfo, compileInfo_);
    } else {
        const auto* compileInfo = context_->GetCompileInfo<FusedMatMulSigmoidCompileInfo>();
        OPS_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
        compileInfo_ = *compileInfo;
    }
    OP_CHECK_IF(compileInfo_.socVersion != platform_ascendc::SocVersion::ASCEND950 &&
                    compileInfo_.socVersion != platform_ascendc::SocVersion::ASCEND350,
                OP_LOGE(context_, "FusedMatMulSigmoid only supports Ascend950 and Ascend350 (arch35)."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(compileInfo_.aicNum == 0 || compileInfo_.aivNum != CORE_RATIO * compileInfo_.aicNum,
                OP_LOGE(context_, "FusedMatMulSigmoid requires MIX 1 AIC : 2 AIV."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedMatMulSigmoidTiling::CheckDtypeAndFormat() const
{
    const auto* x1Desc = context_->GetInputDesc(0);
    const auto* x2Desc = context_->GetInputDesc(1);
    const auto* yDesc = context_->GetOutputDesc(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, x1Desc);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, x2Desc);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, yDesc);
    const auto dtype = x1Desc->GetDataType();
    OP_CHECK_IF((dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16) || x2Desc->GetDataType() != dtype ||
                    yDesc->GetDataType() != dtype,
                OP_LOGE(context_, "x1, x2 and y must have the same FLOAT16 or BF16 dtype."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(x1Desc->GetStorageFormat() != ge::FORMAT_ND || x2Desc->GetStorageFormat() != ge::FORMAT_ND ||
                    yDesc->GetStorageFormat() != ge::FORMAT_ND,
                OP_LOGE(context_, "Only ND format is supported."), return ge::GRAPH_FAILED);
    const auto* biasDesc = context_->GetOptionalInputDesc(BIAS_INDEX);
    if (biasDesc != nullptr) {
        OP_CHECK_IF((biasDesc->GetDataType() != dtype && biasDesc->GetDataType() != ge::DT_FLOAT) ||
                        biasDesc->GetStorageFormat() != ge::FORMAT_ND,
                    OP_LOGE(context_, "bias must be ND and FLOAT32 or the input dtype."), return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedMatMulSigmoidTiling::CheckBiasShape() const
{
    if (context_->GetOptionalInputDesc(BIAS_INDEX) == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    const auto* biasShape = context_->GetOptionalInputShape(BIAS_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, biasShape);
    const auto& shape = biasShape->GetStorageShape();
    const bool isVector = shape.GetDimNum() == 1 && shape.GetDim(0) == tilingData_.n;
    const bool isRow = shape.GetDimNum() == MATRIX_DIM_NUM && shape.GetDim(0) == 1 && shape.GetDim(1) == tilingData_.n;
    OP_CHECK_IF(!isVector && !isRow, OP_LOGE(context_, "bias must have shape [N] or [1, N]."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedMatMulSigmoidTiling::GetShapeAttrsInfo()
{
    auto ret = CheckDtypeAndFormat();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    const auto* x1 = context_->GetInputShape(0);
    const auto* x2 = context_->GetInputShape(1);
    const auto* y = context_->GetOutputShape(0);
    const auto* attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, x1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, x2);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, y);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const auto* transposeX1 = attrs->GetAttrPointer<bool>(0);
    const auto* transposeX2 = attrs->GetAttrPointer<bool>(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, transposeX1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, transposeX2);
    const auto& aShape = x1->GetStorageShape();
    const auto& bShape = x2->GetStorageShape();
    const auto& yShape = y->GetStorageShape();
    OP_CHECK_IF(aShape.GetDimNum() != MATRIX_DIM_NUM || bShape.GetDimNum() != MATRIX_DIM_NUM ||
                    yShape.GetDimNum() != MATRIX_DIM_NUM,
                OP_LOGE(context_, "x1, x2 and y must be two-dimensional."), return ge::GRAPH_FAILED);
    const int64_t m = aShape.GetDim(*transposeX1 ? 1 : 0);
    const int64_t k = aShape.GetDim(*transposeX1 ? 0 : 1);
    const int64_t n = bShape.GetDim(*transposeX2 ? 0 : 1);
    OP_CHECK_IF(m < 0 || n < 0 || k < 0 || m > MAX_DIM_SIZE || n > MAX_DIM_SIZE || k > MAX_DIM_SIZE ||
                    k != bShape.GetDim(*transposeX2 ? 1 : 0) || yShape.GetDim(0) != m || yShape.GetDim(1) != n,
                OP_LOGE(context_, "Invalid matrix dimensions or incompatible shapes."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(m != 0 && n != 0 && k == 0, OP_LOGE(context_, "K must be positive for a nonempty output."),
                return ge::GRAPH_FAILED);
    tilingData_.m = static_cast<uint32_t>(m);
    tilingData_.n = static_cast<uint32_t>(n);
    tilingData_.k = static_cast<uint32_t>(k);
    tilingData_.transposeX1 = *transposeX1;
    tilingData_.transposeX2 = *transposeX2;
    return CheckBiasShape();
}

ge::graphStatus FusedMatMulSigmoidTiling::DoOpTiling()
{
    if (tilingData_.m == 0 || tilingData_.n == 0) {
        tilingData_.usedCoreNum = 1;
        return ge::GRAPH_SUCCESS;
    }
    tilingData_.baseM = std::min<uint64_t>(BASE_SIZE, CeilDiv(tilingData_.m, ALIGN_SIZE) * ALIGN_SIZE);
    tilingData_.baseN = std::min<uint64_t>(BASE_SIZE, CeilDiv(tilingData_.n, ALIGN_SIZE) * ALIGN_SIZE);
    tilingData_.baseK = BASE_SIZE;
    tilingData_.kL1 = K_L1_SIZE;
    const uint64_t aL1Bytes = static_cast<uint64_t>(tilingData_.baseM) * tilingData_.kL1 * INPUT_BYTES;
    const uint64_t bL1Bytes = static_cast<uint64_t>(tilingData_.baseN) * tilingData_.kL1 * INPUT_BYTES;
    const uint64_t biasBytes = tilingData_.baseN * ACC_BYTES;
    const uint64_t l1SlotBytes = aL1Bytes + bL1Bytes + biasBytes;
    tilingData_.l1Stages = l1SlotBytes * QUADRUPLE_BUFFER <= compileInfo_.l1Size ? QUADRUPLE_BUFFER : DOUBLE_BUFFER;
    const uint64_t l0aBytes = static_cast<uint64_t>(tilingData_.baseM) * tilingData_.baseK * INPUT_BYTES *
                              DOUBLE_BUFFER;
    const uint64_t l0bBytes = static_cast<uint64_t>(tilingData_.baseN) * tilingData_.baseK * INPUT_BYTES *
                              DOUBLE_BUFFER;
    const uint64_t l0cBytes = static_cast<uint64_t>(tilingData_.baseM) * tilingData_.baseN * ACC_BYTES;
    tilingData_.l0cStages = l0cBytes * DOUBLE_BUFFER <= compileInfo_.l0cSize ? DOUBLE_BUFFER : 1;
    // Each AIV consumes half the rows and stages a 16-bit output after the FP32 accumulator.
    const uint64_t ubBytes = CeilDiv(tilingData_.baseM, CORE_RATIO) * tilingData_.baseN * (ACC_BYTES + INPUT_BYTES);
    OP_CHECK_IF(l1SlotBytes * tilingData_.l1Stages > compileInfo_.l1Size || l0aBytes > compileInfo_.l0aSize ||
                    l0bBytes > compileInfo_.l0bSize || l0cBytes > compileInfo_.l0cSize || ubBytes > compileInfo_.ubSize,
                OP_LOGE(context_, "Tiling buffers exceed the available on-chip memory."), return ge::GRAPH_FAILED);
    const uint64_t tileNum = CeilDiv(tilingData_.m, tilingData_.baseM) * CeilDiv(tilingData_.n, tilingData_.baseN);
    OP_CHECK_IF(tileNum > static_cast<uint64_t>(MAX_DIM_SIZE), OP_LOGE(context_, "Too many matrix tiles."),
                return ge::GRAPH_FAILED);
    tilingData_.usedCoreNum = static_cast<uint32_t>(std::min<uint64_t>(tileNum, compileInfo_.aicNum));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedMatMulSigmoidTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t FusedMatMulSigmoidTiling::GetTilingKey() const
{
    return FusedMatMulSigmoidTilingKey()
        .SetTrans(static_cast<bool>(tilingData_.transposeX1), static_cast<bool>(tilingData_.transposeX2))
        .GetTilingKey();
}

ge::graphStatus FusedMatMulSigmoidTiling::GetWorkspaceSize()
{
    workspaceSize_ = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedMatMulSigmoidTiling::PostTiling()
{
    auto* rawTilingData = context_->GetRawTilingData();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, rawTilingData);
    OP_CHECK_IF(
        memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(), &tilingData_, sizeof(tilingData_)) != EOK,
        OP_LOGE(context_, "Failed to save tiling data."), return ge::GRAPH_FAILED);
    rawTilingData->SetDataSize(sizeof(tilingData_));
    context_->SetBlockDim(tilingData_.usedCoreNum);
    auto* workspaceSizes = context_->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, workspaceSizes);
    workspaceSizes[0] = workspaceSize_;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
