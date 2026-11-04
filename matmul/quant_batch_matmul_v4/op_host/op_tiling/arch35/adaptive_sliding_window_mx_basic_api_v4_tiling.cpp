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
 * \file adaptive_sliding_window_mx_basic_api_v4_tiling.cpp
 * \brief
 */
#include "adaptive_sliding_window_mx_basic_api_v4_tiling.h"

#include <climits>

#include "../../../op_kernel/arch35/quant_batch_matmul_v4_tiling_key.h"
#include "error_util.h"
#include "log/log.h"
#include "matmul/common/op_host/op_tiling/weight_quant_batch_matmul_tiling_tool.h"

namespace optiling {
namespace {
constexpr size_t TRANSPOSE_X1_ATTR_INDEX = 2;
constexpr size_t TRANSPOSE_X2_ATTR_INDEX = 3;
constexpr size_t GROUP_SIZE_ATTR_INDEX = 4;
constexpr uint64_t GROUP_SIZE_MASK = 0xFFFFUL;
constexpr uint32_t GROUP_SIZE_N_SHIFT = 16;
constexpr uint32_t GROUP_SIZE_M_SHIFT = 32;
constexpr uint64_t MX_GROUP_SIZE = 32UL;
constexpr int64_t SCALE_K_UNIT = 64;
constexpr int64_t MX_SCALE_LAST_DIM = 2;
constexpr int64_t HIF4_SCALE_LAST_DIM = 1;
constexpr uint64_t INPUT_ALIGN_SIZE = 8UL;
constexpr int64_t NZ_N0 = 16;
constexpr int64_t NZ_K0 = 64;
constexpr size_t MATRIX_DIM_NUM = 2;

bool IsPositiveInt32(int64_t value) { return value > 0 && value <= INT32_MAX; }
} // namespace

ge::graphStatus AdaptiveSlidingWindowMXBasicAPITilingV4::GetShapeAttrsInfo()
{
    inputParams_.Reset();
    inputParams_.opName = GetDefaultOpName();
    OP_LOGE_IF(context_ == nullptr, ge::GRAPH_FAILED, inputParams_.opName, "Tiling context is null.");
    OP_LOGE_IF(context_->GetRawTilingData() == nullptr || context_->GetRawTilingData()->GetData() == nullptr,
               ge::GRAPH_FAILED, inputParams_.opName, "Raw tiling buffer is null.");
    compileInfo_ = {};
    compileInfoInit_ = false;
    aicoreParams_ = {};
    workspaceSize_ = 0UL;
    adaptiveWin_ = {};
    basicTiling_ = {};
    isAFullLoad_ = false;
    isBFullLoad_ = false;
    isABFullLoad_ = false;
    isBf16Mix_ = false;
    isUbQuant_ = false;
    enableUncache_ = false;
    AdaptiveSlidingWindowMXBasicAPITiling::ResetTilingData();
    return AdaptiveSlidingWindowTiling::GetShapeAttrsInfo();
}

bool AdaptiveSlidingWindowMXBasicAPITilingV4::SetPlatformInfoForTiling()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_LOGE_IF(platformInfo == nullptr, false, inputParams_.opName, "Platform info is null.");
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo_.npuArch = platform.GetCurNpuArch();
    compileInfo_.socVersion = platform.GetSocVersion();
    platformInfo->GetPlatformRes("version", "Soc_version", compileInfo_.socVersionStr);
    compileInfo_.aicNum = platform.GetCoreNumAic();
    compileInfo_.aivNum = platform.GetCoreNumAiv();
    compileInfo_.workspaceNum = platform.GetLibApiWorkSpaceSize();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo_.ubSize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfo_.l1Size);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, compileInfo_.l2Size);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfo_.l0aSize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfo_.l0bSize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfo_.l0cSize);
    std::string intrinsic;
    platformInfo->GetPlatformRes("AICoreintrinsicDtypeMap", "Intrinsic_fix_pipe_l0c2out", intrinsic);
    compileInfo_.supportL0c2Out = !intrinsic.empty();
    intrinsic.clear();
    platformInfo->GetPlatformRes("AICoreintrinsicDtypeMap", "Intrinsic_data_move_l12bt", intrinsic);
    compileInfo_.supportL12BtBf16 = intrinsic.find("bf16") != std::string::npos;
    intrinsic.clear();
    platformInfo->GetPlatformRes("AICoreintrinsicDtypeMap", "Intrinsic_mmad", intrinsic);
    compileInfo_.supportMmadS8S4 = intrinsic.find("s8s4") != std::string::npos;
    OP_LOGE_IF(compileInfo_.aicNum == 0 || compileInfo_.l1Size == 0 || compileInfo_.l2Size == 0 ||
                   compileInfo_.l0aSize == 0 || compileInfo_.l0bSize == 0 || compileInfo_.l0cSize == 0,
               false, inputParams_.opName, "MX requires nonzero AIC, L1, L2 and L0 resources.");
    aicoreParams_.aicNum = compileInfo_.aicNum;
    aicoreParams_.ubSize = compileInfo_.ubSize;
    aicoreParams_.l1Size = compileInfo_.l1Size;
    aicoreParams_.l0aSize = compileInfo_.l0aSize;
    aicoreParams_.l0bSize = compileInfo_.l0bSize;
    aicoreParams_.l0cSize = compileInfo_.l0cSize;
    aicoreParams_.blockDim = 0;
    inputParams_.libApiWorkSpaceSize = compileInfo_.workspaceNum;
    compileInfoInit_ = true;
    return true;
}

bool AdaptiveSlidingWindowMXBasicAPITilingV4::AnalyzeAttrs()
{
    auto attrs = context_->GetAttrs();
    OP_LOGE_IF(attrs == nullptr || attrs->GetAttrNum() <= GROUP_SIZE_ATTR_INDEX, false, inputParams_.opName,
               "MX requires dtype, transpose and group_size attributes.");
    auto dtype = attrs->GetAttrPointer<int64_t>(0);
    auto transposeX1 = attrs->GetAttrPointer<bool>(TRANSPOSE_X1_ATTR_INDEX);
    auto transposeX2 = attrs->GetAttrPointer<bool>(TRANSPOSE_X2_ATTR_INDEX);
    auto groupSize = attrs->GetAttrPointer<int64_t>(GROUP_SIZE_ATTR_INDEX);
    OP_LOGE_IF(dtype == nullptr || transposeX1 == nullptr || transposeX2 == nullptr || groupSize == nullptr, false,
               inputParams_.opName, "MX attributes are incomplete.");
    inputParams_.outDtype = *dtype;
    inputParams_.transA = *transposeX1;
    inputParams_.transB = *transposeX2;
    OP_LOGE_IF(inputParams_.transA || !inputParams_.transB, false, inputParams_.opName,
               "MX A8W4 requires transpose_x1=false and transpose_x2=true.");
    const bool isHif4 = context_->GetInputDesc(GetX2Idx())->GetDataType() == Ops::NN::DT_HIFLOAT4;
    if (isHif4) {
        OP_LOGE_IF(*groupSize != -1, false, inputParams_.opName, "HIF4 requires group_size=-1.");
    } else {
        const uint64_t packedGroupSize = static_cast<uint64_t>(*groupSize);
        const uint64_t groupSizeN = (packedGroupSize >> GROUP_SIZE_N_SHIFT) & GROUP_SIZE_MASK;
        const uint64_t groupSizeM = packedGroupSize >> GROUP_SIZE_M_SHIFT;
        OP_LOGE_IF(*groupSize < 0 || (packedGroupSize & GROUP_SIZE_MASK) != MX_GROUP_SIZE || groupSizeM > 1UL ||
                       groupSizeN > 1UL,
                   false, inputParams_.opName, "FP4 MX requires K group 32 and unit M/N groups.");
    }
    // This shared metadata describes A. B's HIF4 group of 64 is derived from its scale dtype.
    inputParams_.groupSize = MX_GROUP_SIZE;
    inputParams_.groupSizeM = 1UL;
    inputParams_.groupSizeN = 1UL;
    inputParams_.groupSizeK = MX_GROUP_SIZE;
    return true;
}

bool AdaptiveSlidingWindowMXBasicAPITilingV4::CheckDtype() const
{
    auto x1ScaleDesc = context_->GetOptionalInputDesc(GetPertokenIdx());
    auto biasDesc = context_->GetOptionalInputDesc(GetBiasIdx());
    const bool isFp4 = inputParams_.bDtype == ge::DT_FLOAT4_E2M1 && inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0;
    const bool isHif4 = inputParams_.bDtype == Ops::NN::DT_HIFLOAT4 &&
                        inputParams_.scaleDtype == Ops::NN::DT_HIFLOAT4_SCALE;
    OP_LOGE_IF(inputParams_.aDtype != ge::DT_FLOAT8_E4M3FN || x1ScaleDesc == nullptr ||
                   inputParams_.perTokenScaleDtype != ge::DT_FLOAT8_E8M0 || (!isFp4 && !isHif4),
               false, inputParams_.opName, "Unsupported MX A8W4 input or scale dtype combination.");
    OP_LOGE_IF(inputParams_.cDtype != ge::DT_FLOAT16 && inputParams_.cDtype != ge::DT_BF16, false, inputParams_.opName,
               "MX A8W4 output must be FLOAT16 or BF16.");
    OP_LOGE_IF(biasDesc != nullptr && inputParams_.biasDtype != inputParams_.cDtype, false, inputParams_.opName,
               "MX bias dtype must match the output dtype.");
    for (uint32_t index :
         {Y_SCALE_INDEX_V4, X1_OFFSET_INDEX_V4, X2_OFFSET_INDEX_V4, Y_OFFSET_INDEX_V4, X2_TABLE_INDEX_V4}) {
        OP_LOGE_IF(
            context_->GetOptionalInputDesc(index) != nullptr || context_->GetOptionalInputShape(index) != nullptr,
            false, inputParams_.opName, "MX A8W4 does not support optional input %u.", index);
    }
    return true;
}

bool AdaptiveSlidingWindowMXBasicAPITilingV4::AnalyzeInputs()
{
    const auto x1Shape = GetX1Shape(GetX1Idx());
    const auto x2Shape = GetX2Shape(GetX2Idx());
    const auto pertokenShape = GetPertokenShape(GetPertokenIdx());
    const auto biasShape = GetBiasShape(GetBiasIdx());
    const auto& yShape = context_->GetOutputShape(0)->GetStorageShape();
    OP_LOGE_IF(pertokenShape == nullptr || x1Shape.GetDimNum() != MATRIX_DIM_NUM ||
                   x2Shape.GetDimNum() != MATRIX_DIM_NUM || yShape.GetDimNum() != MATRIX_DIM_NUM ||
                   inputParams_.transA || !inputParams_.transB,
               false, inputParams_.opName, "MX A8W4 requires two-dimensional NT matrices and x1_scale.");
    OP_LOGE_IF(!IsPositiveInt32(x1Shape.GetDim(0)) || !IsPositiveInt32(x1Shape.GetDim(1)) ||
                   !IsPositiveInt32(x2Shape.GetDim(0)) || !IsPositiveInt32(x2Shape.GetDim(1)),
               false, inputParams_.opName, "Matrix dimensions must be in [1, INT32_MAX].");
    inputParams_.mSize = static_cast<uint64_t>(x1Shape.GetDim(0));
    inputParams_.kSize = static_cast<uint64_t>(x1Shape.GetDim(1));
    inputParams_.nSize = static_cast<uint64_t>(x2Shape.GetDim(0));
    OP_LOGE_IF(x2Shape.GetDim(1) != x1Shape.GetDim(1) || yShape.GetDim(0) != x1Shape.GetDim(0) ||
                   yShape.GetDim(1) != x2Shape.GetDim(0),
               false, inputParams_.opName, "MX matrix K dimensions or output [M,N] do not match.");
    inputParams_.isMxA8W4 = true;
    inputParams_.isMxPerGroup = inputParams_.perTokenScaleDtype == ge::DT_FLOAT8_E8M0 &&
                                inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0;
    inputParams_.isHif4PerGroup = false;
    inputParams_.isPertoken = false;
    inputParams_.hasBias = biasShape != nullptr;
    inputParams_.batchBias = inputParams_.hasBias ? GetBatchSize(biasShape->GetStorageShape()) : 1UL;
    inputParams_.batchA = 1UL;
    inputParams_.batchB = 1UL;
    inputParams_.batchC = 1UL;
    AnalyzeBatchInfo(x1Shape, x2Shape);
    return CheckMxShapes() && inputParams_.batchBias == 1UL && CheckOutputShapeAvailable();
}

bool AdaptiveSlidingWindowMXBasicAPITilingV4::CheckMxShapes() const
{
    const auto x1Scale = context_->GetOptionalInputShape(GetPertokenIdx());
    const auto x2Scale = context_->GetOptionalInputShape(GetScaleIdx());
    OP_LOGE_IF(x1Scale == nullptr || x2Scale == nullptr, false, inputParams_.opName,
               "Both MX scale shapes are required.");
    for (uint32_t index : {GetX1Idx(), GetPertokenIdx(), GetScaleIdx()}) {
        const auto desc = index == GetX1Idx() ? context_->GetInputDesc(index) : context_->GetOptionalInputDesc(index);
        OP_LOGE_IF(desc == nullptr || ge::GetPrimaryFormat(desc->GetStorageFormat()) != ge::FORMAT_ND, false,
                   inputParams_.opName, "A and both scales must use ND storage.");
    }
    OP_LOGE_IF(inputParams_.bFormat != ge::FORMAT_FRACTAL_NZ ||
                   ge::GetPrimaryFormat(context_->GetOutputDesc(0)->GetStorageFormat()) != ge::FORMAT_ND,
               false, inputParams_.opName, "MX A8W4 requires B FRACTAL_NZ and output ND.");
    OP_LOGE_IF(inputParams_.kSize % INPUT_ALIGN_SIZE != 0 || inputParams_.nSize % INPUT_ALIGN_SIZE != 0, false,
               inputParams_.opName, "MX A8W4 requires K and N to be multiples of 8.");
    const auto x1 = context_->GetInputShape(GetX1Idx());
    const auto x2 = context_->GetInputShape(GetX2Idx());
    const auto y = context_->GetOutputShape(0);
    const int64_t m = static_cast<int64_t>(inputParams_.mSize);
    const int64_t n = static_cast<int64_t>(inputParams_.nSize);
    const int64_t k = static_cast<int64_t>(inputParams_.kSize);
    const int64_t scaleKGroupCount = ops::CeilDiv(k, SCALE_K_UNIT);
    const int64_t bScaleLastDim = inputParams_.bDtype == Ops::NN::DT_HIFLOAT4 ? HIF4_SCALE_LAST_DIM : MX_SCALE_LAST_DIM;
    const gert::Shape bStorageShape({ops::CeilDiv(k, NZ_K0), ops::CeilDiv(n, NZ_N0), NZ_N0, NZ_K0});
    const gert::Shape aScaleShape({m, scaleKGroupCount, MX_SCALE_LAST_DIM});
    const gert::Shape bScaleShape({n, scaleKGroupCount, bScaleLastDim});
    OP_LOGE_IF(x1->GetOriginShape() != x1->GetStorageShape() || x2->GetStorageShape() != bStorageShape ||
                   y->GetOriginShape() != y->GetStorageShape() || x1Scale->GetOriginShape() != aScaleShape ||
                   x1Scale->GetStorageShape() != aScaleShape || x2Scale->GetOriginShape() != bScaleShape ||
                   x2Scale->GetStorageShape() != bScaleShape,
               false, inputParams_.opName, "MX origin/storage matrix or scale shapes are invalid.");
    if (inputParams_.hasBias) {
        const auto bias = context_->GetOptionalInputShape(GetBiasIdx());
        const auto biasDesc = context_->GetOptionalInputDesc(GetBiasIdx());
        const gert::Shape biasShape({1, n});
        OP_LOGE_IF(biasDesc == nullptr || ge::GetPrimaryFormat(biasDesc->GetStorageFormat()) != ge::FORMAT_ND ||
                       bias->GetOriginShape() != biasShape || bias->GetStorageShape() != biasShape,
                   false, inputParams_.opName, "MX bias must use ND shape [1,N].");
    }
    return true;
}

bool AdaptiveSlidingWindowMXBasicAPITilingV4::IsCapable() { return IsWithoutBatchTilingData(); }

bool AdaptiveSlidingWindowMXBasicAPITilingV4::IsWithoutBatchTilingData() const
{
    return isNpuArch92(compileInfo_.npuArch) && IsTensorApiEnabled() && inputParams_.isMxA8W4 &&
           inputParams_.batchC == 1UL && inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ;
}

uint64_t AdaptiveSlidingWindowMXBasicAPITilingV4::GetApiLevel(NpuArch npuArch) const
{
    return isNpuArch92(npuArch) && IsWithoutBatchTilingData() ? static_cast<uint64_t>(QMMApiLevel::BLAZE_LEVEL) :
                                                                static_cast<uint64_t>(QMMApiLevel::BASIC_LEVEL);
}

uint64_t AdaptiveSlidingWindowMXBasicAPITilingV4::GetKernelType() const
{
    return isAFullLoad_ ? static_cast<uint64_t>(QMMKernelType::NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI) :
                          static_cast<uint64_t>(QMMKernelType::NO_VEC_EPILOGUE_WITH_MMAPI);
}

uint64_t AdaptiveSlidingWindowMXBasicAPITilingV4::GetTilingKey() const
{
    const uint64_t kernelType = isAFullLoad_ ? QBMMV4_MX_BLAZE_A_FULL_LOAD : QBMMV4_MX_BLAZE;
    return GET_TPL_TILING_KEY(QBMMV4_B_TRANS, QBMMV4_MX, QBMMV4_OPTION_ATTR_NONE, QBMMV4_IS_WEIGHT_NZ, kernelType);
}
} // namespace optiling
