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

#include <algorithm>
#include <climits>

#include "../../../../quant_batch_matmul_v3/op_host/op_tiling/arch35/base_block_calculator.h"
#include "../../../../quant_batch_matmul_v3/op_host/op_tiling/arch35/l1_tiling_data_calculator.h"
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
    ResetTilingData();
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

bool AdaptiveSlidingWindowMXBasicAPITilingV4::IsCapable() { return true; }

uint64_t AdaptiveSlidingWindowMXBasicAPITilingV4::GetTilingKey() const
{
    const uint64_t kernelType = isAFullLoad_ ? QBMMV4_MX_BLAZE_A_FULL_LOAD : QBMMV4_MX_BLAZE;
    return GET_TPL_TILING_KEY(QBMMV4_B_TRANS, QBMMV4_MX, QBMMV4_OPTION_ATTR_NONE, QBMMV4_IS_WEIGHT_NZ, kernelType);
}

void AdaptiveSlidingWindowMXBasicAPITilingV4::ResetTilingData()
{
    AdaptiveSlidingWindowTiling::ResetTilingData();
    mxTilingData_ = {};
    withoutBatchTilingData_ = {};
    tilingDataSize_ = sizeof(withoutBatchTilingData_);
}

const void* AdaptiveSlidingWindowMXBasicAPITilingV4::GetTilingData() const { return &withoutBatchTilingData_; }

bool AdaptiveSlidingWindowMXBasicAPITilingV4::CalcBasicBlock()
{
    BaseBlockCalculator calculator(inputParams_, compileInfo_, GetBatchCoreCnt(), context_->GetPlatformInfo());
    if (!calculator.Compute(BaseBlockMode::LOAD_BALANCE)) {
        return false;
    }
    const auto& baseBlockRes = calculator.GetOutput();
    adaptiveWin_.baseM = baseBlockRes.baseM;
    adaptiveWin_.baseN = baseBlockRes.baseN;
    adaptiveWin_.baseK = baseBlockRes.baseK;
    adaptiveWin_.useTailWinLogic = baseBlockRes.useTailWinLogic;
    return true;
}

void AdaptiveSlidingWindowMXBasicAPITilingV4::UpdateAFullLoadStatus()
{
    if (adaptiveWin_.mBlockCnt == 0UL) {
        isAFullLoad_ = false;
        return;
    }
    const uint64_t singleCoreASize = GetSizeWithDataType(adaptiveWin_.baseM * inputParams_.kSize, inputParams_.aDtype);
    const uint64_t windowLen = GetAswWindowLen(compileInfo_.npuArch, aicoreParams_.aicNum);
    isAFullLoad_ = singleCoreASize <= aicoreParams_.l1Size / qmmv3_tiling_const::AFULLLOAD_SINGLE_CORE_A_SCALER &&
                   adaptiveWin_.mBlockCnt < windowLen && aicoreParams_.aicNum % adaptiveWin_.mBlockCnt == 0UL &&
                   adaptiveWin_.totalBlockCnt > aicoreParams_.aicNum && inputParams_.batchC == 1UL;
}

void AdaptiveSlidingWindowMXBasicAPITilingV4::AnalyseFullLoadInfo()
{
    isABFullLoad_ = false;
    isBFullLoad_ = false;
    UpdateAFullLoadStatus();
}

void AdaptiveSlidingWindowMXBasicAPITilingV4::CalcTailRoundBasicBlockSplit()
{
    if (!adaptiveWin_.useTailWinLogic) {
        return;
    }
    if (isAFullLoad_) {
        CalcTailBasicBlockAfullLoad();
    } else {
        CalcTailBasicBlock();
    }
}

bool AdaptiveSlidingWindowMXBasicAPITilingV4::CalL1Tiling()
{
    basicTiling_.usedCoreNum = CalUsedCoreNum();
    OP_LOGD(inputParams_.opName, "CoreNum: %u", basicTiling_.usedCoreNum);
    basicTiling_.baseM = adaptiveWin_.baseM;
    basicTiling_.baseN = adaptiveWin_.baseN;
    basicTiling_.baseK = adaptiveWin_.baseK;
    basicTiling_.stepM = 1U;
    basicTiling_.stepN = 1U;
    basicTiling_.singleCoreM = std::min(inputParams_.mSize, static_cast<uint64_t>(basicTiling_.baseM));
    basicTiling_.singleCoreN = std::min(inputParams_.nSize, static_cast<uint64_t>(basicTiling_.baseN));
    basicTiling_.singleCoreK = inputParams_.kSize;

    basicTiling_.iterateOrder = 0U;
    basicTiling_.dbL0c = basicTiling_.baseM * basicTiling_.baseN * qmmv3_tiling_const::DATA_SIZE_L0C *
                                         qmmv3_tiling_const::DOUBLE_BUFFER_NUM <=
                                     aicoreParams_.l0cSize &&
                                 CheckBiasAndScale(basicTiling_.baseN, qmmv3_tiling_const::DOUBLE_BUFFER_NUM) ?
                             qmmv3_tiling_const::DOUBLE_BUFFER_NUM :
                             1U;

    L1TilingMode mode = isAFullLoad_ ? L1TilingMode::A_L1_FULL_LOAD : L1TilingMode::DEFAULT;
    L1TilingDataCalculator l1Calculator(inputParams_, compileInfo_, basicTiling_.baseM, basicTiling_.baseN,
                                        basicTiling_.baseK);
    if (!l1Calculator.Compute(mode)) {
        return false;
    }
    const L1TilingData& l1TilingData = l1Calculator.GetOutput();
    basicTiling_.depthA1 = static_cast<uint32_t>(l1TilingData.depthKa_);
    basicTiling_.depthB1 = static_cast<uint32_t>(l1TilingData.depthKb_);
    basicTiling_.stepKa = static_cast<uint32_t>(l1TilingData.stepKa_);
    basicTiling_.stepKb = static_cast<uint32_t>(l1TilingData.stepKb_);
    basicTiling_.scaleFactorA = static_cast<uint32_t>(l1TilingData.scaleFactorA_);
    basicTiling_.scaleFactorB = static_cast<uint32_t>(l1TilingData.scaleFactorB_);
    return true;
}

uint64_t AdaptiveSlidingWindowMXBasicAPITilingV4::DeriveScaleKL1(uint32_t scaleFactorA, uint64_t stepKa,
                                                                 uint32_t scaleFactorB, uint64_t stepKb,
                                                                 uint64_t baseK) const
{
    return std::min(static_cast<uint64_t>(scaleFactorA) * stepKa * baseK,
                    static_cast<uint64_t>(scaleFactorB) * stepKb * baseK);
}

uint64_t AdaptiveSlidingWindowMXBasicAPITilingV4::CalcMxFullKLoadSize(uint64_t outerSize, ge::DataType dataDtype,
                                                                      ge::DataType scaleDtype) const
{
    const uint64_t kAligned = ops::CeilAlign(inputParams_.kSize, qmmv3_tiling_const::MXFP_DIVISOR_SIZE);
    const uint64_t scaleK = GetScaleBaseK(scaleDtype, inputParams_.kSize);
    return GetSizeWithDataType(outerSize * kAligned, dataDtype) + GetSizeWithDataType(outerSize * scaleK, scaleDtype);
}

uint64_t AdaptiveSlidingWindowMXBasicAPITilingV4::CalcUsedL1Size(const MxL1EstimateParams& params,
                                                                 uint32_t l1BufferNum) const
{
    uint64_t usedL1Size = GetSizeWithDataType(params.baseN * params.kL1, inputParams_.bDtype) * l1BufferNum;
    // B-side scale follows the scaleKL1 window and is double-buffered separately from B data.
    usedL1Size += GetSizeWithDataType(
                      params.baseN * ops::CeilDiv(params.scaleKL1, GetScaleGroupSize(inputParams_.scaleDtype)),
                      inputParams_.scaleDtype) *
                  qmmv3_tiling_const::L1_TWO_BUFFER;
    if (inputParams_.hasBias) {
        usedL1Size += GetSizeWithDataType(params.baseN, inputParams_.biasDtype) * qmmv3_tiling_const::L1_TWO_BUFFER;
    }
    if (params.isAFullLoad) {
        usedL1Size += CalcMxFullKLoadSize(params.baseM, inputParams_.aDtype, inputParams_.perTokenScaleDtype);
    } else {
        usedL1Size += GetSizeWithDataType(params.baseM * params.kL1, inputParams_.aDtype) * l1BufferNum;
        usedL1Size += GetSizeWithDataType(
                          params.baseM *
                              ops::CeilDiv(params.scaleKL1, GetScaleGroupSize(inputParams_.perTokenScaleDtype)),
                          inputParams_.perTokenScaleDtype) *
                      qmmv3_tiling_const::L1_TWO_BUFFER;
    }
    return usedL1Size;
}

void AdaptiveSlidingWindowMXBasicAPITilingV4::CalculateNBufferNum()
{
    const uint32_t stepK = std::min(basicTiling_.stepKa, basicTiling_.stepKb);
    const uint64_t currentKL1 = static_cast<uint64_t>(stepK) * mxTilingData_.matmulTiling.baseK;
    const MxL1EstimateParams params = {currentKL1, mxTilingData_.matmulTiling.scaleKL1,
                                       mxTilingData_.matmulTiling.baseM, mxTilingData_.matmulTiling.baseN,
                                       isAFullLoad_};
    const uint64_t usedL1Size = CalcUsedL1Size(params, qmmv3_tiling_const::L1_FOUR_BUFFER);
    mxTilingData_.matmulTiling.kAL1 = static_cast<uint32_t>(currentKL1);
    mxTilingData_.matmulTiling.kBL1 = mxTilingData_.matmulTiling.kAL1;
    mxTilingData_.matmulTiling.nBufferNum = static_cast<uint8_t>(
        usedL1Size < aicoreParams_.l1Size ? qmmv3_tiling_const::L1_FOUR_BUFFER : qmmv3_tiling_const::L1_TWO_BUFFER);
}

void AdaptiveSlidingWindowMXBasicAPITilingV4::SetWithoutBatchTilingData()
{
    withoutBatchTilingData_.m = static_cast<uint32_t>(inputParams_.mSize);
    withoutBatchTilingData_.n = static_cast<uint32_t>(inputParams_.nSize);
    withoutBatchTilingData_.k = static_cast<uint32_t>(inputParams_.kSize);
    withoutBatchTilingData_.scaleKL1 = mxTilingData_.matmulTiling.scaleKL1;
    withoutBatchTilingData_.baseM = static_cast<uint16_t>(basicTiling_.baseM);
    withoutBatchTilingData_.baseN = static_cast<uint16_t>(basicTiling_.baseN);
    withoutBatchTilingData_.baseK = static_cast<uint16_t>(basicTiling_.baseK);
    withoutBatchTilingData_.kAL1 = mxTilingData_.matmulTiling.kAL1;
    withoutBatchTilingData_.kBL1 = mxTilingData_.matmulTiling.kBL1;
    withoutBatchTilingData_.groupSizeM = static_cast<uint16_t>(inputParams_.groupSizeM);
    withoutBatchTilingData_.groupSizeN = static_cast<uint16_t>(inputParams_.groupSizeN);
    withoutBatchTilingData_.groupSizeK = static_cast<uint16_t>(inputParams_.groupSizeK);
    withoutBatchTilingData_.mTailTile = static_cast<uint16_t>(adaptiveWin_.mTailTile);
    withoutBatchTilingData_.nTailTile = static_cast<uint16_t>(adaptiveWin_.nTailTile);
    withoutBatchTilingData_.mBaseTailSplitCnt = static_cast<uint16_t>(adaptiveWin_.mBaseTailSplitCnt);
    withoutBatchTilingData_.nBaseTailSplitCnt = static_cast<uint16_t>(adaptiveWin_.nBaseTailSplitCnt);
    withoutBatchTilingData_.mTailMain = static_cast<uint16_t>(adaptiveWin_.mTailMain);
    withoutBatchTilingData_.nTailMain = static_cast<uint16_t>(adaptiveWin_.nTailMain);
    withoutBatchTilingData_.x1QuantMode = static_cast<uint8_t>(GetPergroupQuantMode(inputParams_.perTokenScaleDtype));
    withoutBatchTilingData_.x2QuantMode = static_cast<uint8_t>(GetPergroupQuantMode(inputParams_.scaleDtype));
    withoutBatchTilingData_.isBias = mxTilingData_.matmulTiling.isBias;
    withoutBatchTilingData_.biasDtype = static_cast<uint8_t>(inputParams_.biasDtype);
    withoutBatchTilingData_.nBufferNum = mxTilingData_.matmulTiling.nBufferNum;
    withoutBatchTilingData_.dbL0C = mxTilingData_.matmulTiling.dbL0C;
    withoutBatchTilingData_.weightMustHitL2 = mxTilingData_.matmulTiling.weightMustHitL2;
    withoutBatchTilingData_.windowLen = mxTilingData_.adaptiveSlidingWin.windowLen;
}

void AdaptiveSlidingWindowMXBasicAPITilingV4::SetTilingData()
{
    tilingDataSize_ = sizeof(withoutBatchTilingData_);
    QuantBatchMatMulV3TilingUtil::SetCommonTilingData(inputParams_, mxTilingData_);
    mxTilingData_.matmulTiling.weightMustHitL2 = static_cast<uint8_t>(
        IsWeightMustHitL2(inputParams_, basicTiling_.baseM));
    mxTilingData_.params.x1QuantMode = static_cast<uint32_t>(GetPergroupQuantMode(inputParams_.perTokenScaleDtype));
    mxTilingData_.params.x2QuantMode = static_cast<uint32_t>(GetPergroupQuantMode(inputParams_.scaleDtype));
    mxTilingData_.adaptiveSlidingWin.mTailTile = adaptiveWin_.mTailTile;
    mxTilingData_.adaptiveSlidingWin.nTailTile = adaptiveWin_.nTailTile;
    mxTilingData_.adaptiveSlidingWin.mBaseTailSplitCnt = static_cast<uint32_t>(adaptiveWin_.mBaseTailSplitCnt);
    mxTilingData_.adaptiveSlidingWin.nBaseTailSplitCnt = static_cast<uint32_t>(adaptiveWin_.nBaseTailSplitCnt);
    mxTilingData_.adaptiveSlidingWin.mTailMain = static_cast<uint32_t>(adaptiveWin_.mTailMain);
    mxTilingData_.adaptiveSlidingWin.nTailMain = static_cast<uint32_t>(adaptiveWin_.nTailMain);
    mxTilingData_.adaptiveSlidingWin.windowLen = static_cast<uint32_t>(
        GetAswWindowLen(compileInfo_.npuArch, aicoreParams_.aicNum));
    SetWithoutBatchTilingData();
}

ge::graphStatus AdaptiveSlidingWindowMXBasicAPITilingV4::DoLibApiTiling()
{
    mxTilingData_.matmulTiling.m = inputParams_.mSize;
    mxTilingData_.matmulTiling.n = inputParams_.nSize;
    mxTilingData_.matmulTiling.k = inputParams_.kSize;
    mxTilingData_.matmulTiling.baseM = basicTiling_.baseM;
    mxTilingData_.matmulTiling.baseN = basicTiling_.baseN;
    mxTilingData_.matmulTiling.baseK = basicTiling_.baseK;
    mxTilingData_.matmulTiling.isBias = inputParams_.hasBias ? 1UL : 0UL;
    mxTilingData_.matmulTiling.dbL0C = static_cast<uint8_t>(basicTiling_.dbL0c);
    mxTilingData_.matmulTiling.scaleKL1 = static_cast<uint32_t>(
        DeriveScaleKL1(basicTiling_.scaleFactorA, basicTiling_.stepKa, basicTiling_.scaleFactorB, basicTiling_.stepKb,
                       basicTiling_.baseK));
    CalculateNBufferNum();
    SetWithoutBatchTilingData();
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
