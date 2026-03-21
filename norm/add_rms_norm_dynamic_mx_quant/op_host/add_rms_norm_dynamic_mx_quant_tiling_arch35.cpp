/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_rms_norm_dynamic_mx_quant_tiling_arch35.cpp
 * \brief R-full-load tiling for AddRmsNormDynamicMxQuant (tail-axis MX quantization)
 */

#include "add_rms_norm_dynamic_mx_quant_tiling.h"
#include "norm/norm_common/op_host/norm_tiling_check_common.h"

namespace optiling {
using namespace NormCheck;

// Input indices
constexpr uint64_t X1_INDEX = 0;
constexpr uint64_t X2_INDEX = 1;
constexpr uint64_t GAMMA_INDEX = 2;
constexpr uint64_t BETA_INDEX = 3;

constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t DIGIT_FOUR = 4;

// Output indices
constexpr uint64_t Y_INDEX = 0;
constexpr uint64_t X_INDEX = 1;
constexpr uint64_t MXSCALE_INDEX = 2;
constexpr uint64_t RSTD_INDEX = 3;

// Attribute indices
constexpr uint64_t EPS_ATTR_INDEX = 0;
constexpr uint64_t QUANT_ALG_ATTR_INDEX = 1;
constexpr uint64_t ROUND_MODE_ATTR_INDEX = 2;
constexpr uint64_t DST_TYPE_ATTR_INDEX = 3;
constexpr uint64_t OUTPUT_RSTD_ATTR_INDEX = 4;

// Constants
constexpr uint32_t ULONG_BIT_LEN = 64;
constexpr uint32_t MAX_DIM_CNT = 8;
constexpr uint32_t MX_BLOCK_SIZE_32 = 32;
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t FP32_SIZE = 4;
constexpr uint32_t FP8_SIZE = 1;
constexpr uint32_t B16_SIZE = 2;
constexpr uint32_t NUM_TWO = 2;
constexpr uint32_t B32_BLOCK_NUM = 8;
constexpr uint64_t ALIGN_FACTOR_512 = 512;
constexpr uint64_t COL_ALIGN_NUM = 64;
constexpr uint32_t UB_RESERVE_FOR_RSTD_ALIGN = 1024;
constexpr uint32_t UB_RESERVE_FOR_OUTPUT_Y_ALIGN = 768;

// Tiling key encoding
constexpr uint64_t DTYPE_KEY_FP16 = 1;
constexpr uint64_t DTYPE_KEY_BF16 = 2;
constexpr uint64_t OUT_KEY_E2M1 = 0;
constexpr uint64_t OUT_KEY_E1M2 = 1;
constexpr uint64_t OUT_KEY_E4M3FN = 2;
constexpr uint64_t OUT_KEY_E5M2 = 3;

// DstType enum values
constexpr int64_t DST_TYPE_E5M2 = 35;
constexpr int64_t DST_TYPE_E4M3FN = 36;
constexpr int64_t DST_TYPE_E2M1 = 40;
constexpr int64_t DST_TYPE_E1M2 = 41;

constexpr int64_t WORKSPACE_ALIGN_SIZE = 512;

// DynamicMxQuant dtype sets for validation
const std::set<ge::DataType> Y_SUPPORT_DTYPE_FP4_SET = {ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2};
const std::set<ge::DataType> Y_SUPPORT_DTYPE_FP8_SET = {ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2};

MxRoundMode AddRmsNormDynamicMxQuantTiling::ParseRoundMode(const std::string& roundMode)
{
    if (roundMode == "rint") {
        return MxRoundMode::RINT;
    } else if (roundMode == "round") {
        return MxRoundMode::ROUND;
    } else if (roundMode == "floor") {
        return MxRoundMode::FLOOR;
    }
    return MxRoundMode::UNDEFINED;
}

uint64_t AddRmsNormDynamicMxQuantTiling::GetYBufPerRow(uint64_t numCol, int64_t dstType)
{
    if (dstType == DST_TYPE_E5M2 || dstType == DST_TYPE_E4M3FN) {
        // FP8: 1 byte per element, 32-byte aligned
        return Ops::Base::CeilAlign(numCol, static_cast<uint64_t>(MX_BLOCK_SIZE_32));
    } else {
        // FP4: 2 elements per byte (packed), 32-byte aligned
        return Ops::Base::CeilAlign(Ops::Base::CeilDiv(numCol, static_cast<uint64_t>(NUM_TWO)),
                                    static_cast<uint64_t>(MX_BLOCK_SIZE_32));
    }
}

bool AddRmsNormDynamicMxQuantTiling::CheckShapeNull()
{
    OP_LOGD(nodeName.c_str(), "Enter CheckShapeNull.");
    const gert::StorageShape* x1Shape = context_->GetInputShape(X1_INDEX);
    const gert::StorageShape* x2Shape = context_->GetInputShape(X2_INDEX);
    const gert::StorageShape* gammaShape = context_->GetInputShape(GAMMA_INDEX);

    OP_CHECK_IF(
        (nullptr == x1Shape) || (nullptr == x2Shape) || (nullptr == gammaShape), , return false);
    return true;
}

bool AddRmsNormDynamicMxQuantTiling::CheckOptionalInput()
{
    OP_LOGD(nodeName.c_str(), "Enter CheckOptionalInput.");
    const gert::StorageShape* betaShape = context_->GetOptionalInputShape(BETA_INDEX);
    betaFlag_ = 0;
    if (betaShape != nullptr) {
        int64_t betaShapeSize = betaShape->GetOriginShape().GetShapeSize();
        if (betaShapeSize > 0) {
            betaFlag_ = 1;
        }
    }

    return true;
}

bool AddRmsNormDynamicMxQuantTiling::CheckInputShapeDim()
{
    OP_LOGD(nodeName.c_str(), "Enter CheckInputShapeDim.");
    const gert::StorageShape* x1Shape = context_->GetInputShape(X1_INDEX);
    const gert::StorageShape* x2Shape = context_->GetInputShape(X2_INDEX);

    size_t x1DimNum = x1Shape->GetStorageShape().GetDimNum();
    size_t x2DimNum = x2Shape->GetStorageShape().GetDimNum();
    OP_CHECK_IF(
        (x1DimNum > MAX_DIM_CNT) || (x2DimNum > MAX_DIM_CNT),
        OP_LOGE(nodeName.c_str(), "Input x1/x2 dim should not bigger than %u.", MAX_DIM_CNT), return false);
    OP_CHECK_IF(!CheckDimBiggerZero(x1Shape, x1DimNum, nodeName, "x1"), , return false);
    OP_CHECK_IF(!CheckDimBiggerZero(x2Shape, x2DimNum, nodeName, "x2"), ,return false);
    return true;
}

bool AddRmsNormDynamicMxQuantTiling::CheckInputShapeValue()
{
    OP_LOGD(nodeName.c_str(), "Enter CheckInputShapeValue.");
    const gert::StorageShape* x1Shape = context_->GetInputShape(X1_INDEX);
    const gert::StorageShape* x2Shape = context_->GetInputShape(X2_INDEX);
    const gert::StorageShape* gammaShape = context_->GetInputShape(GAMMA_INDEX);

    // x1 and x2 shapes must be equal
    if (!NormCheck::CheckShapeSame(x1Shape, x2Shape, nodeName, "x1", "x2")) {
        return false;
    }

    // gamma should match last dims of x
    if ((1 == gammaShape->GetStorageShape().GetDimNum()) &&
        !NormCheck::CheckShapeBC(x1Shape, gammaShape, nodeName, "x1", "gamma", true)) {
        return false;
    }

    // If beta exists, it should match gamma shape
    if (betaFlag_) {
        const gert::StorageShape* betaShape = context_->GetOptionalInputShape(BETA_INDEX);
        if (!NormCheck::CheckShapeSame(gammaShape, betaShape, nodeName, "gamma", "beta")) {
            return false;
        }
    }
    return true;
}

bool AddRmsNormDynamicMxQuantTiling::CheckInputDtype()
{
    OP_LOGD(nodeName.c_str(), "Enter CheckInputDtype.");
    std::vector<ge::DataType> supportedXDtypes = {ge::DT_FLOAT16, ge::DT_BF16};
    std::vector<ge::DataType> supportedGammaDtypes = {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT};

    ge::DataType x1Dtype = context_->GetInputTensor(X1_INDEX)->GetDataType();
    ge::DataType x2Dtype = context_->GetInputTensor(X2_INDEX)->GetDataType();
    ge::DataType gammaDtype = context_->GetInputTensor(GAMMA_INDEX)->GetDataType();

    // x1 and x2 must have same dtype
    if (x1Dtype != x2Dtype) {
        OP_LOGE(nodeName.c_str(), "Input x1/x2 dtype should be equal.");
        return false;
    }
    // x dtype must be FP16 or BF16
    bool xValid = false;
    for (const auto& dt : supportedXDtypes) {
        if (x1Dtype == dt) {
            xValid = true;
            break;
        }
    }
    if (!xValid) {
        OP_LOGE(nodeName.c_str(), "Input x1/x2 dtype should be float16 or bfloat16.");
        return false;
    }
    // gamma must be FP16/BF16/FP32
    bool gammaValid = false;
    for (const auto& dt : supportedGammaDtypes) {
        if (gammaDtype == dt) {
            gammaValid = true;
            break;
        }
    }
    if (!gammaValid) {
        OP_LOGE(nodeName.c_str(), "Input gamma dtype should be float16, bfloat16 or float32.");
        return false;
    }

    xDtype_ = x1Dtype;
    gammaDtype_ = gammaDtype;
    xDtypeSize_ = ge::GetSizeByDataType(x1Dtype);
    gammaDtypeSize_ = ge::GetSizeByDataType(gammaDtype);
    gammaIsFp32_ = (gammaDtype == ge::DT_FLOAT);
    return true;
}

bool AddRmsNormDynamicMxQuantTiling::CheckOutputDtype()
{
    OP_LOGD(nodeName.c_str(), "Enter CheckOutputDtype.");
    std::vector<ge::DataType> supportedYDtypes = {
        ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2,
        ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2
    };

    ge::DataType yDtype = context_->GetOutputDesc(Y_INDEX)->GetDataType();
    bool yValid = false;
    for (const auto& dt : supportedYDtypes) {
        if (yDtype == dt) {
            yValid = true;
            break;
        }
    }
    if (!yValid) {
        OP_LOGE(nodeName.c_str(), "Output y dtype should be FP4_E2M1/E1M2 or FP8_E4M3FN/E5M2.");
        return false;
    }

    yDtype_ = yDtype;
    dstType_ = static_cast<int64_t>(yDtype);
    return true;
}

bool AddRmsNormDynamicMxQuantTiling::CheckMxQuantParams()
{
    OP_LOGD(nodeName.c_str(), "Enter CheckMxQuantParams.");
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    // 1. round_mode校验：必须为 rint/floor/round 之一
    const char* roundModeStr = attrs->GetAttrPointer<char>(ROUND_MODE_ATTR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, roundModeStr);
    std::string rmStr(roundModeStr);
    MxRoundMode rm = ParseRoundMode(rmStr);

    OP_CHECK_IF(
        (rm == MxRoundMode::UNDEFINED),
        OP_LOGE(nodeName.c_str(),
                "invalid round_mode:%s; round_mode should be one of {rint, floor, round}", roundModeStr),
        return false);

    // FP8输出类型仅支持rint
    OP_CHECK_IF(
        (Y_SUPPORT_DTYPE_FP8_SET.count(yDtype_) != 0 && rm != MxRoundMode::RINT),
        OP_LOGE(nodeName.c_str(),
                "When output y's data type is FLOAT8_E4M3FN/FLOAT8_E5M2, round_mode:[%s] only support rint, "
                "please check.",
                roundModeStr),
        return false);

    // 2. dst_type校验：必须与y的dtype对应
    const int64_t* dstTypePtr = attrs->GetAttrPointer<int64_t>(DST_TYPE_ATTR_INDEX);
    if (dstTypePtr != nullptr) {
        int64_t dstType = *dstTypePtr;
        if ((yDtype_ == ge::DT_FLOAT4_E2M1 && dstType != DST_TYPE_E2M1) ||
            (yDtype_ == ge::DT_FLOAT4_E1M2 && dstType != DST_TYPE_E1M2) ||
            (yDtype_ == ge::DT_FLOAT8_E4M3FN && dstType != DST_TYPE_E4M3FN) ||
            (yDtype_ == ge::DT_FLOAT8_E5M2 && dstType != DST_TYPE_E5M2)) {
            OP_LOGE(nodeName.c_str(),
                    "y's data type and dst_type is not corresponded. "
                    "FLOAT4_E2M1/FLOAT4_E1M2/FLOAT8_E4M3FN/FLOAT8_E5M2 correspond to dst_type: 40/41/36/35.");
            return false;
        }
    }

    // 3. quant_alg校验：必须为0或1，FP4仅支持0
    const int64_t* quantAlgPtr = attrs->GetAttrPointer<int64_t>(QUANT_ALG_ATTR_INDEX);
    if (quantAlgPtr != nullptr) {
        int64_t quantAlg = *quantAlgPtr;
        if (quantAlg < 0 || quantAlg > 1) {
            OP_LOGE(nodeName.c_str(), "The quant_alg[%ld] should be 0 or 1.", quantAlg);
            return false;
        }
        if (quantAlg == 1 && Y_SUPPORT_DTYPE_FP4_SET.count(yDtype_) != 0) {
            OP_LOGE(nodeName.c_str(),
                    "When y's data type is FLOAT4_E2M1/FLOAT4_E1M2, quant_alg must be set to 0.");
            return false;
        }
    }

    // 4. FP4输出时，x的最后一维必须为偶数
    if (Y_SUPPORT_DTYPE_FP4_SET.count(yDtype_) != 0) {
        const gert::Shape x1Shape = context_->GetInputShape(X1_INDEX)->GetStorageShape();
        size_t lastDim = x1Shape.GetDimNum() - 1;
        if (x1Shape.GetDim(lastDim) % NUM_TWO != 0) {
            OP_LOGE(nodeName.c_str(),
                    "When output y's data type is FLOAT4_E2M1/FLOAT4_E1M2, "
                    "the last axis of x should be even, but got %ld.",
                    x1Shape.GetDim(lastDim));
            return false;
        }
    }

    // 5. output_rstd ATTR校验：设置rstd_flag
    rstdFlag_ = 0;
    const bool* outputRstdPtr = attrs->GetAttrPointer<bool>(OUTPUT_RSTD_ATTR_INDEX);
    if (outputRstdPtr != nullptr) {
        bool outputRstd = *outputRstdPtr;
        if (outputRstd == true) {
            rstdFlag_ = 1;
        }
    }

    return true;
}

bool AddRmsNormDynamicMxQuantTiling::CheckMxScaleShape()
{
    OP_LOGD(nodeName.c_str(), "Enter CheckMxScaleShape.");
    const gert::StorageShape* x1ShapePtr = context_->GetInputShape(X1_INDEX);
    const gert::StorageShape* mxscaleShapePtr = context_->GetOutputShape(MXSCALE_INDEX);
    OP_CHECK_IF(mxscaleShapePtr == nullptr, OP_LOGE(nodeName.c_str(), "mxscale output shape is null."), return false);

    const gert::Shape x1Shape = x1ShapePtr->GetStorageShape();
    const gert::Shape mxscaleShape = mxscaleShapePtr->GetStorageShape();
    const gert::Shape gammaShape = context_->GetInputShape(GAMMA_INDEX)->GetStorageShape();
    size_t xRank = x1Shape.GetDimNum();
    size_t mxscaleRank = mxscaleShape.GetDimNum();
    size_t gammaRank = gammaShape.GetDimNum();

    // mxscale rank必须等于xRank - gammaRank + 2
    if (mxscaleRank != xRank - gammaRank + 2) {
        OP_LOGE(nodeName.c_str(),
                "Output mxscale rank [%zu] should be equal to xRank - gammaRank + 2 [%zu].",
                mxscaleRank, xRank - gammaRank + 2);
        return false;
    }

    // A维度必须一致
    for (size_t i = 0; i < xRank - gammaRank; i++) {
        if (mxscaleShape.GetDim(i) != x1Shape.GetDim(i)) {
            OP_LOGE(nodeName.c_str(),
                    "mxscale shape dim[%zu]=%ld should match x1 shape dim[%zu]=%ld.",
                    i, mxscaleShape.GetDim(i), i, x1Shape.GetDim(i));
            return false;
        }
    }

    // MX量化轴（-2轴）shape: (CeilDiv(CeilDiv(R, 32), 2), 2)
    int64_t expectedLastDim = Ops::Base::CeilDiv(
        Ops::Base::CeilDiv(static_cast<int64_t>(numCol_), static_cast<int64_t>(MX_BLOCK_SIZE_32)), static_cast<int64_t>(NUM_TWO));
    if (mxscaleShape.GetDim(mxscaleRank - 2) != expectedLastDim) {
        OP_LOGE(nodeName.c_str(),
                "mxscale -2last dim[%ld] should be CeilDiv(CeilDiv(R=%ld, 32), 2) = %ld.",
                mxscaleShape.GetDim(mxscaleRank - 2), numCol_, expectedLastDim);
        return false;
    }
    if (mxscaleShape.GetDim(mxscaleRank - 1) != 2) {
        OP_LOGE(nodeName.c_str(),
                "mxscale last dim[%ld] should be 2.",
                mxscaleShape.GetDim(mxscaleRank - 1), 2);
        return false;
    }

    return true;
}

ge::graphStatus AddRmsNormDynamicMxQuantTiling::SetInputParams()
{
    OP_LOGD(nodeName.c_str(), "Enter SetInputParams.");
    // Compute numRow (A) and numCol (R) from shapes
    const gert::Shape x1Shape = context_->GetInputShape(X1_INDEX)->GetStorageShape();
    const gert::Shape gammaShape = context_->GetInputShape(GAMMA_INDEX)->GetStorageShape();
    size_t x1DimNum = x1Shape.GetDimNum();
    size_t gammaDimNum = gammaShape.GetDimNum();

    uint64_t numRow = 1;
    uint64_t numCol = 1;
    for (size_t i = 0; i < x1DimNum - gammaDimNum; i++) {
        numRow *= x1Shape.GetDim(i);
    }
    for (size_t i = 0; i < gammaDimNum; i++) {
        numCol *= gammaShape.GetDim(i);
    }
    numRow_ = numRow;
    numCol_ = numCol;

    // R-axis alignment
    numColAlign_ = Ops::Base::CeilAlign(numCol_, COL_ALIGN_NUM);

    // Parse attributes
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    const float* epsilonPtr = attrs->GetFloat(EPS_ATTR_INDEX);
    if (epsilonPtr != nullptr) {
        epsilon_ = *epsilonPtr;
    }

    const char* roundModeStr = attrs->GetAttrPointer<char>(ROUND_MODE_ATTR_INDEX);
    if (roundModeStr != nullptr) {
        roundMode_ = static_cast<int64_t>(ParseRoundMode(std::string(roundModeStr)));
    }

    const int64_t* dstTypePtr = attrs->GetAttrPointer<int64_t>(DST_TYPE_ATTR_INDEX);
    if (dstTypePtr != nullptr) {
        dstType_ = *dstTypePtr;
    }

    const int64_t* quantAlgPtr = attrs->GetAttrPointer<int64_t>(QUANT_ALG_ATTR_INDEX);
    if (quantAlgPtr != nullptr) {
        scaleAlg_ = *quantAlgPtr;
    }

    avgFactor_ = (numCol == 0) ? 0.0f : 1.0f / static_cast<float>(numCol);

    // MX quant derived params
    mxBlockSize_ = MX_BLOCK_SIZE_32;
    blockNumInColAxis_ = Ops::Base::CeilDiv(static_cast<int64_t>(numColAlign_), static_cast<int64_t>(mxBlockSize_));
    isPad_ = (numCol % mxBlockSize_ != 0) ? 1 : 0;
    // mxscale output size per row: CeilAlign(CeilDiv(R, 32), 2) for even-pad
    mxScaleSize_ = Ops::Base::CeilAlign(blockNumInColAxis_, static_cast<int64_t>(NUM_TWO));

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief Compute total UB usage for given rowFactor (A rows per UB iteration)
 * Buffer allocation follows the design document strictly:
 *   InQue: x1_Q, x2_Q, gamma_Q, beta_Q
 *   OutQue: x_Q, rstd_Q, mxscale_Q, y_Q
 *   TmpBuffer: x_tmp, binAdd_tmp, Max_tmp, Half_tmp
 */
uint64_t AddRmsNormDynamicMxQuantTiling::CalUBTotalSize()
{
    uint64_t R = numCol_;
    uint64_t R_Align = numColAlign_;

    // y buffer per row (depends on FP4 vs FP8 output)
    // uint64_t yBufPerRow = GetYBufPerRow(R, dstType_);

    // mxscale buffer per row: CeilAlign(CeilDiv(R, 32), 32) * FP8_SIZE
    uint64_t mxscaleBufPerRow = mxScaleSize_ * xDtypeSize_;

    // binAdd buffer per row
    uint64_t vlfp32 = vecLengthFP32_;
    uint64_t ubfp32 = ubBlockSize_ / FP32_SIZE;
    uint64_t binAddBufPerRow = Ops::Base::CeilAlign(
        Ops::Base::CeilDiv(binAddQuotient_, vlfp32), ubfp32) * FP32_SIZE;

    // Max_tmp and Half_tmp per row: CeilDiv(R, 32) * B16_SIZE, 32-byte aligned
    uint64_t maxTmpPerRow = Ops::Base::CeilAlign(blockNumInColAxis_ * xDtypeSize_, ubBlockSize_);
    uint64_t halfTmpPerRow = maxTmpPerRow;

    // InQue
    uint64_t x1Buf = DOUBLE_BUFFER * Ops::Base::CeilAlign(R_Align * xDtypeSize_, ubBlockSize_);
    uint64_t x2Buf = DOUBLE_BUFFER * Ops::Base::CeilAlign(R_Align * xDtypeSize_, ubBlockSize_);


    // OutQue
    uint64_t yBuf = 0;
    if (Y_SUPPORT_DTYPE_FP8_SET.count(yDtype_) != 0) {
        yBuf = DOUBLE_BUFFER * Ops::Base::CeilAlign(R_Align, ubBlockSize_);
    } else if (Y_SUPPORT_DTYPE_FP4_SET.count(yDtype_) != 0) {
        yBuf = DOUBLE_BUFFER * Ops::Base::CeilAlign(R_Align / DIGIT_TWO, ubBlockSize_);
    }
    uint64_t xOutBuf = DOUBLE_BUFFER * Ops::Base::CeilAlign(R_Align * xDtypeSize_, ubBlockSize_);
    uint64_t mxscaleBuf = DOUBLE_BUFFER * Ops::Base::CeilAlign(mxscaleBufPerRow, ubBlockSize_);
    uint64_t rstdBuf = 0;
    if (rstdFlag_) {
        rstdBuf = DOUBLE_BUFFER * FP32_SIZE;
    }

    // TmpBuffer
    uint64_t xTmpBuf = Ops::Base::CeilAlign(R_Align * FP32_SIZE, ubBlockSize_); // dui
    uint64_t binAddBuf = Ops::Base::CeilAlign(binAddBufPerRow, ubBlockSize_);  // dui
    uint64_t xReduceBuff = FP32_SIZE;  // dui

    uint64_t maxTmpBuf = maxTmpPerRow;
    uint64_t halfTmpBuf = halfTmpPerRow;

    uint64_t total = x1Buf + x2Buf +
                     yBuf + xOutBuf + mxscaleBuf + rstdBuf +
                     xTmpBuf + binAddBuf + xReduceBuff + maxTmpBuf + halfTmpBuf;

    return total;
}

ge::graphStatus AddRmsNormDynamicMxQuantTiling::SetTilingParams()
{
    OP_LOGD(nodeName.c_str(), "Enter SetTilingParams.");

    // Binary add quotient: power of 2 <= numColAlign
    if (numColAlign_ == 0) {
        binAddQuotient_ = 1;
    } else {
        binAddQuotient_ = 1UL << (ULONG_BIT_LEN - 1 - __builtin_clzl(numColAlign_));
        if (binAddQuotient_ == numColAlign_) {
            binAddQuotient_ /= NUM_TWO;
        }
    }

    // Pre-reserve UB for rstd alignment padding
    uint64_t binaryAddElemtMaxLen = vecLengthFP32_ * vecLengthFP32_ * NUM_TWO * NUM_TWO;

    uint64_t gammaBuf = Ops::Base::CeilAlign(numCol_, ubBlockSize_ / gammaDtypeSize_) * gammaDtypeSize_;
    uint64_t betaBuf = Ops::Base::CeilAlign(betaFlag_ * numCol_, ubBlockSize_ / gammaDtypeSize_) * gammaDtypeSize_;
    uint64_t availableUb = maxUbSize_ - UB_RESERVE_FOR_RSTD_ALIGN - gammaBuf - betaBuf;
    if(Y_SUPPORT_DTYPE_FP8_SET.count(yDtype_) != 0){
        availableUb -= UB_RESERVE_FOR_OUTPUT_Y_ALIGN;
    }
    uint64_t rowFactor = 0;

    // Try R-full-load: find max rowFactor A that fits in UB
    if (availableUb > 0 && numColAlign_ <= binaryAddElemtMaxLen) {
        rowFactor = availableUb / CalUBTotalSize();
    }

    if (rowFactor < 1) {
        OP_LOGE(nodeName.c_str(), "Cannot fit even 1 row in UB for R-full-load. R=%lu.", numCol_);
        return ge::GRAPH_FAILED;
    }

    rowFactor_ = std::min(rowFactor, blockFactor_);

    OP_LOGI(nodeName.c_str(), "R-full-load: rowFactor=%lu, numCol=%lu, numColAlign=%lu.",
            rowFactor_, numCol_, numColAlign_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddRmsNormDynamicMxQuantTiling::GetShapeAttrsInfo()
{
    // Get vector/block sizes
    vecLengthFP32_ = Ops::Base::GetVRegSize(context_) / FP32_SIZE;
    ubBlockSize_ = Ops::Base::GetUbBlockSize(context_);

    OP_LOGD(nodeName.c_str(), "Enter GetShapeAttrsInfo.");
    OP_CHECK_IF(!CheckShapeNull(), OP_LOGE(nodeName.c_str(), "Required input is null."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckOptionalInput(), OP_LOGE(nodeName.c_str(), "Optional input check failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckInputShapeDim(), OP_LOGE(nodeName.c_str(), "Input shape dim invalid."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckInputShapeValue(), OP_LOGE(nodeName.c_str(), "Input shape value invalid."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckInputDtype(), OP_LOGE(nodeName.c_str(), "Input dtype invalid."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckOutputDtype(), OP_LOGE(nodeName.c_str(), "Output dtype invalid."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckMxQuantParams(), OP_LOGE(nodeName.c_str(), "MX quant params invalid."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ge::GRAPH_SUCCESS != SetInputParams(), OP_LOGE(nodeName.c_str(), "SetInputParams failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckMxScaleShape(), OP_LOGE(nodeName.c_str(), "MxScale shape invalid."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddRmsNormDynamicMxQuantTiling::GetPlatformInfo()
{
    OP_LOGD(nodeName.c_str(), "Enter GetPlatformInfo.");
    if (context_->GetCompileInfo() == nullptr) {
        OP_LOGD(nodeName.c_str(), "CompileInfo is null, will re-get later.");
        needGetCompileInfo_ = true;
    } else {
        auto compileInfo = reinterpret_cast<const AddRmsNormDynamicMxQuantCompileInfo*>(context_->GetCompileInfo());
        totalCoreNum_ = compileInfo->totalCoreNum;
        maxUbSize_ = compileInfo->totalUbSize;
        needGetCompileInfo_ = false;
    }
    return ge::GRAPH_SUCCESS;
}

bool AddRmsNormDynamicMxQuantTiling::IsCapable()
{
    return true;
}

ge::graphStatus AddRmsNormDynamicMxQuantTiling::DoOpTiling()
{
    OP_LOGD(nodeName.c_str(), "Enter DoOpTiling.");
    if (needGetCompileInfo_) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
        totalCoreNum_ = ascendcPlatform.GetCoreNumAiv();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, maxUbSize_);
    }

    // Multi-core split on A axis
    mPerCore_ = Ops::Base::CeilDiv(numRow_, totalCoreNum_);
    usedCoreNum_ = Ops::Base::CeilDiv(numRow_, mPerCore_);
    mLastCore_ = numRow_ - (usedCoreNum_ - 1) * mPerCore_;
    blockFactor_ = mPerCore_;

    // R-full-load tiling
    ge::graphStatus res = SetTilingParams();
    OP_CHECK_IF(ge::GRAPH_SUCCESS != res, , return res);

    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

void AddRmsNormDynamicMxQuantTiling::SetTilingData()
{
    // AddRmsNorm fields
    tilingData.set_numRow(numRow_);
    tilingData.set_numCol(numCol_);
    tilingData.set_numColAlign(numColAlign_);
    tilingData.set_blockFactor(blockFactor_);
    tilingData.set_rowFactor(rowFactor_);
    tilingData.set_binAddQuotient(binAddQuotient_);
    tilingData.set_epsilon(epsilon_);
    tilingData.set_avgFactor(avgFactor_);
    // DynamicMxQuant fields
    tilingData.set_roundMode(roundMode_);
    tilingData.set_dstType(dstType_);
    tilingData.set_mxBlockSize(mxBlockSize_);
    tilingData.set_scaleAlg(scaleAlg_);
    tilingData.set_blockNumInColAxis(blockNumInColAxis_);
    tilingData.set_isPad(isPad_);
    tilingData.set_mxScaleSize(mxScaleSize_);
    // Flags
    tilingData.set_betaFlag(betaFlag_);
    tilingData.set_rstdFlag(rstdFlag_);
}

void AddRmsNormDynamicMxQuantTiling::PrintTilingData()
{
    OP_LOGI(nodeName.c_str(),
            "TilingData numRow: %lu, numCol: %lu, numColAlign: %lu, "
            "blockFactor: %lu, rowFactor: %lu, binAddQuotient: %lu, "
            "epsilon: %f, avgFactor: %f.",
            tilingData.get_numRow(), tilingData.get_numCol(), tilingData.get_numColAlign(),
            tilingData.get_blockFactor(), tilingData.get_rowFactor(), tilingData.get_binAddQuotient(),
            tilingData.get_epsilon(), tilingData.get_avgFactor());
    OP_LOGI(nodeName.c_str(),
            "TilingData roundMode: %ld, dstType: %ld, mxBlockSize: %ld, scaleAlg: %ld, "
            "blockNumInColAxis: %ld, isPad: %ld, mxScaleSize: %ld, betaFlag: %u, rstdFlag: %u.",
            tilingData.get_roundMode(), tilingData.get_dstType(), tilingData.get_mxBlockSize(),
            tilingData.get_scaleAlg(), tilingData.get_blockNumInColAxis(),
            tilingData.get_isPad(), tilingData.get_mxScaleSize(),
            tilingData.get_betaFlag(), tilingData.get_rstdFlag());
}

ge::graphStatus AddRmsNormDynamicMxQuantTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddRmsNormDynamicMxQuantTiling::GetWorkspaceSize()
{
    // R-full-load mode does not need workspace
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddRmsNormDynamicMxQuantTiling::PostTiling()
{
    OP_LOGD(nodeName.c_str(), "Tiling usedCoreNum is %lu.", usedCoreNum_);
    context_->SetBlockDim(usedCoreNum_);
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);

    fe::PlatFormInfos* platformInfoPtr = context_->GetPlatformInfo();
    OP_LOGE_IF(platformInfoPtr == nullptr, ge::GRAPH_FAILED, context_->GetNodeName(), "PlatformInfoPtr is null");

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    currentWorkspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize() + Ops::Base::CeilAlign(mxScaleSize_, WORKSPACE_ALIGN_SIZE);
    return ge::GRAPH_SUCCESS;
}

uint64_t AddRmsNormDynamicMxQuantTiling::GetTilingKey() const
{
    // Tiling key encoding:
    //   十位: 输出是否为FP4
    //   个位: 尾轴是否是奇数
    uint64_t isOddKey = numCol_ % 2;
    uint64_t isFp4Key = (Y_SUPPORT_DTYPE_FP4_SET.count(yDtype_) != 0) ? 1 : 0;

    uint64_t key = 100 + isFp4Key * 10 + isOddKey;
    OP_LOGD(nodeName.c_str(), "TilingKey is %lu.", key);
    return key;
}

// ============================================================
// Tiling entry functions
// ============================================================

static ge::graphStatus Tiling4AddRmsNormDynamicMxQuant(gert::TilingContext* context)
{
    OP_CHECK_IF(nullptr == context, OP_LOGE("AddRmsNormDynamicMxQuant", "Context is null"), return ge::GRAPH_FAILED);
    OP_LOGI(context->GetNodeName(), "Enter Tiling4AddRmsNormDynamicMxQuant");

    AddRmsNormDynamicMxQuantTiling tiling(context);
    return tiling.DoTiling();
}

static ge::graphStatus TilingPrepare4AddRmsNormDynamicMxQuant(gert::TilingParseContext* context)
{
    OP_CHECK_IF(nullptr == context, OP_LOGE("AddRmsNormDynamicMxQuant", "Context is null"), return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "Enter TilingPrepare4AddRmsNormDynamicMxQuant.");

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_LOGE_IF(platformInfoPtr == nullptr, ge::GRAPH_FAILED, context->GetNodeName(), "PlatformInfoPtr is null");

    auto compileInfoPtr = context->GetCompiledInfo<AddRmsNormDynamicMxQuantCompileInfo>();
    OP_LOGE_IF(compileInfoPtr == nullptr, ge::GRAPH_FAILED, context->GetNodeName(), "CompileInfoPtr is null");

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->totalUbSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AddRmsNormDynamicMxQuant)
    .Tiling(Tiling4AddRmsNormDynamicMxQuant)
    .TilingParse<AddRmsNormDynamicMxQuantCompileInfo>(TilingPrepare4AddRmsNormDynamicMxQuant);

} // namespace optiling
