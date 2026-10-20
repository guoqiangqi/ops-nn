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
 * \file quant_matmul_situ_quant_helper.cpp
 * \brief Implementation of QuantMatmulSituQuantHelper template methods.
 */
#include "quant_matmul_situ_quant_helper.h"

#include <string>
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/adaptive_sliding_window_mx_basic_api_tiling.h"

namespace optiling {
using namespace QuantMatmulSituQuantTilingConstant;
using Ops::NN::FormatString;

template <typename BaseT>
const char* QuantMatmulSituQuantHelper<BaseT>::GetDefaultOpName() const
{
    return "QuantMatmulSituQuant";
}

template <typename BaseT>
ge::graphStatus QuantMatmulSituQuantHelper<BaseT>::GetShapeAttrsInfo()
{
    this->tilingDataSize_ = sizeof(QMSQ::QuantMatmulSituQuantTilingData);
    return QuantBatchMatmulV3TilingBase::GetShapeAttrsInfo();
}

// 调度口径从 GM 全宽切到输出半宽：AnalyzeInputs 之后、任何分块/滑窗计算之前调用一次。
// 之后 baseM/baseN/baseK、tail、window、分核全部是半宽语义，与 kernel 内部
// BlockScheduler{ProblemShape{m, halfN, k, b}} / BlockEpilogue 单半输出严格一致。
template <typename BaseT>
void QuantMatmulSituQuantHelper<BaseT>::SwitchToHalfWidthN()
{
    if (halfWidthMode_) {
        return;
    }
    nSizeFull_ = this->inputParams_.nSize;
    this->inputParams_.nSize = ops::CeilDiv(nSizeFull_, SITU_CONCAT_N_FACTOR);
    halfWidthMode_ = true;
    OP_LOGD(this->inputParams_.opName, "situ concat switch: x2 fused N %lu -> half N %lu.", nSizeFull_,
            this->inputParams_.nSize);
}

template <typename BaseT>
uint64_t QuantMatmulSituQuantHelper<BaseT>::GetHalfWidth() const
{
    return halfWidthMode_ ? this->inputParams_.nSize : ops::CeilDiv(nSizeFull_, SITU_CONCAT_N_FACTOR);
}

template <typename BaseT>
uint64_t QuantMatmulSituQuantHelper<BaseT>::GetFullWidth() const
{
    return halfWidthMode_ ? nSizeFull_ : this->inputParams_.nSize;
}

template <typename BaseT>
bool QuantMatmulSituQuantHelper<BaseT>::CalcBasicBlock()
{
    QuantBaseBlockCalculator calculator(this->inputParams_, this->compileInfo_, GetBatchCoreCnt());
    if (!calculator.Compute(BaseBlockMode::DEFAULT)) {
        return false;
    }
    const BaseBlockRes& baseBlockRes = calculator.GetOutput();
    this->adaptiveWin_.baseM = baseBlockRes.baseM;
    this->adaptiveWin_.baseN = baseBlockRes.baseN;
    this->adaptiveWin_.baseK = baseBlockRes.baseK;
    this->adaptiveWin_.useTailWinLogic = baseBlockRes.useTailWinLogic;

    const uint64_t outputBaseN = this->adaptiveWin_.baseN / SITU_CONCAT_N_FACTOR;
    const uint64_t baseMAlign = this->inputParams_.transA ? GetShapeWithDataType(qmmv3_tiling_const::L1_ALIGN_SIZE,
                                                                                    this->inputParams_.aDtype) :
                                                            CUBE_BLOCK;
    const uint64_t maxBaseM = ops::FloorAlign(SITU_MAX_SINGLE_MN / outputBaseN, baseMAlign);
    this->adaptiveWin_.baseM = std::min(this->adaptiveWin_.baseM, maxBaseM);
    
    this->adaptiveWin_.useTailWinLogic = baseBlockRes.useTailWinLogic;
    return true;
}

template <typename BaseT>
uint64_t QuantMatmulSituQuantHelper<BaseT>::GetBaseNAlignSize(uint64_t innerAlignSize) const
{
    constexpr uint64_t SITU_BRANCH_COUNT = 2UL;
    constexpr uint64_t SITU_N_ALIGN = 64UL;
    return SITU_BRANCH_COUNT * SITU_N_ALIGN;
}

template <typename BaseT>
void QuantMatmulSituQuantHelper<BaseT>::CalculateCurrentPerf(uint64_t mergeLen, uint64_t nTail,
                                                                   uint64_t& newTailMain, uint64_t& curPerf)
{
    const uint64_t totalWindows = ops::CeilDiv(this->adaptiveWin_.nBlockCnt * this->adaptiveWin_.mBlockCnt,
                                               this->aicoreParams_.aicNum);
    newTailMain = ops::CeilAlign(ops::CeilDiv((mergeLen * this->adaptiveWin_.baseN + nTail), mergeLen + 1UL),
                                 MX_BASEN_ALIGN);
    uint64_t newTailLast = mergeLen * (this->adaptiveWin_.baseN - newTailMain) + nTail;
    uint64_t newMainRound = 0UL;
    uint64_t newTailRound = 0UL;

    if (mergeLen < this->adaptiveWin_.nBlockCnt - 1UL) {
        newMainRound = ops::CeilDiv((this->adaptiveWin_.nBlockCnt - 1UL - mergeLen) * this->adaptiveWin_.mBlockCnt +
                                        (mergeLen + 1UL) * this->adaptiveWin_.mBlockCnt % this->aicoreParams_.aicNum,
                                    this->aicoreParams_.aicNum);
    }
    if (mergeLen > 0UL) {
        newTailRound = std::min(ops::CeilDiv(mergeLen * this->adaptiveWin_.mBlockCnt +
                                                 this->adaptiveWin_.mBlockCnt % this->aicoreParams_.aicNum,
                                             this->aicoreParams_.aicNum),
                                totalWindows - newMainRound);
    }
    curPerf = newMainRound * this->adaptiveWin_.baseN + newTailRound * newTailMain +
              (totalWindows - newMainRound - newTailRound) * newTailLast;
}

template <typename BaseT>
void QuantMatmulSituQuantHelper<BaseT>::GetOuterNAxisTailCnt(uint64_t& baseTailSplitCnt, uint64_t& tailMain)
{
    uint64_t baseN = this->adaptiveWin_.baseN;
    uint64_t nTail = this->inputParams_.nSize % baseN;
    uint64_t blockCnt = this->adaptiveWin_.nBlockCnt * this->adaptiveWin_.mBlockCnt;
    uint64_t totalWindows = ops::CeilDiv(blockCnt, this->aicoreParams_.aicNum);

    uint64_t mainWindows = ops::CeilDiv((this->adaptiveWin_.nBlockCnt - 1UL) * this->adaptiveWin_.mBlockCnt +
                                            this->adaptiveWin_.mBlockCnt % this->aicoreParams_.aicNum,
                                        this->aicoreParams_.aicNum);

    if (blockCnt <= this->aicoreParams_.aicNum ||
        (this->adaptiveWin_.mBlockCnt % this->aicoreParams_.aicNum == 0UL &&
         (this->adaptiveWin_.nBlockCnt % qmmv3_tiling_const::WINDOW_LEN == 0UL ||
          qmmv3_tiling_const::WINDOW_LEN % this->adaptiveWin_.nBlockCnt == 0UL))) {
        mainWindows = totalWindows;
    }
    uint64_t tailWindows = totalWindows - mainWindows;
    uint64_t perfRes = mainWindows * baseN + tailWindows * nTail;

    uint64_t baseTailCntMax = std::min((baseN - nTail) / MX_BASEN_ALIGN, this->adaptiveWin_.nBlockCnt);
    for (uint64_t mergeLen = 1UL; mergeLen < baseTailCntMax; ++mergeLen) {
        uint64_t newTailMain = 0UL;
        uint64_t curPerf = 0UL;
        CalculateCurrentPerf(mergeLen, nTail, newTailMain, curPerf);
        if (curPerf < perfRes) {
            perfRes = curPerf;
            tailMain = newTailMain;
            baseTailSplitCnt = mergeLen + 1UL;
        }
    }
}

template <typename BaseT>
void QuantMatmulSituQuantHelper<BaseT>::CalcTailBasicBlockAfullLoad()
{
    this->adaptiveWin_.mTailTile = 1UL;
    uint64_t nTile = 1UL;
    uint64_t nTileAlignValid = 1UL;
    if (this->adaptiveWin_.tailWinBlockCnt != 0UL) {
        while (this->CalUsedCoreNum(this->adaptiveWin_.mTailTile, (nTile + 1UL)) <= this->aicoreParams_.aicNum &&
               ops::CeilDiv(this->adaptiveWin_.baseN, nTile + 1UL) >= MX_BASEN_ALIGN) {
            nTile += 1UL;
            if (this->IsInValidWeighNzTailSplit(nTile, true)) {
                continue;
            }
            if (IsAligned32(ops::CeilDiv(this->adaptiveWin_.baseN, nTile))) {
                nTileAlignValid = nTile;
            }
        }
    }
    this->adaptiveWin_.nTailTile = nTileAlignValid;
}

template <typename BaseT>
uint64_t QuantMatmulSituQuantHelper<BaseT>::GetTailSplitState(bool isPreSplitM, bool isPreSplit, uint64_t split,
                                                                    uint64_t splitSize) const
{
    auto baseState = BaseT::GetTailSplitState(isPreSplitM, isPreSplit, split, splitSize);
    if (baseState == 0UL) {
        return 0UL;
    }
    uint64_t nTile;
    if (isPreSplitM) {
        nTile = isPreSplit ? 1UL : split;
    } else {
        nTile = isPreSplit ? split : 1UL;
    }
    if (!IsAligned32(ops::CeilDiv(this->adaptiveWin_.baseN, nTile))) {
        return 0UL;
    }
    return baseState;
}

template <typename BaseT>
bool QuantMatmulSituQuantHelper<BaseT>::IsAligned32(uint64_t value) const
{
    return value != 0 && value % 32 == 0;
}

template <typename BaseT>
bool QuantMatmulSituQuantHelper<BaseT>::InitMatmulSize(const gert::Shape& x1Shape, const gert::Shape& x2Shape)
{
    auto x1ShapeLen = x1Shape.GetDimNum();
    auto x2ShapeLen = x2Shape.GetDimNum();
    // x1维度数量大于等于2
    if (x1ShapeLen < X1_MINIMUM_DIMENSION_LENGTH) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(this->inputParams_.opName, "x1",
                                                  FormatString("%zuD", x1ShapeLen).c_str(),
                                                  "the shape dim of x1 must be greater than or equal to 2");
        return false;
    }

    // x2维度数量大于等于2
    if (x2ShapeLen < X2_MINIMUM_DIMENSION_LENGTH) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(this->inputParams_.opName, "x2",
                                                  FormatString("%zuD", x2ShapeLen).c_str(),
                                                  "the shape dim of x2 must be greater than or equal to 2");
        return false;
    }

    // 根据x1和x2的originalShape解析M/K/N
    // 维度提取，x1 shape: [x1Outer, x1Inner]
    auto x1Inner = x1Shape.GetDim(x1ShapeLen - LAST_FIRST_DIM_INDEX);
    auto x1Outer = x1Shape.GetDim(x1ShapeLen - LAST_SECOND_DIM_INDEX);
    auto x2Inner = x2Shape.GetDim(x2ShapeLen - LAST_FIRST_DIM_INDEX);
    auto x2Outer = x2Shape.GetDim(x2ShapeLen - LAST_SECOND_DIM_INDEX);

    // M/K/N赋值
    this->inputParams_.mSize = static_cast<uint64_t>(this->inputParams_.transA ? x1Inner : x1Outer);
    this->inputParams_.kSize = static_cast<uint64_t>(this->inputParams_.transA ? x1Outer : x1Inner);
    this->inputParams_.nSize = static_cast<uint64_t>(this->inputParams_.transB ? x2Outer : x2Inner);

    OP_LOGD(this->inputParams_.opName, "mSize: %lu, kSize: %lu, nSize: %lu", this->inputParams_.mSize,
            this->inputParams_.kSize, this->inputParams_.nSize);

    return true;
}

template <typename BaseT>
bool QuantMatmulSituQuantHelper<BaseT>::ValidateQuantParams(const gert::Shape& x1Shape, const gert::Shape& x2Shape,
                                                              const gert::Shape& x1ScaleShape,
                                                              const gert::Shape& scaleShape)
{
    // 开发态算子：scale 形状 / K-N 一致性不做拦截，kernel 侧按 x2_scale 的 GM 布局
    // （scaleKLen = ceil(k/64)*2，n 为融合全宽）直接寻址，非法组合由调用方保证。
    if (this->inputParams_.scaleDtype != ge::DT_FLOAT8_E8M0) {
        OP_LOGW(this->inputParams_.opName, "scale dtype %d is not e8m0, continue anyway (mx path expected).",
                static_cast<int32_t>(this->inputParams_.scaleDtype));
    }
    return true;
}

// 属性解析：除 situ_type 外，开发态算子不做任何拦截——属性缺失/越界一律落 OP_LOGW
// 并按默认值继续，由 kernel 侧契约（BlockEpilogueSituMxQuant::Params / BlockMmad）兜底。
// situ_type 唯一合法取值为 "situ"，非法取值直接报错使 tiling 失败。
template <typename BaseT>
bool QuantMatmulSituQuantHelper<BaseT>::AnalyzeAttrs()
{
    auto attrs = this->context_->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGW(this->inputParams_.opName, "attrs is null, all attrs fall back to defaults.");
        return true;
    }
    if (attrs->GetAttrNum() < ATTR_INDEX_NUMBERS) {
        OP_LOGW(this->inputParams_.opName, "attrs num %zu is less than %u, missing attrs fall back to defaults.",
                attrs->GetAttrNum(), ATTR_INDEX_NUMBERS);
    }

    if (const bool* transposeXPtr = attrs->template GetAttrPointer<bool>(ATTR_INDEX_TRANSPOSE_X1)) {
        this->inputParams_.transA = *transposeXPtr;
    } else {
        OP_LOGW(this->inputParams_.opName, "transpose_x1 is absent, use default false.");
    }
    if (const bool* transposeWeightPtr = attrs->template GetAttrPointer<bool>(ATTR_INDEX_TRANSPOSE_X2)) {
        this->inputParams_.transB = *transposeWeightPtr;
    } else {
        OP_LOGW(this->inputParams_.opName, "transpose_x2 is absent, use default false.");
    }
    if (const int64_t* groupSizePtr = attrs->template GetAttrPointer<int64_t>(ATTR_INDEX_GROUP_SIZE)) {
        this->inputParams_.groupSize = static_cast<uint64_t>(*groupSizePtr);
        if (*groupSizePtr < 0) {
            OP_LOGW(this->inputParams_.opName, "group_size %ld is negative, continue anyway.", *groupSizePtr);
        }
    } else {
        OP_LOGW(this->inputParams_.opName, "group_size is absent, use default 0.");
    }
    // mx 场景 [groupSizeM, groupSizeN, groupSizeK] 仅支持 [1, 1, 32]，此处不门控，仅告警
    if (this->inputParams_.groupSize != 0ULL) {
        this->inputParams_.groupSizeK = this->inputParams_.groupSize & GROUP_MKN_BIT_SIZE;
        this->inputParams_.groupSizeN = (this->inputParams_.groupSize >> 16U) & GROUP_MKN_BIT_SIZE;
        this->inputParams_.groupSizeM = (this->inputParams_.groupSize >> 32U) & GROUP_MKN_BIT_SIZE;
        if (this->inputParams_.groupSizeM != 1UL || this->inputParams_.groupSizeN != 1UL ||
            this->inputParams_.groupSizeK != 32UL) {
            OP_LOGW(this->inputParams_.opName, "group_size unpacks to M %lu / N %lu / K %lu while mx expects [1,1,32].",
                    this->inputParams_.groupSizeM, this->inputParams_.groupSizeN, this->inputParams_.groupSizeK);
        }
    }

    // ---- Situ 激活参数：situ_type 仅接受 "situ"（缺省同），其余取值直接拦截并让 tiling 失败 ----
    if (const char* situTypePtr = attrs->template GetAttrPointer<char>(ATTR_INDEX_SITU_TYPE)) {
        if (std::string(situTypePtr) != SITU_TYPE_SITU) {
            OP_LOGE(this->inputParams_.opName, "situ_type '%s' is not supported, only '%s' (SiTU) is implemented.",
                    situTypePtr, SITU_TYPE_SITU);
            return false;
        }
        situType_ = QMSQ::SituType::SITU;
    } else {
        OP_LOGW(this->inputParams_.opName, "situ_type is absent, use default situ.");
    }
    if (const bool* activateLeftPtr = attrs->template GetAttrPointer<bool>(ATTR_INDEX_ACTIVATE_LEFT)) {
        activateLeft_ = *activateLeftPtr;
    } else {
        OP_LOGW(this->inputParams_.opName, "activate_left is absent, use default true (x2 front half is gate).");
    }
    if (const float* betaPtr = attrs->template GetAttrPointer<float>(ATTR_INDEX_BETA)) {
        beta_ = *betaPtr;
    } else {
        OP_LOGW(this->inputParams_.opName, "beta is absent, use default 1.0.");
    }
    if (const float* linearBetaPtr = attrs->template GetAttrPointer<float>(ATTR_INDEX_LINEAR_BETA)) {
        linearBeta_ = *linearBetaPtr;
    } else {
        OP_LOGW(this->inputParams_.opName, "linear_beta is absent, use default 0.0 (up path unchanged).");
    }
    // epilogue 消费四元组：invBeta = 1/beta（beta == 0 退化为 1，不拦截）；
    // linear_beta > 0 时启用 up 支路线性 tanh，invLinearBeta = 1/linear_beta；
    // linear_beta <= 0 时 up 支路保持恒等，invLinearBeta 置 0（kernel 侧据此选 HasLinearBeta=false 的 epilogue 实例）。
    invBeta_ = (beta_ != 0.0f) ? (1.0f / beta_) : 1.0f;
    const bool enableLinearBranch = linearBeta_ > 0.0f;
    invLinearBeta_ = enableLinearBranch ? (1.0f / linearBeta_) : 0.0f;
    OP_LOGD(this->inputParams_.opName, "situ params: type %u, activateLeft %d, beta %f, invBeta %f, "
                                       "linearBeta %f, invLinearBeta %f.",
            static_cast<uint32_t>(situType_), activateLeft_, beta_, invBeta_, linearBeta_, invLinearBeta_);

    // ---- 量化参数 ----
    if (const char* quantModePtr = attrs->template GetAttrPointer<char>(ATTR_INDEX_QUANT_MODE)) {
        if (std::string(quantModePtr) != "mx") {
            OP_LOGW(this->inputParams_.opName, "quant_mode is '%s' while only mx is implemented, continue with mx.",
                    quantModePtr);
        }
    } else {
        OP_LOGW(this->inputParams_.opName, "quant_mode is absent, use default mx.");
    }
    if (const char* roundModePtr = attrs->template GetAttrPointer<char>(ATTR_INDEX_ROUND_MODE)) {
        const std::string roundMode(roundModePtr);
        if (roundMode == "round") {
            roundMode_ = QMSQ::MX_QUANT_ROUND_MODE::ROUND;
        } else if (roundMode == "floor") {
            roundMode_ = QMSQ::MX_QUANT_ROUND_MODE::FLOOR;
        } else if (roundMode == "rint") {
            roundMode_ = QMSQ::MX_QUANT_ROUND_MODE::RINT;
        } else {
            OP_LOGW(this->inputParams_.opName, "unknown round_mode '%s', use default rint.", roundMode.c_str());
        }
    } else {
        OP_LOGW(this->inputParams_.opName, "round_mode is absent, use default rint.");
    }
    if (const int64_t* scaleAlg = attrs->template GetAttrPointer<int64_t>(ATTR_INDEX_SCALE_ALG)) {
        scaleAlg_ = static_cast<QMSQ::QuantAlg>(*scaleAlg);
    } else {
        OP_LOGW(this->inputParams_.opName, "scale_alg is absent, use default OCP(0).");
    }
    if (const float* dstTypeMax = attrs->template GetAttrPointer<float>(ATTR_INDEX_DST_TYPE_MAX)) {
        dstTypeMax_ = *dstTypeMax;
    } else {
        OP_LOGW(this->inputParams_.opName, "dst_type_max is absent, use default 0.0.");
    }
    return true;
}

template <typename BaseT>
bool QuantMatmulSituQuantHelper<BaseT>::AnalyzeDtype()
{
    auto xDesc = this->context_->GetInputDesc(X1_INDEX);
    OP_CHECK_IF(xDesc == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(this->inputParams_.opName, "x1", "null", "x1 can not be null"),
                return false);
    this->inputParams_.aDtype = xDesc->GetDataType();
    auto wDesc = this->context_->GetInputDesc(X2_INDEX);
    OP_CHECK_IF(wDesc == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(this->inputParams_.opName, "x2", "null", "x2 can not be null"),
                return false);
    this->inputParams_.bDtype = wDesc->GetDataType();

    auto scaleDesc = this->context_->GetOptionalInputDesc(X2_SCALE_INDEX);
    this->inputParams_.scaleDtype = scaleDesc != nullptr ? scaleDesc->GetDataType() : this->inputParams_.scaleDtype;

    auto pertokenScaleDesc = this->context_->GetOptionalInputDesc(X1_SCALE_INDEX);
    this->inputParams_.perTokenScaleDtype = pertokenScaleDesc != nullptr ? pertokenScaleDesc->GetDataType() :
                                                                           this->inputParams_.perTokenScaleDtype;

    // 输出y
    auto outDesc = this->context_->GetOutputDesc(Y_OUTPUT_INDEX);
    OP_CHECK_IF(
        outDesc == nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(this->inputParams_.opName, "output", "null", "output can not be null"),
        return false);

    this->inputParams_.cDtype = ge::DT_FLOAT;

    // 输出yScale
    auto outScaleDesc = this->context_->GetOutputDesc(Y_SCALE_OUTPUT_INDEX);
    OP_CHECK_IF(
        outScaleDesc == nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(this->inputParams_.opName, "yScale", "null", "yScale can not be null"),
        return false);
    return CheckDtype();
}

template <typename BaseT>
bool QuantMatmulSituQuantHelper<BaseT>::IsFp8Dtype(const ge::DataType dtype) const
{
    return dtype == ge::DT_FLOAT8_E4M3FN || dtype == ge::DT_FLOAT8_E5M2;
}

template <typename BaseT>
bool QuantMatmulSituQuantHelper<BaseT>::IsFp4Dtype(const ge::DataType dtype) const
{
    return dtype == ge::DT_FLOAT4_E2M1;
}

template <typename BaseT>
bool QuantMatmulSituQuantHelper<BaseT>::IsMxQuant() const
{
    return ((IsFp8Dtype(this->inputParams_.aDtype) && IsFp8Dtype(this->inputParams_.bDtype)) ||
            (IsFp4Dtype(this->inputParams_.aDtype) && IsFp4Dtype(this->inputParams_.bDtype))) &&
           this->inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0 &&
           this->inputParams_.perTokenScaleDtype == ge::DT_FLOAT8_E8M0 && this->inputParams_.isMxPerGroup;
}

template <typename BaseT>
bool QuantMatmulSituQuantHelper<BaseT>::CheckDtype() const
{
    // dtype 硬校验：对齐 activation 的 fp8/fp4 三分支与 scale/属性交叉校验。
    // AnalyzeDtype 已在调用前保证 outDesc / outScaleDesc 非空，此处保留空指针防护兜底。
    auto outDesc = this->context_->GetOutputDesc(Y_OUTPUT_INDEX);
    auto outScaleDesc = this->context_->GetOutputDesc(Y_SCALE_OUTPUT_INDEX);
    if (outDesc == nullptr || outScaleDesc == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(this->inputParams_.opName, "output", "null",
                                              "output/yScale desc can not be null");
        return false;
    }
    auto yDtype = outDesc->GetDataType();
    auto yScaleDtype = outScaleDesc->GetDataType();

    bool isFp8 = IsFp8Dtype(this->inputParams_.aDtype) && IsFp8Dtype(this->inputParams_.bDtype);
    bool isFp4 = IsFp4Dtype(this->inputParams_.aDtype) && IsFp4Dtype(this->inputParams_.bDtype);

    // 校验y的Dtype
    if (isFp8) {
        OP_CHECK_IF(yDtype != ge::DT_FLOAT8_E4M3FN && yDtype != ge::DT_FLOAT8_E5M2,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(this->inputParams_.opName, "y",
                                                          ge::TypeUtils::DataTypeToSerialString(yDtype).c_str(),
                                                          "the dtype of output y must be FLOAT8_E4M3FN/FLOAT8_E5M2 "
                                                          "when x1 and x2 are FLOAT8"),
                    return false);
    } else if (isFp4) {
        OP_CHECK_IF(yDtype != ge::DT_FLOAT4_E2M1,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(this->inputParams_.opName, "y",
                                                          ge::TypeUtils::DataTypeToSerialString(yDtype).c_str(),
                                                          "the dtype of output y must be FLOAT4_E2M1 "
                                                          "when x1 and x2 are FLOAT4_E2M1"),
                    return false);
    } else {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            this->inputParams_.opName, "x1, x2",
            FormatString("%s, %s", ge::TypeUtils::DataTypeToSerialString(this->inputParams_.aDtype).c_str(),
                         ge::TypeUtils::DataTypeToSerialString(this->inputParams_.bDtype).c_str())
                .c_str(),
            "the dtypes of x1 and x2 must both be FLOAT8_E4M3FN/FLOAT8_E5M2 or both be FLOAT4_E2M1");
        return false;
    }
    // 校验yScale的Dtype
    OP_CHECK_IF(yScaleDtype != ge::DT_FLOAT8_E8M0,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(this->inputParams_.opName, "yScale",
                                                      ge::TypeUtils::DataTypeToSerialString(yScaleDtype).c_str(),
                                                      "the dtype of output yScale must be FLOAT8_E8M0"),
                return false);
    OP_CHECK_IF(
        this->inputParams_.scaleDtype != ge::DT_FLOAT8_E8M0 ||
            this->inputParams_.perTokenScaleDtype != ge::DT_FLOAT8_E8M0,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            this->inputParams_.opName, "x1Scale, x2Scale",
            FormatString("%s, %s", ge::TypeUtils::DataTypeToSerialString(this->inputParams_.perTokenScaleDtype).c_str(),
                         ge::TypeUtils::DataTypeToSerialString(this->inputParams_.scaleDtype).c_str())
                .c_str(),
            "when the quantization mode is mx, the dtype of x1Scale and x2Scale must be FLOAT8_E8M0"),
        return false);

    auto attrs = this->context_->GetAttrs();
    OP_CHECK_IF(
        attrs == nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(this->inputParams_.opName, "attrs", "null", "attrs can not be null"),
        return false);
    const char* roundModePtr = attrs->template GetAttrPointer<char>(ATTR_INDEX_ROUND_MODE);
    OP_CHECK_IF(isFp8 && roundMode_ != QMSQ::MX_QUANT_ROUND_MODE::RINT,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(this->inputParams_.opName, "roundMode",
                                                      roundModePtr != nullptr ? roundModePtr : "null",
                                                      "roundMode must be rint when dtype is fp8 in mx quant"),
                return false);
    OP_CHECK_IF(scaleAlg_ == QMSQ::QuantAlg::BLAS && !isFp8,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(this->inputParams_.opName, "scaleAlg", "1",
                                                      "The y dtype must be fp8 in mx quant when scaleAlg is 1"),
                return false);
    return true;
}

template <typename BaseT>
bool QuantMatmulSituQuantHelper<BaseT>::AnalyzeInputs()
{
    // 获取输入张量形状
    const gert::StorageShape* x1StorageShape = this->context_->GetInputShape(X1_INDEX);
    OP_CHECK_IF(x1StorageShape == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(this->inputParams_.opName, "x1", "null", "x1 can not be null"),
                return false);
    const gert::StorageShape* x2StorageShape = this->context_->GetInputShape(X2_INDEX);
    OP_CHECK_IF(x2StorageShape == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(this->inputParams_.opName, "x2", "null", "x2 can not be null"),
                return false);
    auto x1Shape = x1StorageShape->GetOriginShape();
    auto x2Shape = x2StorageShape->GetOriginShape();

    // x1_scale对应pertoken_scale; x2_scale对应scale
    const gert::StorageShape* scaleStorageShape = this->context_->GetOptionalInputShape(X2_SCALE_INDEX);
    OP_CHECK_IF(
        scaleStorageShape == nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(this->inputParams_.opName, "x2Scale", "null", "x2Scale can not be null"),
        return false);
    auto scaleShape = scaleStorageShape->GetOriginShape();
    const gert::StorageShape* pertokenShape = this->context_->GetOptionalInputShape(X1_SCALE_INDEX);
    OP_CHECK_IF(
        pertokenShape == nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(this->inputParams_.opName, "x1Scale", "null", "x1Scale can not be null"),
        return false);
    auto& x1ScaleShape = pertokenShape->GetStorageShape();
    this->inputParams_.isPertoken = false;

    const gert::StorageShape* biasShapePtr = this->context_->GetOptionalInputShape(BIAS_INDEX);
    this->inputParams_.hasBias = (biasShapePtr != nullptr);
    this->inputParams_.batchBias = this->inputParams_.hasBias ?
                                       QuantBatchMatmulV3TilingBase::GetBatchSize(biasShapePtr->GetStorageShape()) :
                                       1;

    // 调用 InitMatmulSize初始化矩阵shape
    if (!InitMatmulSize(x1Shape, x2Shape)) {
        return false;
    }
    // 分析分组信息
    if (!this->AnalyzeGroupInfo(scaleShape, pertokenShape)) {
        return false;
    }

    // 分析batch信息
    this->inputParams_.batchA = this->GetBatchSize(x1Shape);
    this->inputParams_.batchB = this->GetBatchSize(x2Shape);
    this->AnalyzeBatchInfo(x1StorageShape->GetOriginShape(), x2StorageShape->GetOriginShape());
    OP_TILING_CHECK(!this->InferOutBatchDim(x1Shape, x2Shape),
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        this->inputParams_.opName, "x1DimNum, x2DimNum",
                        FormatString("%zu, %zu", x1Shape.GetDimNum(), x2Shape.GetDimNum()).c_str(),
                        "the batch dimensions of x1 and x2 must be broadcastable"),
                    return false);

    // 量化模式识别（仅用于选择 MX 分组口径），scale 形状/K-N 一致性不校验、不拦截
    if (!this->SetQuantMode(scaleShape, pertokenShape)) {
        OP_LOGW(this->inputParams_.opName, "SetQuantMode returned false, continue with base defaults.");
    }
    OP_LOGD(this->inputParams_.opName, "batchA: %lu, batchB: %lu, batchC: %lu, isPerTensor: %s, isPertoken: %s",
            this->inputParams_.batchA, this->inputParams_.batchB, this->inputParams_.batchC,
            this->inputParams_.isPerTensor ? "true" : "false", this->inputParams_.isPertoken ? "true" : "false");
    return true;
}

template <typename BaseT>
void QuantMatmulSituQuantHelper<BaseT>::SetQuantParams(QMSQ::QuantMatmulSituQuantTilingData& tilingData)
{
    tilingData.situType = situType_;
    tilingData.activateLeft = activateLeft_;
    tilingData.beta = beta_;
    tilingData.invBeta = invBeta_;
    tilingData.linearBeta = linearBeta_;
    tilingData.invLinearBeta = invLinearBeta_;
    // halfWidthN = kernel 调度/输出宽度；fullWidthN = kernel ProblemShape.N（concat 全宽）
    tilingData.halfWidthN = GetHalfWidth();
    tilingData.fullWidthN = GetFullWidth();
    tilingData.scaleAlg = scaleAlg_;
    tilingData.roundMode = roundMode_;
    tilingData.dstTypeMax = dstTypeMax_;
}

template <typename BaseT>
uint64_t QuantMatmulSituQuantHelper<BaseT>::GetBatchCoreCnt() const
{
    return this->inputParams_.batchC;
}

// 清空并重置Tiling数据结构，准备新的tiling计算
template <typename BaseT>
void QuantMatmulSituQuantHelper<BaseT>::ResetSituQuantTilingData(
    QMSQ::QuantMatmulSituQuantTilingData& tilingData)
{
    if (!this->isTilingOut_) {
        tilingData = QMSQ::QuantMatmulSituQuantTilingData();
        OP_TILING_CHECK(
            memset_s(this->context_->GetRawTilingData()->GetData(), this->context_->GetRawTilingData()->GetCapacity(),
                     0, this->context_->GetRawTilingData()->GetCapacity()) != EOK,
            CUBE_INNER_ERR_REPORT(this->inputParams_.opName, "Fail to clear tiling data"), return);
    }
}

// 复制QBMM TilingData
template <typename BaseT>
void QuantMatmulSituQuantHelper<BaseT>::CopyV3BasicApiTilingData(
    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData& src, DequantBmm::QuantBatchMatmulV3BasicAPITilingData& dst)
{
    dst = src;
}

// 显式实例化：QuantMatmulSituQuant 唯一实例化点
template class QuantMatmulSituQuantHelper<AdaptiveSlidingWindowMXBasicAPITiling>;

} // namespace optiling
