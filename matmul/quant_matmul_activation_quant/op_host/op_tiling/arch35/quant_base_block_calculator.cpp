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
 * \file base_block_calculator.cpp
 * \brief
 */
#include "quant_base_block_calculator.h"

#include <algorithm>
#include "error_util.h"
#include "util/math_util.h"

namespace {
constexpr uint64_t CUBE_BLOCK = 16UL;
constexpr uint64_t L1_ALIGN_SIZE = 32UL;
constexpr uint64_t L2_ALIGN_SIZE = 128UL;
constexpr uint64_t CUBE_REDUCE_BLOCK = 32UL;
constexpr uint64_t MXFP_DIVISOR_SIZE = 64UL;
constexpr uint64_t BASIC_BLOCK_SIZE_128 = 128UL;
constexpr uint64_t BASIC_BLOCK_SIZE_256 = 256UL;
constexpr uint64_t BASIC_BLOCK_SIZE_32 = 32UL;
constexpr uint64_t BASEM_BASEN_RATIO = 2UL;
constexpr uint64_t BASEK_LIMIT = 4095UL;
constexpr uint32_t DB_SIZE = 2U;
constexpr uint32_t NUM_HALF = 2U;
constexpr uint32_t DOUBLE_CORE_NUM = 2U;
constexpr uint64_t MX_CUBE_BLOCK = 32UL;

uint64_t GetShapeWithDataType(uint64_t size, ge::DataType dtype)
{
    uint64_t dtypeSize = static_cast<uint64_t>(ge::GetSizeByDataType(dtype));
    return dtypeSize == 0UL ? 0UL : size / dtypeSize;
}
} // namespace

namespace optiling {

using Ops::NN::MathUtil;

QuantBaseBlockCalculator::QuantBaseBlockCalculator(
    const QuantMatmulActivationQuantInfo& inputParams, const QuantMatmulActivationQuantCompileInfo& compileInfo, uint64_t batchCoreCnt)
    : inputParams_(inputParams), compileInfo_(compileInfo), batchCoreCnt_(batchCoreCnt)
{}

bool QuantBaseBlockCalculator::Compute(BaseBlockMode mode)
{
    baseBlockRes_ = BaseBlockRes();
    if (!ValidateInput()) {
        return false;
    }
    switch (mode) {
        case BaseBlockMode::DEFAULT:
        default:
            ComputeBaseBlockDefault();
            break;
    }
    if (!AdjustBaseBlock(mode)) {
        OP_LOGE(inputParams_.opName, "Failed to adjust base block.");
        return false;
    }
    return ValidateBaseBlock();
}

const BaseBlockRes& QuantBaseBlockCalculator::GetOutput() const
{
    return baseBlockRes_;
}

bool QuantBaseBlockCalculator::ValidateInput() const
{
    OP_TILING_CHECK(
        compileInfo_.aicNum == 0UL || batchCoreCnt_ == 0UL,
        CUBE_INNER_ERR_REPORT(
            inputParams_.opName,
            "Invalid QuantBaseBlockCalculator input: aicNum(%lu) and batchCoreCnt(%lu) should be greater than 0.",
            static_cast<uint64_t>(compileInfo_.aicNum), batchCoreCnt_),
        return false);
    uint64_t baseMAlignSize = GetBaseMAlignSize();
    uint64_t baseNAlignSize = GetBaseNAlignSize();
    uint64_t baseKAlignSize = GetBaseKAlignSize();
    OP_TILING_CHECK(
        baseMAlignSize == 0UL || baseNAlignSize == 0UL || baseKAlignSize == 0UL,
        CUBE_INNER_ERR_REPORT(
            inputParams_.opName,
            "Invalid QuantBaseBlockCalculator divisor: baseMAlignSize(%lu), baseNAlignSize(%lu) and baseKAlignSize(%lu) "
            "should be greater than 0.",
            baseMAlignSize, baseNAlignSize, baseKAlignSize),
        return false);
    return true;
}

bool QuantBaseBlockCalculator::ValidateBaseBlock() const
{
    OP_TILING_CHECK(
        baseBlockRes_.baseM == 0UL || baseBlockRes_.baseN == 0UL || baseBlockRes_.baseK == 0UL,
        CUBE_INNER_ERR_REPORT(
            inputParams_.opName,
            "BaseM, baseN and baseK should be greater than 0, but baseM: %lu, baseN: %lu, baseK: %lu.",
            baseBlockRes_.baseM, baseBlockRes_.baseN, baseBlockRes_.baseK),
        return false);
    return true;
}

void QuantBaseBlockCalculator::ComputeBaseBlockDefault()
{
    baseBlockRes_.baseM = ops::CeilAlign(std::min(inputParams_.mSize, BASIC_BLOCK_SIZE_256), GetBaseMAlignSize());
    baseBlockRes_.baseN = ops::CeilAlign(std::min(inputParams_.nSize, BASIC_BLOCK_SIZE_256), GetBaseNAlignSize());

    uint64_t baseKDefaultSize = GetShapeWithDataType(BASIC_BLOCK_SIZE_128, inputParams_.aDtype);
    baseBlockRes_.baseK = ops::CeilAlign(std::min(baseKDefaultSize, inputParams_.kSize), GetBaseKAlignSize());
}

uint64_t QuantBaseBlockCalculator::GetBaseMAlignSize() const
{
    return inputParams_.transA ? GetShapeWithDataType(L1_ALIGN_SIZE, inputParams_.aDtype) : CUBE_BLOCK;
}

uint64_t QuantBaseBlockCalculator::GetBaseNAlignSize() const
{
    return inputParams_.transB ? MX_CUBE_BLOCK : GetShapeWithDataType(L1_ALIGN_SIZE, inputParams_.bDtype);
}

uint64_t QuantBaseBlockCalculator::GetBaseKAlignSize() const
{
    return inputParams_.isMxPerGroup ? MXFP_DIVISOR_SIZE : GetShapeWithDataType(CUBE_REDUCE_BLOCK, inputParams_.aDtype);
}

bool QuantBaseBlockCalculator::AdjustBaseBlock(BaseBlockMode mode)
{
    uint64_t oriBlock = batchCoreCnt_ * ops::CeilDiv(inputParams_.mSize, baseBlockRes_.baseM) *
                        ops::CeilDiv(inputParams_.nSize, baseBlockRes_.baseN);
    if (oriBlock >= compileInfo_.aicNum) {
        return true;
    }
    switch (compileInfo_.npuArch) {
        case NpuArch::DAV_3510:
            return AdjustBaseBlockDefault();
        default:
            OP_LOGE(inputParams_.opName, "Failed to find the AdjustBaseBlock function for the current NPU architecture.");
            return false;
    }
}

bool QuantBaseBlockCalculator::AdjustBaseBlockDefault()
{
    uint64_t baseMAlignNum =
        inputParams_.transA ? GetShapeWithDataType(L2_ALIGN_SIZE, inputParams_.aDtype) : CUBE_BLOCK;
    uint64_t baseNAlignNum =
        inputParams_.transB ? MX_CUBE_BLOCK : GetShapeWithDataType(L2_ALIGN_SIZE, inputParams_.bDtype);
    uint64_t baseKAlignNum = (inputParams_.transA && !inputParams_.transB) ?
                                 GetShapeWithDataType(BASIC_BLOCK_SIZE_32, inputParams_.aDtype) :
                                 GetShapeWithDataType(L2_ALIGN_SIZE, inputParams_.aDtype);
    if (IsMxBackwardTrans()) {
        baseKAlignNum = GetShapeWithDataType(MXFP_DIVISOR_SIZE, inputParams_.aDtype);
    }
    OP_TILING_CHECK(
        baseMAlignNum == 0UL || baseNAlignNum == 0UL || baseKAlignNum == 0UL,
        CUBE_INNER_ERR_REPORT(
            inputParams_.opName,
            "Invalid base block alignment: baseMAlignNum(%lu), baseNAlignNum(%lu), baseKAlignNum(%lu) should be "
            "greater than 0.",
            baseMAlignNum, baseNAlignNum, baseKAlignNum),
        return false);
    uint64_t mMaxtile = MathUtil::CeilDivision(inputParams_.mSize, baseMAlignNum);
    uint64_t nMaxtile = MathUtil::CeilDivision(inputParams_.nSize, baseNAlignNum);
    uint64_t tempBaseM = baseBlockRes_.baseM;
    uint64_t tempBaseN = baseBlockRes_.baseN;
    uint64_t coreNumMN = compileInfo_.aicNum / batchCoreCnt_;
    if (mMaxtile * nMaxtile < coreNumMN && (inputParams_.transA || !inputParams_.transB)) {
        return true;
    }

    uint64_t mCore = MathUtil::CeilDivision(inputParams_.mSize, baseBlockRes_.baseM);
    uint64_t nCore = MathUtil::CeilDivision(inputParams_.nSize, baseBlockRes_.baseN);
    if (mMaxtile < nMaxtile || (mMaxtile == nMaxtile && baseNAlignNum == CUBE_BLOCK)) {
        tempBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, mCore), baseMAlignNum);
        mCore = MathUtil::CeilDivision(inputParams_.mSize, tempBaseM);
        nCore = coreNumMN / mCore;
        tempBaseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.nSize, nCore), baseNAlignNum);
    } else {
        tempBaseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.nSize, nCore), baseNAlignNum);
        nCore = MathUtil::CeilDivision(inputParams_.nSize, tempBaseN);
        mCore = coreNumMN / nCore;
        tempBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, mCore), baseMAlignNum);
    }

    while (tempBaseN >= tempBaseM * BASEM_BASEN_RATIO && nCore < coreNumMN / NUM_HALF && tempBaseN != baseNAlignNum) {
        nCore = nCore * DOUBLE_CORE_NUM;
        mCore = coreNumMN / nCore;
        tempBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, mCore), baseMAlignNum);
        tempBaseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.nSize, nCore), baseNAlignNum);
        mCore = MathUtil::CeilDivision(inputParams_.mSize, tempBaseM);
        nCore = MathUtil::CeilDivision(inputParams_.nSize, tempBaseN);
    }
    while (tempBaseM >= tempBaseN * BASEM_BASEN_RATIO && mCore < coreNumMN / NUM_HALF && tempBaseM != baseMAlignNum) {
        mCore = mCore * DOUBLE_CORE_NUM;
        nCore = coreNumMN / mCore;
        tempBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, mCore), baseMAlignNum);
        tempBaseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.nSize, nCore), baseNAlignNum);
        mCore = MathUtil::CeilDivision(inputParams_.mSize, tempBaseM);
        nCore = MathUtil::CeilDivision(inputParams_.nSize, tempBaseN);
    }
    uint64_t kValueAlign = ops::CeilAlign(inputParams_.kSize, baseKAlignNum);
    uint64_t kValueMax =
        GetShapeWithDataType(compileInfo_.l0aSize / DB_SIZE, inputParams_.aDtype) / std::max(tempBaseM, tempBaseN);
    if (kValueMax >= baseKAlignNum) {
        baseBlockRes_.baseM = tempBaseM;
        baseBlockRes_.baseN = tempBaseN;
        kValueMax = ops::FloorAlign(kValueMax, baseKAlignNum);
        baseBlockRes_.baseK = std::min(kValueAlign, kValueMax);
        baseBlockRes_.baseK = baseBlockRes_.baseK > BASEK_LIMIT ?
                                  ops::CeilAlign(baseBlockRes_.baseK / NUM_HALF, baseKAlignNum) :
                                  baseBlockRes_.baseK;
        baseBlockRes_.useTailWinLogic = false;
    }
    return true;
}

bool QuantBaseBlockCalculator::IsMxBackwardTrans() const
{
    return inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0 && (inputParams_.transA || !inputParams_.transB);
}

} // namespace optiling
