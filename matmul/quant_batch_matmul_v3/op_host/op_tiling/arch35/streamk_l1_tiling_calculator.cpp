/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See
 * LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file streamk_l1_tiling_calculator.cpp
 * \brief
 */

#include "streamk_l1_tiling_calculator.h"

namespace optiling {

namespace {
constexpr uint64_t L1_ALIGN_SIZE = 32UL;
constexpr uint64_t MX_GROUP_SIZE = 32UL;
constexpr uint64_t MXFP_MULTI_BASE_SIZE = 2UL;
constexpr uint64_t HIF4_GROUP_SIZE = 64UL;

constexpr uint32_t BASIC_BLOCK_SIZE_256 = 256U;
constexpr uint32_t BASIC_BLOCK_SIZE_512 = 512U;
constexpr uint32_t DB_SIZE = 2U;

constexpr uint64_t MTE2_MIN_LOAD_SIZE_V100 = 32768UL;
constexpr uint64_t L2_ALIGN_SIZE = 128UL;

constexpr uint32_t SCALER_FACTOR_MAX = 127U;
constexpr uint32_t SCALER_FACTOR_MIN = 1U;
} // namespace

StreamkL1TilingCalculator::StreamkL1TilingCalculator(const QuantBatchMatmulInfo& inputInfo,
                                                     const QuantBatchMatmulV3CompileInfo& compileInfo, uint64_t baseM,
                                                     uint64_t baseN, uint64_t baseK)
    : inputParams_(inputInfo), compileInfo_(compileInfo), baseM_(baseM), baseN_(baseN), baseK_(baseK)
{}

void StreamkL1TilingCalculator::InitLeftL1Size()
{
    uint64_t biasDtypeSize = ge::GetSizeByDataType(inputParams_.biasDtype);
    uint64_t scaleDtypeSize = ge::GetSizeByDataType(inputParams_.scaleDtype);
    if (inputParams_.cDtype == ge::DT_INT32) {
        scaleDtypeSize = 0;
    }
    uint64_t totalL1Size = compileInfo_.l1Size;
    uint64_t singleCoreBiasSize = inputParams_.hasBias ? baseN_ * biasDtypeSize : 0UL;
    uint64_t singleCoreScaleSize = inputParams_.isPerChannel ? baseN_ * scaleDtypeSize : 0UL;
    leftL1Size_ = totalL1Size - singleCoreBiasSize - singleCoreScaleSize;
}

bool StreamkL1TilingCalculator::Compute(L1LoadMode mode)
{
    InitLeftL1Size();
    if (mode == L1LoadMode::A_L1_FULLLOAD) {
        ComputeL1TilingAL1Fullload();
    } else {
        ComputeL1TilingDefault();
    }
    return true;
}

void StreamkL1TilingCalculator::ComputeL1TilingDefault()
{
    if (inputParams_.isMxPerGroup || inputParams_.isHif4PerGroup || isA8W8GB()) {
        uint64_t baseASize = GetSizeWithDataType(baseM_ * baseK_, inputParams_.aDtype);
        uint64_t baseBSize = GetSizeWithDataType(baseN_ * baseK_, inputParams_.bDtype);

        uint64_t baseScaleK = inputParams_.isMxPerGroup ?
                                  ops::CeilAlign(ops::CeilDiv(static_cast<uint64_t>(baseK_), MX_GROUP_SIZE),
                                                 MXFP_MULTI_BASE_SIZE) :
                                  ops::CeilDiv(static_cast<uint64_t>(baseK_), HIF4_GROUP_SIZE);
        uint64_t baseScaleASize = GetSizeWithDataType(baseScaleK * baseM_, inputParams_.perTokenScaleDtype);
        uint64_t baseScaleBSize = GetSizeWithDataType(baseScaleK * baseN_, inputParams_.scaleDtype);
        uint64_t baseL1Size = baseASize + baseBSize + baseScaleASize + baseScaleBSize;

        uint64_t depthInit = GetDepthA1B1(leftL1Size_, baseL1Size, 1UL);
        uint64_t leftL1SizeByDepthInit = leftL1Size_ - depthInit * (baseL1Size);
        uint64_t depthASec = GetDepthA1B1(leftL1SizeByDepthInit, (baseASize + baseScaleASize) * depthInit, depthInit);
        uint64_t depthBSec = GetDepthA1B1(leftL1SizeByDepthInit, (baseBSize + baseScaleBSize) * depthInit, depthInit);

        l1TilingData_.depthKa_ = std::max(depthASec, depthBSec);
        l1TilingData_.depthKb_ = l1TilingData_.depthKa_;
        if (l1TilingData_.depthKa_ * baseL1Size > leftL1Size_) {
            l1TilingData_.depthKa_ = depthASec >= depthBSec ? depthASec : depthInit;
            l1TilingData_.depthKb_ = depthASec < depthBSec ? depthBSec : depthInit;
        }
        l1TilingData_.depthKa_ = l1TilingData_.depthKa_;
        l1TilingData_.depthKb_ = l1TilingData_.depthKb_;
        CalStepKs();
        CalScaleFactors(baseASize, baseBSize, baseScaleASize, baseScaleBSize);
    } else {
        uint64_t baseASize = GetSizeWithDataType(baseM_ * baseK_, inputParams_.aDtype);
        uint64_t baseBSize = GetSizeWithDataType(baseN_ * baseK_, inputParams_.bDtype);
        uint64_t baseL1Size = baseASize + baseBSize;
        uint64_t depthInit = GetDepthA1B1(leftL1Size_, baseL1Size, 1UL);
        uint64_t leftL1SizeByDepthInit = leftL1Size_ - depthInit * (baseL1Size);
        uint64_t depthASec = GetDepthA1B1(leftL1SizeByDepthInit, baseASize * depthInit, depthInit);
        uint64_t depthBSec = GetDepthA1B1(leftL1SizeByDepthInit, baseBSize * depthInit, depthInit);
        l1TilingData_.depthKa_ = std::max(depthASec, depthBSec);
        l1TilingData_.depthKb_ = l1TilingData_.depthKa_;
        if (l1TilingData_.depthKa_ * baseL1Size > leftL1Size_) {
            l1TilingData_.depthKa_ = depthASec >= depthBSec ? depthASec : depthInit;
            l1TilingData_.depthKb_ = depthASec < depthBSec ? depthBSec : depthInit;
        }
        CalStepKs();
    }
}

void StreamkL1TilingCalculator::ComputeL1TilingAL1Fullload()
{
    l1TilingData_.stepKa_ = ops::CeilDiv(inputParams_.kSize, static_cast<uint64_t>(baseK_));
    l1TilingData_.depthKa_ = l1TilingData_.stepKa_;
    uint64_t singleCoreM = std::min(inputParams_.mSize, static_cast<uint64_t>(baseM_));
    uint64_t singleCoreK = inputParams_.kSize;
    uint64_t singleCoreASize = GetSizeWithDataType(baseM_ * singleCoreK, inputParams_.aDtype);
    uint64_t leftL1SizeAfterFullA = leftL1Size_ - ops::CeilAlign(singleCoreASize, L1_ALIGN_SIZE);
    uint64_t basebSize = GetSizeWithDataType(baseN_ * baseK_, inputParams_.bDtype);
    if (inputParams_.isMxPerGroup || inputParams_.isHif4PerGroup) {
        uint64_t singleCoreScaleASize = GetSizeWithDataType(
            singleCoreM *
                ops::CeilAlign(ops::CeilDiv(static_cast<uint64_t>(singleCoreK), MX_GROUP_SIZE), MXFP_MULTI_BASE_SIZE),
            inputParams_.perTokenScaleDtype);
        l1TilingData_.scaleFactorA_ = 1U;
        leftL1SizeAfterFullA -= ops::CeilAlign(singleCoreScaleASize, L1_ALIGN_SIZE);
        l1TilingData_.depthKb_ = GetDepthB1AfullLoad(leftL1SizeAfterFullA);
        l1TilingData_.stepKb_ = l1TilingData_.depthKb_ == 1U ? l1TilingData_.depthKb_ :
                                                               l1TilingData_.depthKb_ / DB_SIZE;
        l1TilingData_.scaleFactorB_ = GetScaleFactorBAfullLoad(
            leftL1SizeAfterFullA - ops::CeilAlign(l1TilingData_.depthKb_ * basebSize, L1_ALIGN_SIZE));
    } else {
        l1TilingData_.depthKb_ = GetDepthB1AfullLoad(leftL1SizeAfterFullA);
    }
    l1TilingData_.stepKb_ = l1TilingData_.depthKb_ == 1U ? l1TilingData_.depthKb_ : l1TilingData_.depthKb_ / DB_SIZE;
}

uint64_t StreamkL1TilingCalculator::GetDepthA1B1(uint64_t leftSize, uint64_t perDepthSize, uint64_t depthInit)
{
    if (depthInit > 1UL && perDepthSize > DB_SIZE * MTE2_MIN_LOAD_SIZE_V100) {
        return depthInit;
    }
    uint64_t depthScale = leftSize / perDepthSize;
    if (depthInit > 1UL) {
        uint64_t baseKSize = GetSizeWithDataType(static_cast<uint64_t>(baseK_), inputParams_.aDtype);
        while ((depthScale * baseKSize) % BASIC_BLOCK_SIZE_512 != 0UL &&
               (depthScale * baseKSize) > BASIC_BLOCK_SIZE_512) {
            depthScale -= 1UL;
        }
        if ((depthScale * baseKSize) % BASIC_BLOCK_SIZE_512 != 0UL &&
            (depthScale * baseKSize) >= BASIC_BLOCK_SIZE_256) {
            depthScale = BASIC_BLOCK_SIZE_256 / baseKSize;
        }
        depthScale = std::max(depthScale, static_cast<uint64_t>(1));
    } else {
        constexpr uint64_t index = 2UL; // 2: depth的值是2的幂
        depthScale = 1UL;
        while (depthScale * (perDepthSize) < leftSize) {
            depthScale *= index;
        }
        depthScale = depthScale == 1UL ? depthScale : depthScale / index;
    }
    return depthInit * depthScale;
}

uint64_t StreamkL1TilingCalculator::GetDepthB1AfullLoad(uint64_t leftSize)
{
    // 内轴128B 对齐
    uint64_t stepKbBase = 1UL;
    if (inputParams_.transB) {
        uint64_t singleBaseKSize = GetSizeWithDataType(baseK_, inputParams_.bDtype);
        if (singleBaseKSize < L2_ALIGN_SIZE) {
            stepKbBase = ops::CeilDiv(L2_ALIGN_SIZE, singleBaseKSize);
        }
    }

    // 一次性的总搬运量不少于32KB，不超L1 内存
    uint64_t scaleBBaseK = 0UL;
    if (inputParams_.isMxPerGroup) {
        scaleBBaseK = ops::CeilAlign(ops::CeilDiv(static_cast<uint64_t>(baseK_), MX_GROUP_SIZE), MXFP_MULTI_BASE_SIZE);
    }

    uint64_t basebSize = GetSizeWithDataType(baseN_ * (baseK_ + scaleBBaseK) * stepKbBase, inputParams_.bDtype);
    uint64_t stepKbBaseScale = 1UL;
    if (leftSize >= MTE2_MIN_LOAD_SIZE_V100 * DB_SIZE) {
        stepKbBaseScale = ops::CeilDiv(MTE2_MIN_LOAD_SIZE_V100, basebSize);
    } else {
        stepKbBaseScale = ops::CeilDiv(leftSize / DB_SIZE, basebSize);
    }
    stepKbBase = stepKbBase * stepKbBaseScale;

    uint64_t refinedStepkb = 2UL; // stekpb为1时容易使mte1无法并行，因此在不超出l1 空间的情况下设置stepkb最小为2
    if (stepKbBase == 1UL && inputParams_.kSize > static_cast<uint64_t>(baseK_) &&
        leftSize > basebSize * refinedStepkb) {
        stepKbBase = refinedStepkb;
    }

    return stepKbBase * DB_SIZE;
}

uint64_t StreamkL1TilingCalculator::GetScaleFactorBAfullLoad(uint64_t leftSize)
{
    uint64_t baseScaleBSize = GetSizeWithDataType(
        baseN_ * ops::CeilAlign(ops::CeilDiv(static_cast<uint64_t>(baseK_), MX_GROUP_SIZE), MXFP_MULTI_BASE_SIZE),
        inputParams_.scaleDtype);

    uint64_t scaleFactorbBase = 1UL;
    if (inputParams_.transB) {
        // k 是内轴的情况
        uint64_t singleScalebBasekSize = GetSizeWithDataType(
            ops::CeilAlign(ops::CeilDiv(static_cast<uint64_t>(baseK_), MX_GROUP_SIZE), MXFP_MULTI_BASE_SIZE),
            inputParams_.scaleDtype);
        if (singleScalebBasekSize < L2_ALIGN_SIZE) {
            scaleFactorbBase = ops::CeilDiv(L2_ALIGN_SIZE, singleScalebBasekSize);
        }
    }

    uint64_t scaleFactorbMaxFromK = inputParams_.kSize / static_cast<uint64_t>(l1TilingData_.stepKb_ * baseK_);
    scaleFactorbMaxFromK = std::min(static_cast<uint64_t>(SCALER_FACTOR_MAX), scaleFactorbMaxFromK);
    scaleFactorbMaxFromK = std::max(static_cast<uint64_t>(SCALER_FACTOR_MIN), scaleFactorbMaxFromK);

    uint64_t scaleFactorB = 1UL;
    if (scaleFactorbBase > scaleFactorbMaxFromK) {
        // 一次性搬运所有的K 方向上所有的scaleB 也无法满足内轴128对齐,按照搬运量来计算scaleFactorb
        uint64_t scaleFactorBMax = std::min(MTE2_MIN_LOAD_SIZE_V100 * DB_SIZE, leftSize) /
                                   (baseScaleBSize * l1TilingData_.depthKb_);
        scaleFactorB = std::min(scaleFactorBMax, scaleFactorbMaxFromK);
    } else {
        // 在内轴128对齐的基础上，同时确保搬运量不小于32， 且不超L1 内存
        uint64_t scaleFactor = std::min(MTE2_MIN_LOAD_SIZE_V100 * DB_SIZE, leftSize) /
                               (baseScaleBSize * scaleFactorbBase * l1TilingData_.depthKb_);
        scaleFactorB = std::min(scaleFactor * scaleFactorbBase, scaleFactorbMaxFromK);
    }

    return scaleFactorB;
}

void StreamkL1TilingCalculator::CalStepKs()
{
    l1TilingData_.stepKa_ = l1TilingData_.depthKa_ / DB_SIZE;
    l1TilingData_.stepKb_ = l1TilingData_.depthKb_ / DB_SIZE;

    if (static_cast<uint64_t>(l1TilingData_.stepKa_ * baseK_) > inputParams_.kSize) {
        l1TilingData_.stepKa_ = ops::CeilDiv(inputParams_.kSize, static_cast<uint64_t>(baseK_));
    }

    if (static_cast<uint64_t>(l1TilingData_.stepKb_ * baseK_) > inputParams_.kSize) {
        l1TilingData_.stepKb_ = ops::CeilDiv(inputParams_.kSize, static_cast<uint64_t>(baseK_));
    }

    if (l1TilingData_.stepKa_ > l1TilingData_.stepKb_) {
        l1TilingData_.stepKa_ = l1TilingData_.stepKa_ / l1TilingData_.stepKb_ * l1TilingData_.stepKb_;
    }
    if (l1TilingData_.stepKb_ > l1TilingData_.stepKa_) {
        l1TilingData_.stepKb_ = l1TilingData_.stepKb_ / l1TilingData_.stepKa_ * l1TilingData_.stepKa_;
    }
    if ((inputParams_.isMxPerGroup &&
         (inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.aDtype == ge::DT_FLOAT8_E5M2))) {
        l1TilingData_.stepKa_ = std::min(l1TilingData_.stepKa_,
                                         static_cast<uint32_t>(4)); // 限制stepKa最大为4, 防止issue queue阻塞
        l1TilingData_.stepKb_ = std::min(l1TilingData_.stepKb_,
                                         static_cast<uint32_t>(4)); // 限制stepKb最大为4, 防止issue queue阻塞
    }
    l1TilingData_.depthKa_ = l1TilingData_.stepKa_ * DB_SIZE;
    l1TilingData_.depthKb_ = l1TilingData_.stepKb_ * DB_SIZE;
}

void StreamkL1TilingCalculator::CalScaleFactors(uint64_t baseASize, uint64_t baseBSize, uint64_t baseScaleASize,
                                                uint64_t baseScaleBSize)
{
    uint64_t biasDtypeSize = ge::GetSizeByDataType(inputParams_.biasDtype);
    uint64_t baseBiasSize = inputParams_.hasBias ? baseN_ * biasDtypeSize : 0;

    // 计算scaleFactorA, scaleFactorB
    // 来自K轴的约束
    uint32_t scaleFactorAMax = std::min(static_cast<uint32_t>(MTE2_MIN_LOAD_SIZE_V100 / baseScaleASize),
                                        SCALER_FACTOR_MAX);
    uint32_t scaleFactorBMax = std::min(static_cast<uint32_t>(MTE2_MIN_LOAD_SIZE_V100 / baseScaleBSize),
                                        SCALER_FACTOR_MAX);
    uint32_t scaleFactorA = static_cast<uint32_t>(inputParams_.kSize) / (l1TilingData_.stepKa_ * baseK_);
    uint32_t scaleFactorB = static_cast<uint32_t>(inputParams_.kSize) / (l1TilingData_.stepKb_ * baseK_);
    l1TilingData_.scaleFactorA_ = std::max(SCALER_FACTOR_MIN, scaleFactorA);
    l1TilingData_.scaleFactorB_ = std::max(SCALER_FACTOR_MIN, scaleFactorB);
    l1TilingData_.scaleFactorA_ = std::min(scaleFactorAMax, l1TilingData_.scaleFactorA_);
    l1TilingData_.scaleFactorB_ = std::min(scaleFactorBMax, l1TilingData_.scaleFactorB_);

    // 来自L1 size 的约束
    uint64_t leftL1sie = compileInfo_.l1Size -
                         (l1TilingData_.depthKa_ * baseASize + l1TilingData_.depthKb_ * baseBSize + baseBiasSize);
    uint32_t scaleInit = static_cast<uint32_t>(
        leftL1sie / (l1TilingData_.depthKa_ * baseScaleASize + l1TilingData_.depthKb_ * baseScaleBSize));
    if (l1TilingData_.scaleFactorA_ <= scaleInit && l1TilingData_.scaleFactorB_ > scaleInit) {
        leftL1sie -= (static_cast<uint64_t>(l1TilingData_.scaleFactorA_) * l1TilingData_.depthKa_ * baseScaleASize);
        l1TilingData_.scaleFactorB_ = std::min(
            static_cast<uint32_t>(leftL1sie / (l1TilingData_.depthKb_ * baseScaleBSize)), l1TilingData_.scaleFactorB_);
    } else if (l1TilingData_.scaleFactorB_ <= scaleInit && l1TilingData_.scaleFactorA_ > scaleInit) {
        leftL1sie -= (static_cast<uint64_t>(l1TilingData_.scaleFactorB_) * l1TilingData_.depthKb_ * baseScaleBSize);
        l1TilingData_.scaleFactorA_ = std::min(
            static_cast<uint32_t>(leftL1sie / (l1TilingData_.depthKa_ * baseScaleASize)), l1TilingData_.scaleFactorA_);
    } else if (l1TilingData_.scaleFactorA_ > scaleInit && l1TilingData_.scaleFactorB_ > scaleInit) {
        leftL1sie -= (static_cast<uint64_t>(scaleInit) * l1TilingData_.depthKb_ * baseScaleBSize +
                      static_cast<uint64_t>(scaleInit) * l1TilingData_.depthKb_ * baseScaleASize);
        uint32_t scaleASec = std::min(static_cast<uint32_t>(leftL1sie / (l1TilingData_.depthKa_ * baseScaleASize)),
                                      l1TilingData_.scaleFactorA_ - scaleInit);
        uint32_t scaleBSec = std::min(static_cast<uint32_t>(leftL1sie / (l1TilingData_.depthKb_ * baseScaleBSize)),
                                      l1TilingData_.scaleFactorB_ - scaleInit);
        l1TilingData_.scaleFactorA_ = scaleASec >= scaleBSec ? (scaleASec + scaleInit) : scaleInit;
        l1TilingData_.scaleFactorB_ = scaleASec < scaleBSec ? (scaleBSec + scaleInit) : scaleInit;
    }
}

bool StreamkL1TilingCalculator::isA8W8GB() const
{
    // 检查是否符合A8W8GB量化场景
    return compileInfo_.npuArch == NpuArch::DAV_3510 && inputParams_.aDtype == ge::DT_INT8 &&
           inputParams_.bDtype == ge::DT_INT8 && inputParams_.perTokenScaleDtype == ge::DT_FLOAT &&
           inputParams_.scaleDtype == ge::DT_FLOAT && inputParams_.cDtype == ge::DT_BF16 &&
           ((inputParams_.hasBias && inputParams_.biasDtype == ge::DT_FLOAT) || !inputParams_.hasBias) &&
           inputParams_.isPerBlock;
}

} // namespace optiling
