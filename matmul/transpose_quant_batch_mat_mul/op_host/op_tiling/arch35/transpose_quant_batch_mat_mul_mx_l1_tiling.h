/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file transpose_quant_batch_mat_mul_mx_l1_tiling.h
 * \brief tqbmm MXFP8/MXFP4 的 L1 tiling，从 qbmm 基础模板
 *        (matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/) 简化迁移。
 *
 * 迁移来源（函数级对应关系）：
 *   CalcTqbmmMxL1Tiling      <- AdaptiveSlidingWindowMXBasicAPITiling::CalL1Tiling(:151-186)
 *                                + CalculateNBufferNum(:220-268) 主干
 *   CalcTqbmmMxDepth         <- L1TilingDataCalculator::GetDepthA1B1(l1_tiling_data_calculator.cpp:541-564)
 *   CalcTqbmmMxStepKs        <- L1TilingDataCalculator::CalStepKs(l1_tiling_data_calculator.cpp:348-396)
 *   CalcTqbmmMxScaleKL1      <- L1TilingDataCalculator::CalScaleFactors(l1_tiling_data_calculator.cpp:398-439)
 *   CalcTqbmmMxDbL0C         <- CalL1Tiling 的 dbL0c 三目(mx_basic_api_tiling.cpp:165-170)
 *                                + CheckBiasAndScale(adaptive_sliding_window_tiling.cpp:358-369)
 *   CalcTqbmmMxUsedL1Size    <- CalcUsedL1Size(mx_basic_api_tiling.cpp:368-389)
 *   GetTqbmmMxHalfFallback   <- GetHalfKFallbackScaleKL1(mx_basic_api_tiling.cpp:306-320)
 *   GetTqbmmMxFullCoverKL1   <- GetFullCoverScaleKL1IfPossible(mx_basic_api_tiling.cpp:322-333)
 *   CanTqbmmMxReduceStepK    <- CanReduceStepKToTwo(mx_basic_api_tiling.cpp:286-304)
 *
 * 相对 qbmm 删除的逻辑（tqbmm 用不到）：
 *   1. A 全载（isAFullLoad，tqbmm 无 FULL_LOAD_MODE=1 内核实例，batchC 也不受限为 1）
 *   2. 3-buffer 分支（qbmm 用 IsMxMte2Bound 带宽模型门控；tqbmm MVP 不接，只做 4->2 兜底）
 *   3. isTensorapiCapable 判断（tqbmm MX 恒为 TENSOR_LEVEL/Blaze）
 *   4. transA 分支（tqbmm perm_x1 恒 [1,0,2]，isATrans 恒 false）
 *   5. L0C 乒乓模板的 scaleKL1 收缩（AdjustScaleFactorForL0CPingpong，qbmm KERNELTYPE=9/10 专用）
 *   6. isPertoken（MX 恒非 pertoken，isUbQuant 只看 cDtype==BF16）
 *
 * 出参约定：tiling data 沿用 BatchMatMulV3TilingData 不新增字段，MX 模式下用
 *   matMulTilingData.kTailCnt（tqbmm 无 streamk 模板，该字段空闲）承载 scaleKL1，
 *   kernel 侧 transpose_quant_batch_mat_mul_mx.h 读 kTailCnt，0 表示退化为 kL1。
 */

#pragma once

#include <algorithm>
#include <cstdint>

#include "graph/types.h"

namespace optiling {
namespace transpose_quant_batch_mat_mul_advanced {

constexpr uint64_t TQBMM_MX_GROUP_SIZE = 32UL;
constexpr uint64_t TQBMM_MX_DIVISOR_SIZE = 64UL;
constexpr uint64_t TQBMM_MX_MULTI_BASE_SIZE = 2UL;
constexpr uint64_t TQBMM_MX_ALIGN_128B = 128UL;
constexpr uint64_t TQBMM_MX_ALIGN_256B = 256UL;
constexpr uint64_t TQBMM_MX_SCALE_K_ESTIMATE = 4096UL;
constexpr uint64_t TQBMM_MX_MAX_STEP_K = 4UL;
constexpr uint64_t TQBMM_MX_DOUBLE_BUFFER = 2UL;
constexpr uint64_t TQBMM_MX_FOUR_BUFFER = 4UL;
constexpr uint64_t TQBMM_MX_CUBE_BLOCK = 16UL;

struct TqbmmMxL1Params {
    uint64_t mSize = 0UL;
    uint64_t kSize = 0UL;
    uint64_t baseM = 0UL;
    uint64_t baseN = 0UL;
    uint64_t baseK = 0UL;
    ge::DataType aDtype = ge::DT_FLOAT8_E4M3FN;
    ge::DataType bDtype = ge::DT_FLOAT8_E4M3FN;
    ge::DataType scaleDtype = ge::DT_FLOAT8_E8M0;
    ge::DataType perTokenScaleDtype = ge::DT_FLOAT8_E8M0;
    ge::DataType biasDtype = ge::DT_FLOAT;
    ge::DataType cDtype = ge::DT_BF16;
    bool hasBias = false;
    bool transB = false;
    uint64_t l1Size = 0UL;
    uint64_t l0CSize = 0UL;
};

struct TqbmmMxL1Result {
    uint64_t baseM = 0UL;
    uint32_t stepKa = 1U;
    uint32_t stepKb = 1U;
    uint32_t depthA1 = 2U;
    uint32_t depthB1 = 2U;
    uint64_t scaleKL1 = 0UL;
    uint32_t nBufferNum = 2U;
    uint32_t dbL0C = 1U;
};

inline uint64_t TqbmmMxCeilDiv(uint64_t a, uint64_t b) { return (a + b - 1UL) / b; }

inline uint64_t TqbmmMxCeilAlign(uint64_t a, uint64_t b) { return TqbmmMxCeilDiv(a, b) * b; }

inline uint64_t TqbmmMxDataSize(uint64_t elemCnt, ge::DataType dtype)
{
    if (dtype == ge::DT_INT4 || dtype == ge::DT_FLOAT4_E2M1 || dtype == ge::DT_FLOAT4_E1M2) {
        return (elemCnt + 1UL) >> 1UL;
    }
    return elemCnt * static_cast<uint64_t>(ge::GetSizeByDataType(dtype));
}

inline uint64_t CalcTqbmmMxDepth(const TqbmmMxL1Params& p, uint64_t leftL1)
{
    const uint64_t baseABSize = TqbmmMxDataSize(p.baseM * p.baseK, p.aDtype) +
                                TqbmmMxDataSize(p.baseN * p.baseK, p.bDtype);
    const uint64_t baseScaleSize = TqbmmMxDataSize(p.baseM, p.perTokenScaleDtype) +
                                   TqbmmMxDataSize(p.baseN, p.scaleDtype);
    uint64_t scaleKL1 = std::min(p.kSize, TQBMM_MX_SCALE_K_ESTIMATE);
    uint64_t scaleL1Size = baseScaleSize * TqbmmMxCeilDiv(scaleKL1, TQBMM_MX_DIVISOR_SIZE) * TQBMM_MX_MULTI_BASE_SIZE *
                           TQBMM_MX_DOUBLE_BUFFER;
    uint64_t depth = 1UL;
    while (depth * baseABSize + scaleL1Size <= leftL1) {
        depth *= 2UL;
        const uint64_t kL1 = depth / TQBMM_MX_DOUBLE_BUFFER * p.baseK;
        if (kL1 > scaleKL1) {
            scaleKL1 = kL1;
            scaleL1Size = baseScaleSize * TqbmmMxCeilDiv(scaleKL1, TQBMM_MX_DIVISOR_SIZE) * TQBMM_MX_MULTI_BASE_SIZE *
                          TQBMM_MX_DOUBLE_BUFFER;
        }
    }
    return depth == 1UL ? depth : depth / 2UL;
}

inline void CalcTqbmmMxStepKs(const TqbmmMxL1Params& p, uint64_t depth, uint32_t& stepKa, uint32_t& stepKb,
                              uint32_t& depthA1, uint32_t& depthB1)
{
    uint64_t ka = std::max(depth / TQBMM_MX_DOUBLE_BUFFER, 1UL);
    uint64_t kb = ka;
    if (ka * p.baseK > p.kSize) {
        ka = TqbmmMxCeilDiv(p.kSize, p.baseK);
    }
    if (kb * p.baseK > p.kSize) {
        kb = TqbmmMxCeilDiv(p.kSize, p.baseK);
    }
    if (ka > kb) {
        ka = ka / kb * kb;
    }
    if (kb > ka) {
        kb = kb / ka * ka;
    }
    ka = std::min(ka, TQBMM_MX_MAX_STEP_K);
    kb = std::min(kb, TQBMM_MX_MAX_STEP_K);
    stepKa = static_cast<uint32_t>(ka);
    stepKb = static_cast<uint32_t>(kb);
    depthA1 = static_cast<uint32_t>(ka * TQBMM_MX_DOUBLE_BUFFER);
    depthB1 = static_cast<uint32_t>(kb * TQBMM_MX_DOUBLE_BUFFER);
}

inline uint64_t CalcTqbmmMxScaleKL1(const TqbmmMxL1Params& p, uint64_t leftL1, uint32_t stepKa, uint32_t stepKb,
                                    uint32_t depthA1, uint32_t depthB1)
{
    const uint64_t usedABSize = TqbmmMxDataSize(p.baseM * p.baseK, p.aDtype) * depthA1 +
                                TqbmmMxDataSize(p.baseN * p.baseK, p.bDtype) * depthB1;
    if (leftL1 <= usedABSize) {
        return 0UL;
    }
    const uint64_t leftAfterAB = leftL1 - usedABSize;
    const uint64_t kL1 = std::min(stepKa, stepKb) * p.baseK;
    if (kL1 == 0UL) {
        return 0UL;
    }
    const uint64_t scaleGroupL1Size = (TqbmmMxDataSize(p.baseM, p.perTokenScaleDtype) +
                                       TqbmmMxDataSize(p.baseN, p.scaleDtype)) *
                                      TQBMM_MX_MULTI_BASE_SIZE * TQBMM_MX_DOUBLE_BUFFER;
    const uint64_t maxScaleKL1ByL1 = leftAfterAB / scaleGroupL1Size * TQBMM_MX_DIVISOR_SIZE;
    const uint64_t maxScaleKL1 = TqbmmMxCeilAlign(p.kSize, kL1);
    uint64_t scaleKL1 = std::min(maxScaleKL1ByL1, maxScaleKL1);
    return scaleKL1 / kL1 * kL1;
}

inline uint32_t CalcTqbmmMxDbL0C(const TqbmmMxL1Params& p)
{
    constexpr uint32_t db = 2U;
    constexpr uint64_t maxBiasBaseN = 512UL;
    constexpr uint64_t maxScaleBaseN = 256UL;
    const bool isBiasInvalid = p.hasBias && p.biasDtype != ge::DT_BF16 && p.baseN > maxBiasBaseN;
    const bool isUbQuant = p.cDtype == ge::DT_BF16;
    const bool isScaleInvalid = !isUbQuant && p.baseN > maxScaleBaseN;
    const bool l0cEnough = p.baseM * p.baseN * 4UL * TQBMM_MX_DOUBLE_BUFFER <= p.l0CSize;
    return (l0cEnough && !isBiasInvalid && !isScaleInvalid) ? db : 1U;
}

inline uint64_t CalcTqbmmMxUsedL1Size(const TqbmmMxL1Params& p, uint64_t kL1, uint64_t scaleKL1, uint32_t l1BufferNum)
{
    uint64_t usedL1Size = TqbmmMxDataSize(p.baseN * kL1, p.bDtype) * l1BufferNum;
    usedL1Size += TqbmmMxDataSize(p.baseN * TqbmmMxCeilDiv(scaleKL1, TQBMM_MX_GROUP_SIZE), p.scaleDtype) *
                  TQBMM_MX_DOUBLE_BUFFER;
    if (p.hasBias) {
        usedL1Size += TqbmmMxDataSize(p.baseN, p.biasDtype) * TQBMM_MX_DOUBLE_BUFFER;
    }
    usedL1Size += TqbmmMxDataSize(p.baseM * kL1, p.aDtype) * l1BufferNum;
    usedL1Size += TqbmmMxDataSize(p.baseM * TqbmmMxCeilDiv(scaleKL1, TQBMM_MX_GROUP_SIZE), p.perTokenScaleDtype) *
                  TQBMM_MX_DOUBLE_BUFFER;
    return usedL1Size;
}

inline uint64_t GetTqbmmMxHalfFallback(const TqbmmMxL1Params& p, uint64_t scaleKL1Init, uint64_t kL1)
{
    uint64_t scaleKL1 = scaleKL1Init;
    if (scaleKL1 % TQBMM_MX_SCALE_K_ESTIMATE == 0UL) {
        return scaleKL1;
    }
    const uint64_t halfK = TqbmmMxCeilDiv(p.kSize, 2UL);
    if (scaleKL1 > halfK && scaleKL1 < p.kSize) {
        const uint64_t adjusted = TqbmmMxCeilAlign(halfK, kL1);
        scaleKL1 = adjusted < scaleKL1 ? adjusted : scaleKL1;
    }
    return scaleKL1;
}

inline uint64_t GetTqbmmMxFullCoverKL1(const TqbmmMxL1Params& p, uint64_t kL1, uint64_t scaleKL1, uint32_t l1BufferNum)
{
    const uint64_t fullCover = TqbmmMxCeilAlign(p.kSize, kL1);
    if (fullCover <= scaleKL1) {
        return scaleKL1;
    }
    return CalcTqbmmMxUsedL1Size(p, kL1, fullCover, l1BufferNum) <= p.l1Size ? fullCover : scaleKL1;
}

inline bool CanTqbmmMxReduceStepK(const TqbmmMxL1Params& p, uint64_t stepKTwoKL1)
{
    const bool isAInnerKAligned = TqbmmMxDataSize(p.kSize, p.aDtype) % TQBMM_MX_ALIGN_128B == 0UL;
    const bool isBInnerKAligned = !p.transB || TqbmmMxDataSize(p.kSize, p.bDtype) % TQBMM_MX_ALIGN_128B == 0UL;
    const bool isStepKTwoAAligned = TqbmmMxDataSize(stepKTwoKL1, p.aDtype) % TQBMM_MX_ALIGN_256B == 0UL;
    const bool isStepKTwoBAligned = !p.transB || TqbmmMxDataSize(stepKTwoKL1, p.bDtype) % TQBMM_MX_ALIGN_256B == 0UL;
    return isAInnerKAligned && isBInnerKAligned && isStepKTwoAAligned && isStepKTwoBAligned;
}

inline TqbmmMxL1Result CalcTqbmmMxL1Tiling(const TqbmmMxL1Params& p)
{
    TqbmmMxL1Result res;
    res.baseM = std::min(p.baseM, TqbmmMxCeilAlign(p.mSize, TQBMM_MX_CUBE_BLOCK));

    TqbmmMxL1Params aligned = p;
    aligned.baseM = res.baseM;
    res.dbL0C = CalcTqbmmMxDbL0C(aligned);

    uint64_t leftL1 = aligned.l1Size;
    if (aligned.hasBias) {
        leftL1 -= TqbmmMxDataSize(aligned.baseN, aligned.biasDtype) * TQBMM_MX_DOUBLE_BUFFER;
    }
    const uint64_t depth = CalcTqbmmMxDepth(aligned, leftL1);
    CalcTqbmmMxStepKs(aligned, depth, res.stepKa, res.stepKb, res.depthA1, res.depthB1);
    const uint64_t scaleKL1Init = CalcTqbmmMxScaleKL1(aligned, leftL1, res.stepKa, res.stepKb, res.depthA1,
                                                      res.depthB1);

    const uint64_t stepK = std::min(res.stepKa, res.stepKb);
    const uint64_t currentKL1 = stepK * aligned.baseK;
    uint64_t currentScaleKL1 = GetTqbmmMxHalfFallback(aligned, scaleKL1Init, currentKL1);
    if (CalcTqbmmMxUsedL1Size(aligned, currentKL1, currentScaleKL1, TQBMM_MX_FOUR_BUFFER) <= aligned.l1Size) {
        res.scaleKL1 = GetTqbmmMxFullCoverKL1(aligned, currentKL1, currentScaleKL1, TQBMM_MX_FOUR_BUFFER);
        res.nBufferNum = TQBMM_MX_FOUR_BUFFER;
        return res;
    }

    const uint64_t stepKTwoKL1 = 2UL * aligned.baseK;
    const bool canReduceStepK = currentKL1 * TQBMM_MX_DOUBLE_BUFFER < aligned.kSize && (stepK == 3UL || stepK == 4UL) &&
                                CanTqbmmMxReduceStepK(aligned, stepKTwoKL1);
    if (canReduceStepK) {
        const uint64_t twoScaleKL1 = GetTqbmmMxHalfFallback(aligned, scaleKL1Init, stepKTwoKL1);
        if (CalcTqbmmMxUsedL1Size(aligned, stepKTwoKL1, twoScaleKL1, TQBMM_MX_FOUR_BUFFER) <= aligned.l1Size) {
            res.stepKa = static_cast<uint32_t>(stepKTwoKL1 / aligned.baseK);
            res.stepKb = res.stepKa;
            res.depthA1 = static_cast<uint32_t>(res.stepKa * TQBMM_MX_DOUBLE_BUFFER);
            res.depthB1 = res.depthA1;
            res.scaleKL1 = GetTqbmmMxFullCoverKL1(aligned, stepKTwoKL1, twoScaleKL1, TQBMM_MX_FOUR_BUFFER);
            res.nBufferNum = TQBMM_MX_FOUR_BUFFER;
            return res;
        }
    }

    res.scaleKL1 = currentScaleKL1;
    res.nBufferNum = 2U;
    return res;
}
} // namespace transpose_quant_batch_mat_mul_advanced
} // namespace optiling
