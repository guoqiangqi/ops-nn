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
 * \file qbmm_streamk_tiling.cpp
 * \brief
 */
#include "qbmm_streamk_tiling.h"

#include <algorithm>
#include <cstdio>
#include <vector>

#include "base_block_calculator.h"
#include "common/op_host/op_tiling/tiling_type.h"
#include "error_util.h"
#include "l1_tiling_data_calculator.h"
#include "log/log.h"
#include "op_host/tiling_templates_registry.h"
#include "quant_batch_matmul_v3_tiling_strategy.h"

using namespace QuantBatchMatmulV3Arch35TilingKey;

namespace {
constexpr uint64_t BASIC_BLOCK_SIZE_256 = 256UL;
constexpr uint64_t BASIC_BLOCK_K_128_BYTE = 128UL;
constexpr uint64_t BASIC_BLOCK_K_256_BYTE = 256UL;
constexpr uint64_t STREAM_K_MIN_K_THRESHOLD = 8192UL;
constexpr uint64_t MX_GROUP_SIZE = 32UL;
constexpr uint64_t RPC_WORKSIZE = 16UL;
constexpr uint32_t DATA_SIZE_L0C = 4U;
constexpr uint32_t DB_SIZE = 2U;
constexpr uint32_t NUM_HALF = 2U;
constexpr uint32_t NUM_THREE = 3U;
constexpr uint32_t L1_TWO_BUFFER = 2U;
constexpr uint32_t L1_FOUR_BUFFER = 4U;
constexpr uint32_t SCALER_FACTOR_MIN = 1U;
constexpr uint32_t SCALER_FACTOR_MAX = 127U;
constexpr uint64_t CUBE_BLOCK = 16UL;
constexpr uint64_t L1_ALIGN_SIZE = 32UL;
constexpr uint64_t L2_ALIGN_SIZE = 128UL;
constexpr uint64_t CUBE_REDUCE_BLOCK = 32UL;
constexpr uint64_t MXFP_DIVISOR_SIZE = 64UL;
constexpr uint64_t BENEFIT_MIN_K_THRESHOLD = 4096UL;
constexpr uint64_t BENEFIT_MTE2_MIN_SAVED_BYTES = 2UL * 1024UL * 1024UL;
constexpr uint64_t BENEFIT_SYNC_COST_BYTES = 2UL * 1024UL * 1024UL;
constexpr uint64_t BENEFIT_MTE2_MIN_SAVED_PERMILLE = 300UL;
constexpr uint64_t BENEFIT_MTE2_EXTRA_WEIGHT_NUM = 5UL;
constexpr uint64_t BENEFIT_MTE2_EXTRA_WEIGHT_DEN = 4UL;
constexpr uint64_t BENEFIT_MTE2_SAFETY_MARGIN_PERMILLE = 80UL;

const std::vector<int32_t> supportedNpuArch = {static_cast<int32_t>(NpuArch::DAV_3510)};
constexpr int32_t TILING_PRIORITY = optiling::strategy::MX_STREAMK;

uint64_t SafeCeilDiv(uint64_t value, uint64_t factor)
{
    return factor == 0UL ? 0UL : ops::CeilDiv(value, factor);
}

uint64_t CalcPermille(uint64_t numerator, uint64_t denominator)
{
    if (denominator == 0UL) {
        return 0UL;
    }
    return numerator * 1000UL / denominator;
}

uint64_t GetDtypeBytes(ge::DataType dtype)
{
    if (dtype == ge::DT_INT4 || dtype == ge::DT_FLOAT4_E2M1 || dtype == ge::DT_FLOAT4_E1M2) {
        return 1UL;
    }
    return static_cast<uint64_t>(ge::GetSizeByDataType(dtype));
}

uint64_t GetShapeWithDataTypeLocal(uint64_t size, ge::DataType dtype)
{
    if (dtype == ge::DT_INT4 || dtype == ge::DT_FLOAT4_E2M1 || dtype == ge::DT_FLOAT4_E1M2) {
        return size + size;
    }
    uint64_t dtypeSize = GetDtypeBytes(dtype);
    return dtypeSize == 0UL ? 0UL : size / dtypeSize;
}

uint64_t GetBenefitBaseMAlign(const optiling::QuantBatchMatmulInfo& inputParams)
{
    return inputParams.transA ? GetShapeWithDataTypeLocal(L1_ALIGN_SIZE, inputParams.aDtype) : CUBE_BLOCK;
}

uint64_t GetBenefitBaseNAlign(const optiling::QuantBatchMatmulInfo& inputParams)
{
    return inputParams.transB ? CUBE_BLOCK : GetShapeWithDataTypeLocal(L1_ALIGN_SIZE, inputParams.bDtype);
}

uint64_t GetBenefitBaseKAlign(const optiling::QuantBatchMatmulInfo& inputParams)
{
    return inputParams.isMxPerGroup ? MXFP_DIVISOR_SIZE : GetShapeWithDataTypeLocal(CUBE_REDUCE_BLOCK,
                                                                                    inputParams.aDtype);
}

std::vector<uint64_t> BuildBaseCandidates(uint64_t shape, uint64_t align, uint64_t coreNum)
{
    std::vector<uint64_t> bases;
    if (shape == 0UL || align == 0UL || coreNum == 0UL) {
        return bases;
    }
    uint64_t shapeAlign = ops::CeilAlign(shape, align);
    auto addBase = [&bases, shapeAlign](uint64_t base) {
        if (base != 0UL && base <= shapeAlign) {
            bases.push_back(base);
        }
    };
    addBase(ops::CeilAlign(std::min(shape, BASIC_BLOCK_SIZE_256), align));
    addBase(align);
    for (uint64_t tileCnt = 1UL; tileCnt <= coreNum; ++tileCnt) {
        addBase(ops::CeilAlign(SafeCeilDiv(shape, tileCnt), align));
    }
    std::sort(bases.begin(), bases.end());
    bases.erase(std::unique(bases.begin(), bases.end()), bases.end());
    return bases;
}

struct BenefitCandidate {
    uint64_t baseM = 0UL;
    uint64_t baseN = 0UL;
    uint64_t baseK = 0UL;
    uint64_t mCnt = 0UL;
    uint64_t nCnt = 0UL;
    uint64_t mnCnt = 0UL;
    uint64_t singleCoreK = 0UL;
    uint64_t streamKCnt = 1UL;
    uint64_t splitK = 1UL;
    uint64_t mte2Bytes = 0UL;
};

struct AswtShadowInfo {
    uint64_t baseM = 0UL;
    uint64_t baseN = 0UL;
    uint64_t baseK = 0UL;
    uint64_t mCnt = 0UL;
    uint64_t nCnt = 0UL;
    uint64_t mnCnt = 0UL;
    uint64_t tailMnCnt = 0UL;
    uint64_t totalWinCnt = 0UL;
    uint64_t mBaseTail = 0UL;
    uint64_t nBaseTail = 0UL;
    uint64_t mte2Bytes = 0UL;
};

uint64_t EstimateMte2Bytes(const optiling::QuantBatchMatmulInfo& inputParams, uint64_t mCnt, uint64_t nCnt)
{
    uint64_t dtypeABytes = GetDtypeBytes(inputParams.aDtype);
    uint64_t dtypeBBytes = GetDtypeBytes(inputParams.bDtype);
    uint64_t scaleBytes = GetDtypeBytes(inputParams.scaleDtype);
    uint64_t pertokenScaleBytes = GetDtypeBytes(inputParams.perTokenScaleDtype);
    if (dtypeABytes == 0UL || dtypeBBytes == 0UL || scaleBytes == 0UL || pertokenScaleBytes == 0UL) {
        return 0UL;
    }

    uint64_t scaleK = SafeCeilDiv(inputParams.kSize, MX_GROUP_SIZE) * DB_SIZE;
    uint64_t aDataBytes = nCnt * inputParams.mSize * inputParams.kSize * dtypeABytes;
    uint64_t bDataBytes = mCnt * inputParams.nSize * inputParams.kSize * dtypeBBytes;
    uint64_t aScaleBytes = nCnt * inputParams.mSize * scaleK * pertokenScaleBytes;
    uint64_t bScaleBytes = mCnt * inputParams.nSize * scaleK * scaleBytes;
    return aDataBytes + bDataBytes + aScaleBytes + bScaleBytes;
}

bool CalcAswtShadowInfo(const optiling::QuantBatchMatmulInfo& inputParams,
                        const optiling::QuantBatchMatmulV3CompileInfo& compileInfo, AswtShadowInfo& info)
{
    if (compileInfo.aicNum == 0UL) {
        return false;
    }

    optiling::BaseBlockMode mode = compileInfo.supportMmadS8S4 ? optiling::BaseBlockMode::MMAD_S8S4 :
                                                                 optiling::BaseBlockMode::DEFAULT;
    optiling::BaseBlockCalculator calculator(inputParams, compileInfo, 1UL);
    if (!calculator.Compute(mode)) {
        return false;
    }

    const optiling::BaseBlockRes& baseBlockRes = calculator.GetOutput();
    if (baseBlockRes.baseM == 0UL || baseBlockRes.baseN == 0UL) {
        return false;
    }

    info.baseM = baseBlockRes.baseM;
    info.baseN = baseBlockRes.baseN;
    info.baseK = baseBlockRes.baseK;
    info.mCnt = SafeCeilDiv(inputParams.mSize, info.baseM);
    info.nCnt = SafeCeilDiv(inputParams.nSize, info.baseN);
    info.mnCnt = info.mCnt * info.nCnt;
    info.tailMnCnt = info.mnCnt % compileInfo.aicNum;
    info.totalWinCnt = SafeCeilDiv(info.mnCnt, compileInfo.aicNum);
    info.mBaseTail = inputParams.mSize % info.baseM;
    info.nBaseTail = inputParams.nSize % info.baseN;
    info.mte2Bytes = EstimateMte2Bytes(inputParams, info.mCnt, info.nCnt);
    return info.mnCnt != 0UL;
}

bool BuildBenefitCandidate(const optiling::QuantBatchMatmulInfo& inputParams,
                           const optiling::QuantBatchMatmulV3CompileInfo& compileInfo, uint64_t baseM,
                           uint64_t baseN, BenefitCandidate& candidate)
{
    if (baseM == 0UL || baseN == 0UL || compileInfo.aicNum == 0UL) {
        return false;
    }
    uint64_t baseKAlign = GetBenefitBaseKAlign(inputParams);
    if (baseKAlign == 0UL || EstimateMte2Bytes(inputParams, 1UL, 1UL) == 0UL) {
        return false;
    }

    uint64_t kValueMax = GetShapeWithDataTypeLocal(compileInfo.l0aSize / DB_SIZE, inputParams.aDtype) /
                         std::max(baseM, baseN);
    kValueMax = ops::FloorAlign(kValueMax, baseKAlign);
    if (kValueMax < baseKAlign) {
        return false;
    }

    uint64_t kValueAlign = ops::CeilAlign(inputParams.kSize, baseKAlign);
    candidate.baseM = baseM;
    candidate.baseN = baseN;
    candidate.baseK = std::min(kValueAlign, kValueMax);
    candidate.mCnt = SafeCeilDiv(inputParams.mSize, baseM);
    candidate.nCnt = SafeCeilDiv(inputParams.nSize, baseN);
    candidate.mnCnt = inputParams.batchC * candidate.mCnt * candidate.nCnt;
    candidate.singleCoreK = inputParams.kSize;
    candidate.streamKCnt = 1UL;
    candidate.splitK = 1UL;
    candidate.mte2Bytes = EstimateMte2Bytes(inputParams, candidate.mCnt, candidate.nCnt);
    return candidate.mnCnt != 0UL;
}

bool BuildActualStreamKCandidate(const optiling::QuantBatchMatmulInfo& inputParams,
                                 const optiling::QuantBatchMatmulV3CompileInfo& compileInfo,
                                 BenefitCandidate& candidate)
{
    uint64_t coreNum = compileInfo.aicNum;
    uint64_t baseMAlign = GetBenefitBaseMAlign(inputParams);
    uint64_t baseNAlign = GetBenefitBaseNAlign(inputParams);
    uint64_t baseKAlign = GetBenefitBaseKAlign(inputParams);
    if (coreNum == 0UL || baseMAlign == 0UL || baseNAlign == 0UL || baseKAlign == 0UL) {
        return false;
    }

    uint64_t baseM = ops::CeilAlign(std::min(inputParams.mSize, BASIC_BLOCK_SIZE_256), baseMAlign);
    uint64_t baseN = ops::CeilAlign(std::min(inputParams.nSize, BASIC_BLOCK_SIZE_256), baseNAlign);
    uint64_t mCnt = SafeCeilDiv(inputParams.mSize, baseM);
    uint64_t nCnt = SafeCeilDiv(inputParams.nSize, baseN);
    uint64_t mnCnt = inputParams.batchC * mCnt * nCnt;
    uint64_t streamKCnt = 1UL;
    uint64_t singleCoreK = inputParams.kSize;
    if (mnCnt == 0UL) {
        return false;
    }

    if (mnCnt <= coreNum / NUM_HALF) {
        if (mCnt > coreNum / NUM_THREE && mCnt < coreNum / NUM_HALF) {
            mCnt = coreNum / NUM_HALF;
        }
        if (nCnt > coreNum / NUM_THREE && nCnt < coreNum / NUM_HALF) {
            nCnt = coreNum / NUM_HALF;
        }
        baseM = ops::CeilAlign(SafeCeilDiv(inputParams.mSize, mCnt), baseMAlign);
        baseN = ops::CeilAlign(SafeCeilDiv(inputParams.nSize, nCnt), baseNAlign);
        mnCnt = inputParams.batchC * mCnt * nCnt;
        if (mnCnt == 0UL) {
            return false;
        }
        streamKCnt = std::max(coreNum / mnCnt, 1UL);
        singleCoreK = SafeCeilDiv(inputParams.kSize, streamKCnt);
    } else {
        uint64_t tailMnCnt = mnCnt % coreNum;
        if (tailMnCnt == 0UL) {
            streamKCnt = 1UL;
            singleCoreK = inputParams.kSize;
        } else {
            streamKCnt = std::max(coreNum / tailMnCnt, 1UL);
            singleCoreK = SafeCeilDiv(inputParams.kSize, streamKCnt);
            streamKCnt = SafeCeilDiv(inputParams.kSize, singleCoreK);
        }
    }

    singleCoreK = ops::CeilAlign(singleCoreK, baseKAlign);
    uint64_t kValueMax = GetShapeWithDataTypeLocal(compileInfo.l0aSize / DB_SIZE, inputParams.aDtype) /
                         std::max(baseM, baseN);
    kValueMax = ops::FloorAlign(kValueMax, baseKAlign);
    if (kValueMax < baseKAlign) {
        return false;
    }

    if (!BuildBenefitCandidate(inputParams, compileInfo, baseM, baseN, candidate)) {
        return false;
    }

    candidate.mCnt = mCnt;
    candidate.nCnt = nCnt;
    candidate.mnCnt = inputParams.batchC * candidate.mCnt * candidate.nCnt;
    candidate.streamKCnt = streamKCnt;
    candidate.singleCoreK = singleCoreK;
    candidate.splitK = std::max(SafeCeilDiv(inputParams.kSize, singleCoreK), 1UL);
    candidate.baseK = std::min(std::min(singleCoreK, kValueMax), ops::CeilAlign(inputParams.kSize, baseKAlign));
    candidate.mte2Bytes = EstimateMte2Bytes(inputParams, candidate.mCnt, candidate.nCnt);
    return candidate.mnCnt != 0UL && candidate.baseK != 0UL;
}

struct BenefitExtraCost {
    uint64_t workspaceBytes = 0UL;
    uint64_t reduceBytes = 0UL;
    uint64_t syncBytes = 0UL;
    uint64_t transposeBytes = 0UL;
    uint64_t totalBytes = 0UL;
};

BenefitExtraCost EstimateStreamKExtraBytes(const BenefitCandidate& candidate,
                                           const optiling::QuantBatchMatmulInfo& inputParams)
{
    BenefitExtraCost cost;
    uint64_t workspaceTileBytes = candidate.baseM * candidate.baseN * DATA_SIZE_L0C;
    cost.workspaceBytes = candidate.mnCnt * candidate.splitK * workspaceTileBytes * DB_SIZE;
    cost.reduceBytes = candidate.mnCnt * (candidate.splitK > 1UL ? candidate.splitK - 1UL : 0UL) *
                       workspaceTileBytes;
    cost.syncBytes = BENEFIT_SYNC_COST_BYTES;
    cost.transposeBytes = inputParams.transB ? candidate.mnCnt * candidate.splitK * workspaceTileBytes : 0UL;
    cost.totalBytes = cost.workspaceBytes + cost.reduceBytes + cost.syncBytes + cost.transposeBytes;
    return cost;
}

struct BenefitGateEval {
    bool admit = false;
    const char* reason = "reject";
    uint64_t aswtBaseM = 0UL;
    uint64_t aswtBaseN = 0UL;
    uint64_t aswtMnCnt = 0UL;
    uint64_t aswtMte2Bytes = 0UL;
    uint64_t skBaseM = 0UL;
    uint64_t skBaseN = 0UL;
    uint64_t skBaseK = 0UL;
    uint64_t skMnCnt = 0UL;
    uint64_t skSingleCoreK = 0UL;
    uint64_t skSplitK = 1UL;
    uint64_t skMte2Bytes = 0UL;
    uint64_t savedMte2Bytes = 0UL;
    uint64_t extraBytes = 0UL;
    uint64_t workspaceExtraBytes = 0UL;
    uint64_t reduceExtraBytes = 0UL;
    uint64_t syncExtraBytes = 0UL;
    uint64_t transposeExtraBytes = 0UL;
    uint64_t requiredSavedBytes = 0UL;
    uint64_t savedMte2Permille = 0UL;
    uint64_t extraCostPermille = 0UL;
    uint64_t requiredSavedPermille = 0UL;
    uint64_t aswtUtilPermille = 0UL;
    uint64_t skUtilPermille = 0UL;
    uint64_t aswtMCnt = 0UL;
    uint64_t aswtNCnt = 0UL;
    uint64_t aswtTailMnCnt = 0UL;
    uint64_t aswtTotalWinCnt = 0UL;
    uint64_t aswtMBaseTail = 0UL;
    uint64_t aswtNBaseTail = 0UL;
};

BenefitGateEval EvaluateStreamKBenefitGate(const optiling::QuantBatchMatmulInfo& inputParams,
                                           const optiling::QuantBatchMatmulV3CompileInfo& compileInfo)
{
    BenefitGateEval eval;
    uint64_t coreNum = compileInfo.aicNum;
    uint64_t baseMAlign = GetBenefitBaseMAlign(inputParams);
    uint64_t baseNAlign = GetBenefitBaseNAlign(inputParams);
    if (coreNum == 0UL || baseMAlign == 0UL || baseNAlign == 0UL) {
        eval.reason = "invalid_basic_param";
        return eval;
    }

    std::vector<uint64_t> baseMCandidates = BuildBaseCandidates(inputParams.mSize, baseMAlign, coreNum);
    std::vector<uint64_t> baseNCandidates = BuildBaseCandidates(inputParams.nSize, baseNAlign, coreNum);
    BenefitCandidate bestAswtUtil;
    BenefitCandidate bestAswtFullMte2;
    BenefitCandidate actualSk;
    AswtShadowInfo aswtShadow;
    bool hasAswtUtil = false;
    bool hasAswtFullMte2 = false;
    bool hasActualSk = BuildActualStreamKCandidate(inputParams, compileInfo, actualSk);
    bool hasAswtShadow = CalcAswtShadowInfo(inputParams, compileInfo, aswtShadow);
    uint64_t bestAswtUtilSlots = 0UL;

    for (uint64_t baseM : baseMCandidates) {
        for (uint64_t baseN : baseNCandidates) {
            BenefitCandidate candidate;
            if (!BuildBenefitCandidate(inputParams, compileInfo, baseM, baseN, candidate)) {
                continue;
            }

            uint64_t utilSlots = std::min(candidate.mnCnt, coreNum);
            if (!hasAswtUtil || utilSlots > bestAswtUtilSlots ||
                (utilSlots == bestAswtUtilSlots && candidate.mte2Bytes < bestAswtUtil.mte2Bytes)) {
                bestAswtUtil = candidate;
                bestAswtUtilSlots = utilSlots;
                hasAswtUtil = true;
            }

            if (candidate.mnCnt >= coreNum &&
                (!hasAswtFullMte2 || candidate.mte2Bytes < bestAswtFullMte2.mte2Bytes)) {
                bestAswtFullMte2 = candidate;
                hasAswtFullMte2 = true;
            }

        }
    }

    if (!hasAswtUtil) {
        eval.reason = "no_legal_aswt_candidate";
        return eval;
    }

    eval.aswtBaseM = bestAswtUtil.baseM;
    eval.aswtBaseN = bestAswtUtil.baseN;
    eval.aswtMnCnt = bestAswtUtil.mnCnt;
    eval.aswtMte2Bytes = bestAswtUtil.mte2Bytes;
    eval.aswtUtilPermille = bestAswtUtilSlots * 1000UL / coreNum;
    if (hasAswtShadow) {
        eval.aswtBaseM = aswtShadow.baseM;
        eval.aswtBaseN = aswtShadow.baseN;
        eval.aswtMnCnt = aswtShadow.mnCnt;
        eval.aswtMte2Bytes = aswtShadow.mte2Bytes;
        eval.aswtUtilPermille = std::min(aswtShadow.mnCnt, coreNum) * 1000UL / coreNum;
        eval.aswtMCnt = aswtShadow.mCnt;
        eval.aswtNCnt = aswtShadow.nCnt;
        eval.aswtTailMnCnt = aswtShadow.tailMnCnt;
        eval.aswtTotalWinCnt = aswtShadow.totalWinCnt;
        eval.aswtMBaseTail = aswtShadow.mBaseTail;
        eval.aswtNBaseTail = aswtShadow.nBaseTail;
    }
    if (hasActualSk) {
        BenefitExtraCost extraCost = EstimateStreamKExtraBytes(actualSk, inputParams);
        eval.skBaseM = actualSk.baseM;
        eval.skBaseN = actualSk.baseN;
        eval.skBaseK = actualSk.baseK;
        eval.skMnCnt = actualSk.mnCnt;
        eval.skSingleCoreK = actualSk.singleCoreK;
        eval.skSplitK = actualSk.splitK;
        eval.skMte2Bytes = actualSk.mte2Bytes;
        eval.extraBytes = extraCost.totalBytes;
        eval.workspaceExtraBytes = extraCost.workspaceBytes;
        eval.reduceExtraBytes = extraCost.reduceBytes;
        eval.syncExtraBytes = extraCost.syncBytes;
        eval.transposeExtraBytes = extraCost.transposeBytes;
        eval.skUtilPermille = std::min(actualSk.mnCnt * actualSk.splitK, coreNum) * 1000UL / coreNum;
    }

    if (bestAswtUtilSlots < coreNum) {
        if (!hasActualSk) {
            eval.reason = "small_mn_no_sk_fill";
            return eval;
        }
        bool scheduleGainEnough = inputParams.kSize >= BENEFIT_MIN_K_THRESHOLD &&
                                  actualSk.mnCnt * actualSk.splitK >= coreNum;
        eval.admit = scheduleGainEnough;
        eval.reason = eval.admit ? "small_mn_core_fill" : "small_mn_extra_cost";
        return eval;
    }

    if (!hasAswtFullMte2 || !hasActualSk) {
        eval.reason = "mte2_no_full_core_pair";
        return eval;
    }

    if (hasAswtShadow) {
        bool hasResidueTail = aswtShadow.mnCnt > coreNum && aswtShadow.tailMnCnt > 0UL;
        bool isPureScheduleTail = aswtShadow.mBaseTail == 0UL && aswtShadow.nBaseTail == 0UL &&
                                  aswtShadow.totalWinCnt > 1UL;
        bool canStreamKSplitTail = actualSk.splitK > 1UL && actualSk.mnCnt == aswtShadow.mnCnt &&
                                   actualSk.baseM == aswtShadow.baseM && actualSk.baseN == aswtShadow.baseN &&
                                   actualSk.mnCnt * actualSk.splitK >= coreNum;
        bool scheduleGainEnough = inputParams.kSize >= BENEFIT_MIN_K_THRESHOLD;
        if (hasResidueTail && isPureScheduleTail && canStreamKSplitTail && scheduleGainEnough) {
            eval.admit = true;
            eval.reason = "aswt_residue_tail_saving";
            return eval;
        }
    }

    eval.aswtBaseM = bestAswtFullMte2.baseM;
    eval.aswtBaseN = bestAswtFullMte2.baseN;
    eval.aswtMnCnt = bestAswtFullMte2.mnCnt;
    eval.aswtMte2Bytes = bestAswtFullMte2.mte2Bytes;
    eval.savedMte2Bytes = bestAswtFullMte2.mte2Bytes > actualSk.mte2Bytes ?
                              bestAswtFullMte2.mte2Bytes - actualSk.mte2Bytes :
                              0UL;
    eval.savedMte2Permille = CalcPermille(eval.savedMte2Bytes, eval.aswtMte2Bytes);
    eval.extraCostPermille = CalcPermille(eval.extraBytes, eval.aswtMte2Bytes);
    eval.requiredSavedPermille =
        eval.extraCostPermille * BENEFIT_MTE2_EXTRA_WEIGHT_NUM / BENEFIT_MTE2_EXTRA_WEIGHT_DEN +
        BENEFIT_MTE2_SAFETY_MARGIN_PERMILLE;
    eval.requiredSavedBytes =
        std::max(BENEFIT_MTE2_MIN_SAVED_BYTES, eval.aswtMte2Bytes * eval.requiredSavedPermille / 1000UL);
    if (actualSk.splitK == 1UL) {
        eval.admit = false;
        eval.reason = "mte2_no_splitk";
        return eval;
    }
    eval.admit = eval.savedMte2Bytes >= BENEFIT_MTE2_MIN_SAVED_BYTES &&
                 eval.savedMte2Permille >= BENEFIT_MTE2_MIN_SAVED_PERMILLE &&
                 eval.savedMte2Permille >= eval.requiredSavedPermille;
    eval.reason = eval.admit ? "mte2_reuse_saving" : "mte2_extra_cost";
    return eval;
}
} // namespace

namespace optiling {

QBMMV3StreamKTiling::QBMMV3StreamKTiling(gert::TilingContext* context)
    : QuantBatchMatmulV3TilingBase(context, false), tilingData_(tilingDataSelf_)
{
    Reset();
}

void QBMMV3StreamKTiling::Reset()
{
    isBf16Opt_ = false;
    isUbQuant_ = false;
    kL1_ = 1UL;
    scaleKL1_ = 1UL;
    if (!isTilingOut_) {
        tilingData_ = DequantBmm::QuantBatchMatmulV3StreamKBasicAPITilingData();
        if (context_ != nullptr && context_->GetRawTilingData() != nullptr &&
            context_->GetRawTilingData()->GetData() != nullptr) {
            (void)memset_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(), 0,
                           context_->GetRawTilingData()->GetCapacity());
        }
    }
}

ge::graphStatus QBMMV3StreamKTiling::GetPlatformInfo()
{
    OP_LOGE_IF(!SetPlatformInfoForTiling(), ge::GRAPH_FAILED, inputParams_.opName, "SetPlatformInfo failed.");
    OP_TILING_CHECK(
        aicoreParams_.aicNum == 0UL || aicoreParams_.l1Size == 0UL || aicoreParams_.l0cSize == 0UL,
        CUBE_INNER_ERR_REPORT(
            inputParams_.opName, "CoreNum/L1Size/L0cSize should not be 0. CoreNum: %lu, L1Size: %lu, L0cSize: %lu.",
            aicoreParams_.aicNum, aicoreParams_.l1Size, aicoreParams_.l0cSize),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QBMMV3StreamKTiling::GetShapeAttrsInfo()
{
    inputParams_.Reset();
    tilingDataSize_ = sizeof(DequantBmm::QuantBatchMatmulV3StreamKBasicAPITilingData);
    return QuantBatchMatmulV3TilingBase::GetShapeAttrsInfo();
}

bool QBMMV3StreamKTiling::CheckDtype() const
{
    return QuantBatchMatMulV3TilingUtil::CheckDtype(context_, inputParams_, compileInfo_);
}

bool QBMMV3StreamKTiling::CheckShape(const std::vector<gert::Shape*>& mandatoryShape,
                                    const gert::StorageShape* biasShape,
                                    const gert::StorageShape* pertokenShape,
                                    const std::vector<int64_t>& dimValueOfMKN) const
{
    return QuantBatchMatMulV3TilingUtil::CheckShape(
        context_, inputParams_, compileInfo_, mandatoryShape, biasShape, pertokenShape, dimValueOfMKN);
}

bool QBMMV3StreamKTiling::IsMxInput() const
{
    bool isMxfp8 = (inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.aDtype == ge::DT_FLOAT8_E5M2) &&
                   (inputParams_.bDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.bDtype == ge::DT_FLOAT8_E5M2) &&
                   inputParams_.isMxPerGroup;
    bool isMxfp4 = inputParams_.isMxPerGroup && inputParams_.aDtype == ge::DT_FLOAT4_E2M1 &&
                   inputParams_.bDtype == ge::DT_FLOAT4_E2M1;
    return isMxfp8 || isMxfp4;
}

bool QBMMV3StreamKTiling::CheckStreamKSKTiling() const
{
    uint64_t dtypeSize = static_cast<uint64_t>(ge::GetSizeByDataType(inputParams_.aDtype));
    if (inputParams_.aDtype == ge::DT_FLOAT4_E2M1 || inputParams_.aDtype == ge::DT_FLOAT4_E1M2) {
        dtypeSize = 1UL;
    }
    OP_TILING_CHECK(dtypeSize == 0UL, CUBE_INNER_ERR_REPORT(inputParams_.opName, "Invalid StreamK dtype size."),
                    return false);
    uint64_t kThreshold = std::max(STREAM_K_MIN_K_THRESHOLD, aicoreParams_.aicNum * BASIC_BLOCK_K_256_BYTE) / dtypeSize;
    if (ops::CeilAlign(inputParams_.kSize, BASIC_BLOCK_SIZE_256) < kThreshold) {
        OP_LOGD(inputParams_.opName, "QBMM StreamK SK reject: kSize=%lu threshold=%lu.", inputParams_.kSize, kThreshold);
        return false;
    }
    uint64_t mCnt = ops::CeilDiv(inputParams_.mSize, BASIC_BLOCK_SIZE_256);
    uint64_t nCnt = ops::CeilDiv(inputParams_.nSize, BASIC_BLOCK_SIZE_256);
    uint64_t totalMNCnt = inputParams_.batchC * mCnt * nCnt;
    if (totalMNCnt > aicoreParams_.aicNum / DB_SIZE) {
        OP_LOGD(inputParams_.opName, "QBMM StreamK SK reject: totalMNCnt=%lu coreHalf=%lu.", totalMNCnt,
                aicoreParams_.aicNum / DB_SIZE);
        return false;
    }
    OP_LOGI(inputParams_.opName, "QBMM StreamK SK capable: mCnt=%lu nCnt=%lu batch=%lu totalMNCnt=%lu k=%lu.",
            mCnt, nCnt, inputParams_.batchC, totalMNCnt, inputParams_.kSize);
    return true;
}

bool QBMMV3StreamKTiling::CheckStreamKDPSKTiling() const
{
    uint64_t dtypeSize = static_cast<uint64_t>(ge::GetSizeByDataType(inputParams_.aDtype));
    if (inputParams_.aDtype == ge::DT_FLOAT4_E2M1 || inputParams_.aDtype == ge::DT_FLOAT4_E1M2) {
        dtypeSize = 1UL;
    }
    OP_TILING_CHECK(dtypeSize == 0UL, CUBE_INNER_ERR_REPORT(inputParams_.opName, "Invalid StreamK dtype size."),
                    return false);
    uint64_t kThreshold = std::max(STREAM_K_MIN_K_THRESHOLD, aicoreParams_.aicNum * BASIC_BLOCK_K_128_BYTE) / dtypeSize;
    if (inputParams_.mSize % BASIC_BLOCK_SIZE_256 != 0UL || inputParams_.nSize % BASIC_BLOCK_SIZE_256 != 0UL ||
        inputParams_.kSize < kThreshold) {
        OP_LOGD(inputParams_.opName, "QBMM StreamK tail reject: M/N not 256-aligned or kSize=%lu threshold=%lu.",
                inputParams_.kSize, kThreshold);
        return false;
    }
    uint64_t mCnt = ops::CeilDiv(inputParams_.mSize, BASIC_BLOCK_SIZE_256);
    uint64_t nCnt = ops::CeilDiv(inputParams_.nSize, BASIC_BLOCK_SIZE_256);
    uint64_t totalMNCnt = inputParams_.batchC * mCnt * nCnt;
    uint64_t tailMnCnt = totalMNCnt % aicoreParams_.aicNum;
    bool capable = totalMNCnt >= aicoreParams_.aicNum && tailMnCnt != 0UL && tailMnCnt <= aicoreParams_.aicNum / DB_SIZE;
    OP_LOGI(inputParams_.opName,
            "QBMM StreamK tail check: capable=%d mCnt=%lu nCnt=%lu batch=%lu totalMNCnt=%lu tailMnCnt=%lu.",
            capable, mCnt, nCnt, inputParams_.batchC, totalMNCnt, tailMnCnt);
    return capable;
}

bool QBMMV3StreamKTiling::IsCapable()
{
    if (!IsMxInput()) {
        OP_LOGD(inputParams_.opName, "QBMM StreamK only supports MX per-group input.");
        return false;
    }
    if (compileInfo_.aivNum != compileInfo_.aicNum * DB_SIZE) {
        OP_LOGD(inputParams_.opName, "QBMM StreamK only supports aivNum == aicNum * 2, aiv=%lu aic=%lu.",
                compileInfo_.aivNum, compileInfo_.aicNum);
        return false;
    }
    BenefitGateEval benefitGate = EvaluateStreamKBenefitGate(inputParams_, compileInfo_);
    if (benefitGate.admit) {
        OP_LOGW(inputParams_.opName,
                "QBMM_STREAMK_BENEFIT_GATE_ADMIT reason=%s m=%lu n=%lu k=%lu transA=%d transB=%d "
                "aswtUtilPermille=%lu skUtilPermille=%lu aswtBaseM=%lu aswtBaseN=%lu aswtMnCnt=%lu "
                "aswtMCnt=%lu aswtNCnt=%lu aswtTailMnCnt=%lu aswtTotalWinCnt=%lu "
                "aswtMBaseTail=%lu aswtNBaseTail=%lu "
                "skBaseM=%lu skBaseN=%lu skBaseK=%lu skMnCnt=%lu skSingleCoreK=%lu skSplitK=%lu "
                "aswtMte2Bytes=%lu skMte2Bytes=%lu savedMte2Bytes=%lu extraBytes=%lu "
                "workspaceExtraBytes=%lu reduceExtraBytes=%lu syncExtraBytes=%lu transposeExtraBytes=%lu "
                "requiredSavedBytes=%lu savedMte2Permille=%lu extraCostPermille=%lu requiredSavedPermille=%lu.",
                benefitGate.reason, inputParams_.mSize, inputParams_.nSize, inputParams_.kSize, inputParams_.transA,
                inputParams_.transB, benefitGate.aswtUtilPermille, benefitGate.skUtilPermille,
                benefitGate.aswtBaseM, benefitGate.aswtBaseN, benefitGate.aswtMnCnt,
                benefitGate.aswtMCnt, benefitGate.aswtNCnt, benefitGate.aswtTailMnCnt,
                benefitGate.aswtTotalWinCnt, benefitGate.aswtMBaseTail, benefitGate.aswtNBaseTail,
                benefitGate.skBaseM, benefitGate.skBaseN, benefitGate.skBaseK, benefitGate.skMnCnt,
                benefitGate.skSingleCoreK, benefitGate.skSplitK, benefitGate.aswtMte2Bytes,
                benefitGate.skMte2Bytes, benefitGate.savedMte2Bytes, benefitGate.extraBytes,
                benefitGate.workspaceExtraBytes, benefitGate.reduceExtraBytes, benefitGate.syncExtraBytes,
                benefitGate.transposeExtraBytes, benefitGate.requiredSavedBytes, benefitGate.savedMte2Permille,
                benefitGate.extraCostPermille, benefitGate.requiredSavedPermille);
        return true;
    } else {
        OP_LOGW(inputParams_.opName,
                "QBMM_STREAMK_BENEFIT_GATE_REJECT reason=%s m=%lu n=%lu k=%lu transA=%d transB=%d "
                "aswtUtilPermille=%lu skUtilPermille=%lu aswtBaseM=%lu aswtBaseN=%lu aswtMnCnt=%lu "
                "aswtMCnt=%lu aswtNCnt=%lu aswtTailMnCnt=%lu aswtTotalWinCnt=%lu "
                "aswtMBaseTail=%lu aswtNBaseTail=%lu "
                "skBaseM=%lu skBaseN=%lu skBaseK=%lu skMnCnt=%lu skSingleCoreK=%lu skSplitK=%lu "
                "aswtMte2Bytes=%lu skMte2Bytes=%lu savedMte2Bytes=%lu extraBytes=%lu "
                "workspaceExtraBytes=%lu reduceExtraBytes=%lu syncExtraBytes=%lu transposeExtraBytes=%lu "
                "requiredSavedBytes=%lu savedMte2Permille=%lu extraCostPermille=%lu requiredSavedPermille=%lu.",
                benefitGate.reason, inputParams_.mSize, inputParams_.nSize, inputParams_.kSize, inputParams_.transA,
                inputParams_.transB, benefitGate.aswtUtilPermille, benefitGate.skUtilPermille,
                benefitGate.aswtBaseM, benefitGate.aswtBaseN, benefitGate.aswtMnCnt,
                benefitGate.aswtMCnt, benefitGate.aswtNCnt, benefitGate.aswtTailMnCnt,
                benefitGate.aswtTotalWinCnt, benefitGate.aswtMBaseTail, benefitGate.aswtNBaseTail,
                benefitGate.skBaseM, benefitGate.skBaseN, benefitGate.skBaseK, benefitGate.skMnCnt,
                benefitGate.skSingleCoreK, benefitGate.skSplitK, benefitGate.aswtMte2Bytes,
                benefitGate.skMte2Bytes, benefitGate.savedMte2Bytes, benefitGate.extraBytes,
                benefitGate.workspaceExtraBytes, benefitGate.reduceExtraBytes, benefitGate.syncExtraBytes,
                benefitGate.transposeExtraBytes, benefitGate.requiredSavedBytes, benefitGate.savedMte2Permille,
                benefitGate.extraCostPermille, benefitGate.requiredSavedPermille);
        return false;
    }
    std::fprintf(stderr,
                 "QBMM_STREAMK_BENEFIT_GATE_%s reason=%s m=%lu n=%lu k=%lu transA=%d transB=%d "
                 "aswtUtilPermille=%lu skUtilPermille=%lu aswtBaseM=%lu aswtBaseN=%lu aswtMnCnt=%lu "
                 "aswtMCnt=%lu aswtNCnt=%lu aswtTailMnCnt=%lu aswtTotalWinCnt=%lu "
                 "aswtMBaseTail=%lu aswtNBaseTail=%lu "
                 "skBaseM=%lu skBaseN=%lu skBaseK=%lu skMnCnt=%lu skSingleCoreK=%lu skSplitK=%lu "
                 "aswtMte2Bytes=%lu skMte2Bytes=%lu savedMte2Bytes=%lu extraBytes=%lu "
                 "workspaceExtraBytes=%lu reduceExtraBytes=%lu syncExtraBytes=%lu transposeExtraBytes=%lu "
                 "requiredSavedBytes=%lu savedMte2Permille=%lu extraCostPermille=%lu requiredSavedPermille=%lu\n",
                 benefitGate.admit ? "ADMIT" : "REJECT", benefitGate.reason, inputParams_.mSize,
                 inputParams_.nSize, inputParams_.kSize, inputParams_.transA, inputParams_.transB,
                 benefitGate.aswtUtilPermille, benefitGate.skUtilPermille, benefitGate.aswtBaseM,
                 benefitGate.aswtBaseN, benefitGate.aswtMnCnt,
                 benefitGate.aswtMCnt, benefitGate.aswtNCnt, benefitGate.aswtTailMnCnt,
                 benefitGate.aswtTotalWinCnt, benefitGate.aswtMBaseTail, benefitGate.aswtNBaseTail,
                 benefitGate.skBaseM, benefitGate.skBaseN, benefitGate.skBaseK, benefitGate.skMnCnt,
                 benefitGate.skSingleCoreK, benefitGate.skSplitK, benefitGate.aswtMte2Bytes,
                 benefitGate.skMte2Bytes, benefitGate.savedMte2Bytes, benefitGate.extraBytes,
                 benefitGate.workspaceExtraBytes, benefitGate.reduceExtraBytes, benefitGate.syncExtraBytes,
                 benefitGate.transposeExtraBytes, benefitGate.requiredSavedBytes, benefitGate.savedMte2Permille,
                 benefitGate.extraCostPermille, benefitGate.requiredSavedPermille);
    std::fflush(stderr);
    OP_LOGI(inputParams_.opName,
            "QBMM StreamK capability gate bypassed for debug: force MX StreamK template after support checks.");
    return true;
}

bool QBMMV3StreamKTiling::CalcBaseBlock()
{
    BaseBlockCalculator calculator(inputParams_, compileInfo_, inputParams_.batchC);
    if (!calculator.Compute(BaseBlockMode::STREAMK)) {
        return false;
    }
    const BaseBlockRes& baseBlockRes = calculator.GetOutput();
    basicTiling_.baseM = static_cast<uint32_t>(baseBlockRes.baseM);
    basicTiling_.baseN = static_cast<uint32_t>(baseBlockRes.baseN);
    basicTiling_.baseK = static_cast<uint32_t>(baseBlockRes.baseK);
    basicTiling_.singleCoreM = std::min(inputParams_.mSize, baseBlockRes.baseM);
    basicTiling_.singleCoreN = std::min(inputParams_.nSize, baseBlockRes.baseN);
    basicTiling_.singleCoreK = static_cast<uint32_t>(baseBlockRes.singleCoreK);
    mCnt_ = baseBlockRes.mCnt;
    nCnt_ = baseBlockRes.nCnt;
    mnCnt_ = baseBlockRes.mnCnt;
    streamKCnt_ = baseBlockRes.streamKCnt;
    basicTiling_.usedCoreNum = static_cast<uint32_t>(aicoreParams_.aicNum);
    basicTiling_.stepM = 1U;
    basicTiling_.stepN = 1U;
    basicTiling_.iterateOrder = 0U;
    basicTiling_.dbL0c =
        basicTiling_.baseM * basicTiling_.baseN * DATA_SIZE_L0C * DB_SIZE <= aicoreParams_.l0cSize ? DB_SIZE : 1U;
    OP_LOGI(inputParams_.opName,
            "QBMM StreamK CalcBaseBlock: usedCore=%u baseM=%u baseN=%u baseK=%u singleCoreK=%u mCnt=%lu nCnt=%lu mnCnt=%lu streamKCnt=%lu dbL0c=%u.",
            basicTiling_.usedCoreNum, basicTiling_.baseM, basicTiling_.baseN, basicTiling_.baseK,
            basicTiling_.singleCoreK, mCnt_, nCnt_, mnCnt_, streamKCnt_, basicTiling_.dbL0c);
    return true;
}

bool QBMMV3StreamKTiling::CalcL1Tiling()
{
    L1TilingDataCalculator l1Calculator(inputParams_, compileInfo_, basicTiling_.baseM, basicTiling_.baseN,
                                        basicTiling_.baseK, basicTiling_.singleCoreK);
    if (!l1Calculator.Compute(L1TilingMode::STREAMK)) {
        return false;
    }
    const L1TilingData& l1TilingData = l1Calculator.GetOutput();
    basicTiling_.depthA1 = static_cast<uint32_t>(l1TilingData.depthKa_);
    basicTiling_.depthB1 = static_cast<uint32_t>(l1TilingData.depthKb_);
    basicTiling_.stepKa = static_cast<uint32_t>(l1TilingData.stepKa_);
    basicTiling_.stepKb = static_cast<uint32_t>(l1TilingData.stepKb_);
    basicTiling_.scaleFactorA = static_cast<uint32_t>(l1TilingData.scaleFactorA_);
    basicTiling_.scaleFactorB = static_cast<uint32_t>(l1TilingData.scaleFactorB_);
    kL1_ = std::min(static_cast<uint64_t>(basicTiling_.stepKa) * basicTiling_.baseK,
                    static_cast<uint64_t>(basicTiling_.singleCoreK));
    scaleKL1_ = std::min(l1TilingData.scaleFactorA_ * l1TilingData.stepKa_ * basicTiling_.baseK,
                         l1TilingData.scaleFactorB_ * l1TilingData.stepKb_ * basicTiling_.baseK);
    scaleKL1_ = std::max(scaleKL1_, kL1_);
    OP_LOGI(inputParams_.opName,
            "QBMM StreamK CalcL1Tiling: depthA1=%u depthB1=%u stepKa=%u stepKb=%u kL1=%lu scaleKL1=%lu "
            "scaleFactorA=%u scaleFactorB=%u.",
            basicTiling_.depthA1, basicTiling_.depthB1, basicTiling_.stepKa, basicTiling_.stepKb, kL1_,
            scaleKL1_, basicTiling_.scaleFactorA, basicTiling_.scaleFactorB);
    return true;
}

ge::graphStatus QBMMV3StreamKTiling::DoOpTiling()
{
    if (!CalcBaseBlock()) {
        OP_LOGE(inputParams_.opName, "QBMM StreamK CalcBaseBlock failed.");
        return ge::GRAPH_FAILED;
    }
    if (!CalcL1Tiling()) {
        OP_LOGE(inputParams_.opName, "QBMM StreamK CalcL1Tiling failed.");
        return ge::GRAPH_FAILED;
    }
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

void QBMMV3StreamKTiling::CalculateNBufferNum4MX()
{
    uint64_t usedL1Size = GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseN) * kL1_, inputParams_.bDtype) *
                          L1_FOUR_BUFFER;
    usedL1Size += GetSizeWithDataType(
                      static_cast<uint64_t>(basicTiling_.baseN) * ops::CeilDiv(scaleKL1_, MX_GROUP_SIZE),
                      inputParams_.scaleDtype) *
                  L1_TWO_BUFFER;
    if (inputParams_.hasBias) {
        usedL1Size += GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseN), inputParams_.biasDtype) *
                      L1_TWO_BUFFER;
    }
    usedL1Size += GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseM) * kL1_, inputParams_.aDtype) *
                  L1_FOUR_BUFFER;
    usedL1Size += GetSizeWithDataType(
                      static_cast<uint64_t>(basicTiling_.baseM) * ops::CeilDiv(scaleKL1_, MX_GROUP_SIZE),
                      inputParams_.perTokenScaleDtype) *
                  L1_TWO_BUFFER;
    tilingData_.matmulTiling.nBufferNum = usedL1Size < aicoreParams_.l1Size ? L1_FOUR_BUFFER : L1_TWO_BUFFER;
    OP_LOGI(inputParams_.opName, "QBMM StreamK nBufferNum=%u usedL1Size=%lu l1Size=%lu kL1=%lu scaleKL1=%lu.",
            tilingData_.matmulTiling.nBufferNum, usedL1Size, aicoreParams_.l1Size, kL1_, scaleKL1_);
}

void QBMMV3StreamKTiling::SetTilingData()
{
    QuantBatchMatMulV3TilingUtil::SetCommonTilingData(inputParams_, tilingData_);
    tilingData_.params.x1QuantMode = static_cast<uint32_t>(BasicQuantMode::MX_PERGROUP_MODE);
    tilingData_.params.x2QuantMode = static_cast<uint32_t>(BasicQuantMode::MX_PERGROUP_MODE);
    tilingData_.matmulTiling.m = static_cast<uint32_t>(inputParams_.mSize);
    tilingData_.matmulTiling.n = static_cast<uint32_t>(inputParams_.nSize);
    tilingData_.matmulTiling.k = static_cast<uint32_t>(inputParams_.kSize);
    tilingData_.matmulTiling.baseM = basicTiling_.baseM;
    tilingData_.matmulTiling.baseN = basicTiling_.baseN;
    tilingData_.matmulTiling.baseK = basicTiling_.baseK;
    tilingData_.streamKTiling.singleCoreK = basicTiling_.singleCoreK;
    tilingData_.streamKTiling.kL1 = static_cast<uint32_t>(kL1_);
    tilingData_.streamKTiling.usedCoreNum = basicTiling_.usedCoreNum;
    tilingData_.matmulTiling.isBias = inputParams_.hasBias ? 1U : 0U;
    tilingData_.matmulTiling.dbL0C = static_cast<uint8_t>(basicTiling_.dbL0c);
    tilingData_.matmulTiling.stepKa = static_cast<uint16_t>(std::min(basicTiling_.stepKa, basicTiling_.stepKb));
    tilingData_.matmulTiling.stepKb = tilingData_.matmulTiling.stepKa;
    tilingData_.matmulTiling.scaleKL1 = static_cast<uint32_t>(scaleKL1_);
    tilingData_.matmulTiling.scaleFactorA =
        basicTiling_.scaleFactorA >= SCALER_FACTOR_MIN && basicTiling_.scaleFactorA <= SCALER_FACTOR_MAX ?
            static_cast<uint16_t>(basicTiling_.scaleFactorA) :
            static_cast<uint16_t>(SCALER_FACTOR_MIN);
    tilingData_.matmulTiling.scaleFactorB =
        basicTiling_.scaleFactorB >= SCALER_FACTOR_MIN && basicTiling_.scaleFactorB <= SCALER_FACTOR_MAX ?
            static_cast<uint16_t>(basicTiling_.scaleFactorB) :
            static_cast<uint16_t>(SCALER_FACTOR_MIN);
    CalculateNBufferNum4MX();
    tilingData_.adaptiveSlidingWin.mTailTile = 1U;
    tilingData_.adaptiveSlidingWin.nTailTile = 1U;
    tilingData_.adaptiveSlidingWin.mBaseTailSplitCnt = 1U;
    tilingData_.adaptiveSlidingWin.nBaseTailSplitCnt = 1U;
    tilingData_.adaptiveSlidingWin.mTailMain = 0U;
    tilingData_.adaptiveSlidingWin.nTailMain = 0U;
    OP_LOGI(inputParams_.opName,
            "QBMM StreamK SetTilingData: M=%u N=%u K=%u baseM=%u baseN=%u baseK=%u singleCoreK=%u "
            "kL1=%u scaleKL1=%u usedCore=%u stepK=%u scaleFactorA=%u scaleFactorB=%u nBuffer=%u.",
            tilingData_.matmulTiling.m, tilingData_.matmulTiling.n, tilingData_.matmulTiling.k,
            tilingData_.matmulTiling.baseM, tilingData_.matmulTiling.baseN, tilingData_.matmulTiling.baseK,
            tilingData_.streamKTiling.singleCoreK, tilingData_.streamKTiling.kL1,
            tilingData_.matmulTiling.scaleKL1, tilingData_.streamKTiling.usedCoreNum, tilingData_.matmulTiling.stepKa,
            tilingData_.matmulTiling.scaleFactorA, tilingData_.matmulTiling.scaleFactorB,
            tilingData_.matmulTiling.nBufferNum);
}

ge::graphStatus QBMMV3StreamKTiling::DoLibApiTiling()
{
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

uint64_t QBMMV3StreamKTiling::GetBiasMode() const
{
    return QuantBatchMatMulV3TilingUtil::GetBiasMode(inputParams_);
}

uint64_t QBMMV3StreamKTiling::GetKernelType() const
{
    return TPL_NO_VEC_EPILOGUE_STREAMK_WITH_MMAPI;
}

uint64_t QBMMV3StreamKTiling::GetTilingKey() const
{
    // StreamK 使用 Blaze 模板，tiling key 必须带上 API level 维度。
    return GET_TPL_TILING_KEY(static_cast<uint64_t>(inputParams_.transA), static_cast<uint64_t>(inputParams_.transB),
                              GetBiasMode(), GetKernelType(), static_cast<uint64_t>(QMMApiLevel::BLAZE_LEVEL));
}

ge::graphStatus QBMMV3StreamKTiling::GetWorkspaceSize()
{
    workspaceSize_ = inputParams_.libApiWorkSpaceSize +
                     aicoreParams_.aicNum * BASIC_BLOCK_SIZE_256 * BASIC_BLOCK_SIZE_256 * DATA_SIZE_L0C +
                     RPC_WORKSIZE * MB_SIZE;
    OP_LOGI(inputParams_.opName, "QBMM StreamK workspace size is %zu.", workspaceSize_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QBMMV3StreamKTiling::PostTiling()
{
    OP_TILING_CHECK(tilingDataSize_ % sizeof(uint64_t) != 0UL,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "Tiling data size[%zu] is not aligned to 8.",
                                          tilingDataSize_),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(context_->GetRawTilingData()->GetCapacity() < tilingDataSize_,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "context tiling data capacity %zu < actual tiling data size %zu.",
                                          context_->GetRawTilingData()->GetCapacity(), tilingDataSize_),
                    return ge::GRAPH_FAILED);
    errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                           reinterpret_cast<void*>(&tilingData_), tilingDataSize_);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "Failed to copy memory with memcpy_s, ret=%d.", ret);
        return ge::GRAPH_FAILED;
    }
    context_->SetBlockDim(basicTiling_.usedCoreNum);
    context_->GetRawTilingData()->SetDataSize(tilingDataSize_);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE_WITH_ARCH(QuantBatchMatmulV3, QBMMV3StreamKTiling, supportedNpuArch, TILING_PRIORITY);
} // namespace optiling
