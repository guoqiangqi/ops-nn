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
 * \file weight_quant_batch_matmul_v2_asw_vc_tiling.cpp
 * \brief ASW-VC 模板 tiling：独立实现 baseM/baseN/baseK 搜索、L1/L0 预算、
 *        尾块与 batch 参数计算，差异点：
 *        1. B 侧反量化后为 fp16，L1/L0 估算口径与 ASW 的 aDtype 口径一致，无需修改；
 *        2. L1 预算不再为 per-channel scale 预留（scale 由 AIV 在 UB 消费）；
 *        3. groupSize 写入 tiling data，供 AIV 按 group 定位 scale；
 *        4. NZ 场景尾块重切分（mTailCnt/nTailCnt）无法保证 n 方向 16 对齐（NZ n1 块边界），
 *           v1 固定 1x1 不重切，避免 NZ 偏移越界（性能优化项，见设计文档 5.2/第 6 节）。
 */

#include "weight_quant_batch_matmul_v2_asw_vc_tiling.h"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "../weight_quant_batch_matmul_v2_tiling_key.h"
#include "matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "platform/platform_infos_def.h"
#include "../../../op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h"

using namespace platform_ascendc;

namespace optiling {
namespace weight_quant_batch_matmul_v2 {
namespace {
constexpr uint64_t CUBE_BLOCK = 16;
constexpr uint64_t L1_ALIGN_SIZE = 32;
constexpr uint64_t L2_ALIGN_SIZE = 128;
constexpr uint32_t BASIC_BLOCK_SIZE_64 = 64;
constexpr uint32_t BASIC_BLOCK_SIZE_128 = 128;
constexpr uint32_t BASIC_BLOCK_SIZE_256 = 256;
constexpr uint32_t BASIC_BLOCK_SIZE_512 = 512;
constexpr uint64_t BASIC_BLOCK_K_32_BYTE = 32;
constexpr uint64_t BASIC_BLOCK_K_128_BYTE = 128;
constexpr uint64_t BASIC_BLOCK_K_256_BYTE = 256;
constexpr uint64_t BASIC_BLOCK_K_512_BYTE = 512;
constexpr uint64_t L1_SINGLE_SIZE_LIMIT = 48 * 1024UL;
constexpr uint64_t MAX_STEP_K = 8;
constexpr uint32_t NUM_TWO = 2;
constexpr uint32_t NUM_FOUR = 4;
constexpr uint32_t NUM_EIGHT = 8;
constexpr uint32_t DB_SIZE = 2;
constexpr uint32_t DATA_SIZE_L0C = 4;
constexpr uint64_t KB_SIZE = 1024;
constexpr uint64_t THOUSAND_NUM = 1000;
constexpr int32_t ASW_VC_PRIORITY = 10; // 介于 ITERBATCH(9) 与 ASW(11) 之间
constexpr double BALANCE_RATE_EDGE = 0.9;
constexpr double CUBE_BOUND_RATIO = 0.85;
constexpr double EPSILON = 1e-9;
constexpr double DEFAULT_CUBE_FREQ = 1650.0;
constexpr int32_t FIX_SHIFT_VAL_LEN_A16W8 = 29;
constexpr int32_t FIX_SHIFT_VAL_LEN_A16W16 = 58;
constexpr int32_t FIX_SHIFT_VAL_MIN_F16XF16 = 34;
constexpr int32_t FIX_SHIFT_VAL_MAX_F16XF16 = 43;

int64_t StrToInt64WithDefault(const std::string& str, int64_t defaultValue)
{
    if (str.empty()) {
        return defaultValue;
    }
    char* endPtr = nullptr;
    errno = 0;
    long long parsed = std::strtoll(str.c_str(), &endPtr, 10);
    if (errno != 0 || endPtr == str.c_str() || *endPtr != '\0' || parsed < 0) {
        return defaultValue;
    }
    return static_cast<int64_t>(parsed);
}

double GetCoreFreq(fe::PlatFormInfos* platformInfo)
{
    std::string freqStr = "1650";
    platformInfo->GetPlatformRes("AICoreSpec", "cube_freq", freqStr);
    return StrToInt64WithDefault(freqStr, static_cast<int64_t>(DEFAULT_CUBE_FREQ)) / static_cast<double>(THOUSAND_NUM);
}

double GetHbmBW(fe::PlatFormInfos* platformInfo)
{
    std::string coreCntStr = "32";
    std::string ddrRateStr = "31";
    platformInfo->GetPlatformRes("SoCInfo", "ai_core_cnt", coreCntStr);
    platformInfo->GetPlatformRes("AICoreMemoryRates", "ddr_rate", ddrRateStr);
    return GetCoreFreq(platformInfo) * StrToInt64WithDefault(coreCntStr, 32) * StrToInt64WithDefault(ddrRateStr, 31) /
           KB_SIZE;
}

double GetL2BW(fe::PlatFormInfos* platformInfo)
{
    std::string coreCntStr = "32";
    std::string l2RateStr = "100";
    platformInfo->GetPlatformRes("SoCInfo", "ai_core_cnt", coreCntStr);
    platformInfo->GetPlatformRes("AICoreMemoryRates", "l2_rate", l2RateStr);
    return GetCoreFreq(platformInfo) * StrToInt64WithDefault(coreCntStr, 32) * StrToInt64WithDefault(l2RateStr, 100) /
           KB_SIZE;
}
}

// ASW-VC 仅承接 A16W4 pergroup：weight int4 FRACTAL_NZ + scale fp16 + 无转置
bool WeightQuantBatchMatmulV2TilingASWVC::IsCapable()
{
    if (matmulInfoPtr_->bDtype != ge::DT_INT4 || matmulInfoPtr_->bFormat != ge::FORMAT_FRACTAL_NZ ||
        matmulInfoPtr_->antiQuantType != QuantType::PER_GROUP ||
        matmulInfoPtr_->antiQuantScaleDtype != ge::DT_FLOAT16 || matmulInfoPtr_->transA || matmulInfoPtr_->transB) {
        OP_LOGI(opName_,
                "the ASW-VC template only supports A16W4 pergroup with FRACTAL_NZ weight, fp16 scale and no transpose");
        return false;
    }
    return true;
}

ge::graphStatus WeightQuantBatchMatmulV2TilingASWVC::InstantiateTilingData()
{
    if (tilingData_ == nullptr) {
        try {
            tilingData_ = std::make_unique<wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWCustomTilingDataParams>();
        } catch (std::bad_alloc&) {
            OP_LOGE(opName_, "tiling data memory allocation failed");
            return ge::GRAPH_FAILED;
        }
    }
    if (vcTilingData_ == nullptr) {
        try {
            vcTilingData_ = std::make_unique<wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWVCTilingDataParams>();
        } catch (std::bad_alloc&) {
            OP_LOGE(opName_, "tiling data memory allocation failed");
            return ge::GRAPH_FAILED;
        }
    }
    OP_TILING_CHECK(context_->GetRawTilingData()->GetCapacity() < tilingDataSize_ ||
                        context_->GetRawTilingData()->GetCapacity() < vcTilingDataSize_,
                    OP_LOGE(opName_, "insufficient tiling data capacity %zu, ASW size %zu, ASW-VC size %zu",
                            context_->GetRawTilingData()->GetCapacity(), tilingDataSize_, vcTilingDataSize_),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus WeightQuantBatchMatmulV2TilingASWVC::DoOpTiling()
{
    OP_LOGD(opName_, "DoOpTiling of ASW-VC tiling strategy.");
    OP_TILING_CHECK(InstantiateTilingData() == ge::GRAPH_FAILED,
                    OP_LOGE(opName_, "unable to get pointer of tiling data"), return ge::GRAPH_FAILED);

    OP_TILING_CHECK(matmulInfoPtr_->groupSize == 0UL, OP_LOGE(opName_, "groupSize must be greater than 0"),
                    return ge::GRAPH_FAILED);
    ResetBaseTiling();
    OP_TILING_CHECK(CalRebalanceBlock() == ge::GRAPH_FAILED, OP_LOGE(opName_, "failed to calculate rebalance block"),
                    return ge::GRAPH_FAILED);
    CalTailBasicBlock();
    CalL1Tiling();
    CalL1BufferNum();
    MapRunInfoToTiling();
    SetTilingData();
    SetBatchParams();
    return ge::GRAPH_SUCCESS;
}

void WeightQuantBatchMatmulV2TilingASWVC::ResetBaseTiling()
{
    runInfo_.usedCoreNum = compileInfoPtr_->aicNum;
    runInfo_.baseM = BASIC_BLOCK_SIZE_256;
    runInfo_.baseN = BASIC_BLOCK_SIZE_256;
    runInfo_.baseK = GetShapeWithDataType(BASIC_BLOCK_K_128_BYTE, matmulInfoPtr_->aDtype);
    runInfo_.stepM = 1;
    runInfo_.stepN = 1;
    runInfo_.stepKa = 1;
    runInfo_.stepKb = 1;
    runInfo_.dbL0c = 1;
    runInfo_.l1BufferNum = DB_SIZE;
    runInfo_.mBlockCnt = 1;
    runInfo_.nBlockCnt = 1;
    runInfo_.mTailCnt = 1;
    runInfo_.nTailCnt = 1;
    runInfo_.cubeBoundParam = 0.0;
    runInfo_.cubeBoundEdge = 0.0;
}

ge::graphStatus WeightQuantBatchMatmulV2TilingASWVC::CalRebalanceBlock()
{
    fe::PlatFormInfos* platformInfo = context_->GetPlatformInfo();
    OP_TILING_CHECK(platformInfo == nullptr, OP_LOGE(opName_, "platformInfo is null"), return ge::GRAPH_FAILED);
    double hbmBW = GetHbmBW(platformInfo);
    double l2BW = GetL2BW(platformInfo);
    double singleCoreComputePower = GetCoreFreq(platformInfo) * NUM_EIGHT;
    uint64_t aDtypeSize = static_cast<uint64_t>(ge::GetSizeByDataType(matmulInfoPtr_->aDtype));
    uint64_t mSize = matmulInfoPtr_->mSize;
    uint64_t nSize = matmulInfoPtr_->nSize;
    uint64_t kSize = matmulInfoPtr_->kSize;
    double cubeMemRatio = (static_cast<double>(mSize) + nSize) / (static_cast<double>(mSize) * nSize);
    double computePower = singleCoreComputePower * compileInfoPtr_->aicNum;

    uint64_t baseMNBufferLimit = compileInfoPtr_->l0cSize;
    uint64_t batchNum = matmulInfoPtr_->batchY;
    double inputSize = static_cast<double>(batchNum) *
                       static_cast<double>(GetSizeWithDataType(mSize * kSize, matmulInfoPtr_->aDtype) +
                                           GetSizeWithDataType(nSize * kSize, matmulInfoPtr_->aDtype));
    double l2CacheUsage = compileInfoPtr_->l2Size == 0 ? 1.0 : std::max(inputSize / compileInfoPtr_->l2Size, 1.0);
    runInfo_.cubeBoundEdge = (l2BW / computePower) + l2CacheUsage * (1 - l2BW / hbmBW) * cubeMemRatio -
                             (1 + l2BW / hbmBW) / kSize;
    uint64_t baseMBest = std::min(ops::CeilAlign(mSize, static_cast<uint64_t>(CUBE_BLOCK)),
                                  static_cast<uint64_t>(BASIC_BLOCK_SIZE_256));
    uint64_t baseNBest = std::max(
        static_cast<uint64_t>(CUBE_BLOCK),
        std::min(ops::CeilAlign(nSize, static_cast<uint64_t>(CUBE_BLOCK)),
                 ops::FloorAlign(baseMNBufferLimit / DATA_SIZE_L0C / baseMBest, static_cast<uint64_t>(CUBE_BLOCK))));
    double cubeBoundParamBest = (1.0 / baseMBest) + (1.0 / baseNBest);
    bool isMemoryBound = cubeBoundParamBest > runInfo_.cubeBoundEdge;
    uint64_t innerAlignUnit = isMemoryBound ? BASIC_BLOCK_SIZE_128 : BASIC_BLOCK_SIZE_64;

    double fixpBoundEdge = (static_cast<double>(mSize) * nSize * hbmBW) / ((mSize + nSize) * l2BW);
    uint64_t baseMAlignUnit = matmulInfoPtr_->transA ? innerAlignUnit / aDtypeSize : CUBE_BLOCK;
    uint64_t baseNAlignUnit = (static_cast<double>(kSize) < fixpBoundEdge) ?
                                  GetShapeWithDataType(BASIC_BLOCK_K_256_BYTE, matmulInfoPtr_->bDtype) :
                                  (matmulInfoPtr_->transB ?
                                       CUBE_BLOCK :
                                       GetShapeWithDataType(innerAlignUnit, matmulInfoPtr_->bDtype));

    uint64_t maxBaseM = GetMaxBaseWithLimit(baseMNBufferLimit, baseMAlignUnit, false, isMemoryBound);
    uint64_t maxBaseN = GetMaxBaseWithLimit(baseMNBufferLimit, baseNAlignUnit, true, isMemoryBound);

    runInfo_.baseM = std::max(static_cast<uint64_t>(CUBE_BLOCK),
                              std::min(maxBaseM, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256)));
    runInfo_.baseN = std::max(
        static_cast<uint64_t>(CUBE_BLOCK),
        std::min(maxBaseN, ops::FloorAlign(baseMNBufferLimit / DATA_SIZE_L0C / runInfo_.baseM, baseNAlignUnit)));
    runInfo_.cubeBoundParam = (1.0 / runInfo_.baseM) + (1.0 / runInfo_.baseN);
    runInfo_.cubeBoundEdge = runInfo_.cubeBoundEdge * CUBE_BOUND_RATIO;
    double balanceRate = GetBalanceRateWithTail(runInfo_.baseM, runInfo_.baseN);

    for (uint64_t curBaseM = maxBaseM; curBaseM >= 1 && curBaseM <= maxBaseM; curBaseM -= baseMAlignUnit) {
        uint64_t curMaxBaseN = std::min(maxBaseN,
                                        ops::FloorAlign(baseMNBufferLimit / DATA_SIZE_L0C / curBaseM, baseNAlignUnit));
        for (uint64_t curBaseN = curMaxBaseN; curBaseN >= 1 && curBaseN <= curMaxBaseN; curBaseN -= baseNAlignUnit) {
            double curCubeBoundParam = (1.0 / curBaseM) + (1.0 / curBaseN);
            double curBalanceRate = GetBalanceRateWithTail(curBaseM, curBaseN);
            bool skipCond = balanceRate >= BALANCE_RATE_EDGE && curCubeBoundParam > runInfo_.cubeBoundParam &&
                            curCubeBoundParam > runInfo_.cubeBoundEdge && runInfo_.cubeBoundEdge > 0;
            if (skipCond) {
                continue;
            }
            bool cubeBoundCond = curCubeBoundParam <= runInfo_.cubeBoundEdge && curBalanceRate > balanceRate;
            bool balanceCond = ((curCubeBoundParam / curBalanceRate) < (runInfo_.cubeBoundParam / balanceRate)) ||
                               ((std::abs(curCubeBoundParam / curBalanceRate - runInfo_.cubeBoundParam / balanceRate) <
                                 EPSILON) &&
                                curBalanceRate > balanceRate);
            if (cubeBoundCond || balanceCond) {
                if (cubeBoundCond) {
                    runInfo_.cubeBoundEdge = curCubeBoundParam;
                }
                runInfo_.baseM = curBaseM;
                runInfo_.baseN = curBaseN;
                runInfo_.cubeBoundParam = curCubeBoundParam;
                balanceRate = curBalanceRate;
            }
        }
    }
    runInfo_.baseM = std::min(ops::CeilAlign(mSize, static_cast<uint64_t>(CUBE_BLOCK)), runInfo_.baseM);
    runInfo_.baseN = std::min(ops::CeilAlign(nSize, static_cast<uint64_t>(CUBE_BLOCK)), runInfo_.baseN);
    {
        const uint64_t alignMFull = ops::CeilAlign(mSize, static_cast<uint64_t>(CUBE_BLOCK));
        const uint64_t coreCnt = std::max(static_cast<uint64_t>(1), static_cast<uint64_t>(compileInfoPtr_->aicNum));
        const uint64_t batchParallel = std::max(static_cast<uint64_t>(1), std::min(batchNum, coreCnt));
        if (alignMFull <= maxBaseM) {
            uint64_t wantNBlocks = std::max(static_cast<uint64_t>(1), coreCnt / batchParallel);
            const uint64_t nBlockUpper = ops::CeilDiv(nSize, static_cast<uint64_t>(CUBE_BLOCK));
            wantNBlocks = std::min(wantNBlocks, nBlockUpper);
            uint64_t candN =
                ops::CeilAlign(ops::CeilDiv(nSize, wantNBlocks), static_cast<uint64_t>(CUBE_BLOCK));
            const uint64_t nFloor = std::min(nSize, static_cast<uint64_t>(BASIC_BLOCK_SIZE_64));
            candN = std::max(candN, nFloor);
            const uint64_t candNMax = std::min(
                maxBaseN,
                ops::FloorAlign(baseMNBufferLimit / DATA_SIZE_L0C / alignMFull, static_cast<uint64_t>(CUBE_BLOCK)));
            if (candN > candNMax) {
                candN = candNMax;
            }
            const uint64_t oldBlocks = ops::CeilDiv(mSize, runInfo_.baseM) * ops::CeilDiv(nSize, runInfo_.baseN) *
                                       std::max(batchNum, static_cast<uint64_t>(1));
            const uint64_t newBlocks =
                ops::CeilDiv(nSize, candN) * std::max(batchNum, static_cast<uint64_t>(1));
            if(candN >= CUBE_BLOCK && newBlocks >= oldBlocks) {
                runInfo_.baseM = alignMFull;
                runInfo_.baseN = candN;
            }
        }
    }
    CalBaseK();
    while (runInfo_.baseN > CUBE_BLOCK && CalcUbSize(runInfo_.baseN, runInfo_.baseK) > compileInfoPtr_->ubSize) {
        runInfo_.baseN -= CUBE_BLOCK;
    }
    OP_TILING_CHECK(CalcUbSize(runInfo_.baseN, runInfo_.baseK) > compileInfoPtr_->ubSize,
                    OP_LOGE(opName_, "minimum UB size %lu exceeds available UB size %lu, baseN %lu, baseK %lu",
                            CalcUbSize(runInfo_.baseN, runInfo_.baseK), compileInfoPtr_->ubSize, runInfo_.baseN,
                            runInfo_.baseK),
                    return ge::GRAPH_FAILED);
    runInfo_.mBlockCnt = ops::CeilDiv(mSize, runInfo_.baseM);
    runInfo_.nBlockCnt = ops::CeilDiv(nSize, runInfo_.baseN);
    runInfo_.usedCoreNum = std::min(batchNum * runInfo_.mBlockCnt * runInfo_.nBlockCnt, runInfo_.usedCoreNum);
    runInfo_.dbL0c = (runInfo_.baseM * runInfo_.baseN * DATA_SIZE_L0C * DB_SIZE <= compileInfoPtr_->l0cSize &&
                      CheckAntiQuantScale(runInfo_.baseN, DB_SIZE)) ?
                         DB_SIZE :
                         1;
    return ge::GRAPH_SUCCESS;
}

uint64_t WeightQuantBatchMatmulV2TilingASWVC::GetMaxBaseWithLimit(uint64_t baseMNBufferLimit, uint64_t baseAlignUnit,
                                                                  bool isRightMatrix, bool isMemoryBound) const
{
    ge::DataType dtype = matmulInfoPtr_->aDtype;
    uint64_t l0Size = isRightMatrix ? compileInfoPtr_->l0bSize : compileInfoPtr_->l0aSize;
    uint64_t shapeValue = isRightMatrix ? matmulInfoPtr_->nSize : matmulInfoPtr_->mSize;
    uint64_t kAlignValue = ops::CeilAlign(matmulInfoPtr_->kSize, static_cast<uint64_t>(CUBE_BLOCK));
    uint64_t kLimitValue = isMemoryBound ? CUBE_BLOCK : GetShapeWithDataType(BASIC_BLOCK_K_128_BYTE, dtype);
    uint64_t minKL0 = GetSizeWithDataType(std::min(kLimitValue, kAlignValue), dtype);
    OP_TILING_CHECK(minKL0 == 0, OP_LOGE(opName_, "minKL0 is 0"), return 0);
    uint64_t maxBaseMNWithBuffer = baseMNBufferLimit / DATA_SIZE_L0C / CUBE_BLOCK;
    uint64_t maxBaseBlock = std::min(l0Size / DB_SIZE / minKL0, maxBaseMNWithBuffer);
    uint64_t kAlignUnit = (!matmulInfoPtr_->transA || matmulInfoPtr_->transB) ?
                              GetShapeWithDataType(BASIC_BLOCK_K_512_BYTE, dtype) :
                              CUBE_BLOCK;
    uint64_t maxBaseMNWithKInner = compileInfoPtr_->l1Size /
                                   (NUM_TWO * DB_SIZE * GetSizeWithDataType(std::min(kAlignUnit, kAlignValue), dtype));
    maxBaseBlock = std::min(maxBaseBlock, maxBaseMNWithKInner);
    maxBaseBlock = std::min(ops::CeilAlign(shapeValue, baseAlignUnit), ops::FloorAlign(maxBaseBlock, baseAlignUnit));
    if (shapeValue < baseAlignUnit) {
        maxBaseBlock = std::min(maxBaseBlock, ops::CeilAlign(shapeValue, static_cast<uint64_t>(CUBE_BLOCK)));
    }
    return maxBaseBlock;
}

double WeightQuantBatchMatmulV2TilingASWVC::GetBalanceRateWithTail(uint64_t baseM, uint64_t baseN) const
{
    uint64_t batchNum = matmulInfoPtr_->batchY;
    uint64_t totalRound = batchNum * ops::CeilDiv(matmulInfoPtr_->mSize, baseM) *
                          ops::CeilDiv(matmulInfoPtr_->nSize, baseN);
    uint64_t mainRound = ops::CeilDiv(totalRound, runInfo_.usedCoreNum) - 1;
    if (matmulInfoPtr_->mSize <= CUBE_BLOCK) {
        baseM = matmulInfoPtr_->mSize;
    }
    if (matmulInfoPtr_->nSize <= CUBE_BLOCK) {
        baseN = matmulInfoPtr_->nSize;
    }
    return (static_cast<double>(batchNum) * matmulInfoPtr_->mSize * matmulInfoPtr_->nSize / runInfo_.usedCoreNum) /
           ((mainRound + 1) * baseM * baseN);
}

void WeightQuantBatchMatmulV2TilingASWVC::CalBaseK()
{
    uint64_t aDtypeSize = static_cast<uint64_t>(ge::GetSizeByDataType(matmulInfoPtr_->aDtype));
    uint64_t kC0B = GetShapeWithDataType(BASIC_BLOCK_K_32_BYTE, matmulInfoPtr_->bDtype);
    uint64_t kValueAlign = ops::CeilAlign(matmulInfoPtr_->kSize, kC0B);
    auto getMaxBaseK = [this]() {
        uint64_t baseMax = std::max(runInfo_.baseM, runInfo_.baseN);
        uint64_t maxKL0A = GetShapeWithDataType(compileInfoPtr_->l0aSize / DB_SIZE / baseMax, matmulInfoPtr_->aDtype);
        uint64_t maxKL0B = GetShapeWithDataType(compileInfoPtr_->l0bSize / DB_SIZE / baseMax, matmulInfoPtr_->aDtype);
        return std::min(maxKL0A, maxKL0B);
    };
    uint64_t maxBaseK = getMaxBaseK();
    while (maxBaseK < kC0B && std::max(runInfo_.baseM, runInfo_.baseN) > static_cast<uint64_t>(CUBE_BLOCK)) {
        if (runInfo_.baseM >= runInfo_.baseN) {
            runInfo_.baseM = std::max(ops::FloorAlign(runInfo_.baseM / NUM_TWO, static_cast<uint64_t>(CUBE_BLOCK)),
                                      static_cast<uint64_t>(CUBE_BLOCK));
        } else {
            runInfo_.baseN = std::max(ops::FloorAlign(runInfo_.baseN / NUM_TWO, static_cast<uint64_t>(CUBE_BLOCK)),
                                      static_cast<uint64_t>(CUBE_BLOCK));
        }
        maxBaseK = getMaxBaseK();
    }
    if (maxBaseK < kC0B) {
        runInfo_.baseK = kC0B;
        return;
    }
    if (kValueAlign <= maxBaseK) {
        runInfo_.baseK = kValueAlign;
        return;
    }
    if (matmulInfoPtr_->transA && !matmulInfoPtr_->transB) {
        runInfo_.baseK = ops::FloorAlign(maxBaseK, kC0B);
        return;
    }
    if (maxBaseK * aDtypeSize >= BASIC_BLOCK_K_256_BYTE) {
        runInfo_.baseK = ops::FloorAlign(maxBaseK,
                                         GetShapeWithDataType(BASIC_BLOCK_K_256_BYTE, matmulInfoPtr_->aDtype));
        return;
    }
    std::vector<uint64_t> baseKCandidate = {128, 64, 32, 16};
    for (uint64_t baseK : baseKCandidate) {
        if (baseK >= kC0B && maxBaseK >= baseK) {
            runInfo_.baseK = baseK;
            return;
        }
    }
}

void WeightQuantBatchMatmulV2TilingASWVC::CalTailBasicBlock()
{
    uint64_t mCnt = ops::CeilDiv(matmulInfoPtr_->mSize, runInfo_.baseM);
    uint64_t nCnt = ops::CeilDiv(matmulInfoPtr_->nSize, runInfo_.baseN);
    uint64_t mnCnt = mCnt * nCnt;
    uint64_t tailCnt = mnCnt <= static_cast<uint64_t>(compileInfoPtr_->aicNum) ? 0UL : mnCnt % compileInfoPtr_->aicNum;
    runInfo_.mTailCnt = 1;
    runInfo_.nTailCnt = 1;
    if (tailCnt == 0UL) {
        return;
    }
    while ((runInfo_.mTailCnt + 1UL) * runInfo_.nTailCnt * tailCnt <= compileInfoPtr_->aicNum &&
           (!matmulInfoPtr_->transA || GetSizeWithDataType(ops::CeilDiv(runInfo_.baseM, runInfo_.mTailCnt),
                                                           matmulInfoPtr_->aDtype) > BASIC_BLOCK_K_128_BYTE)) {
        runInfo_.mTailCnt += 1UL;
        if (runInfo_.mTailCnt * (runInfo_.nTailCnt + 1UL) * tailCnt <= compileInfoPtr_->aicNum &&
            (matmulInfoPtr_->transB || GetSizeWithDataType(ops::CeilDiv(runInfo_.baseN, runInfo_.nTailCnt),
                                                           matmulInfoPtr_->aDtype) > BASIC_BLOCK_K_128_BYTE) &&
            IsValidWeightNzTailSplit(runInfo_.nTailCnt + 1UL)) {
            runInfo_.nTailCnt += 1UL;
        }
    }
}

bool WeightQuantBatchMatmulV2TilingASWVC::IsValidWeightNzTailSplit(uint64_t splitCnt) const
{
    if (matmulInfoPtr_->bFormat != ge::FORMAT_FRACTAL_NZ) {
        return true;
    }
    uint64_t tailN = runInfo_.baseN / splitCnt;
    return tailN % GetShapeWithDataType(L1_ALIGN_SIZE, matmulInfoPtr_->aDtype) == 0;
}

void WeightQuantBatchMatmulV2TilingASWVC::CalL1Tiling()
{
    bool isKInner = !matmulInfoPtr_->transA || matmulInfoPtr_->transB;
    uint64_t biasDtypeSize = static_cast<uint64_t>(ge::GetSizeByDataType(matmulInfoPtr_->biasDtype));
    uint64_t totalL1Size = compileInfoPtr_->l1Size -
                           (matmulInfoPtr_->hasBias ? runInfo_.baseN * biasDtypeSize * DB_SIZE : 0UL);
    totalL1Size -= matmulInfoPtr_->antiQuantType == QuantType::PER_CHANNEL ?
                       runInfo_.baseN * sizeof(uint64_t) * NUM_FOUR :
                       0UL;
    uint64_t maxStepK = std::min(ops::CeilDiv(matmulInfoPtr_->kSize, runInfo_.baseK), MAX_STEP_K);
    uint64_t kAlignUnit = isKInner ? GetShapeWithDataType(BASIC_BLOCK_K_512_BYTE, matmulInfoPtr_->aDtype) : CUBE_BLOCK;
    uint64_t resKL1 = 0;
    uint64_t singleMteSize = 0;
    uint64_t c0B = GetShapeWithDataType(L1_ALIGN_SIZE, matmulInfoPtr_->aDtype);
    for (uint64_t stepK = 1; stepK <= maxStepK; stepK++) {
        uint64_t curKL1 = runInfo_.baseK * stepK;
        uint64_t aL1Size = GetSizeWithDataType(runInfo_.baseM * curKL1, matmulInfoPtr_->aDtype);
        uint64_t bL1Elems = matmulInfoPtr_->transB ? runInfo_.baseN * ops::CeilAlign(curKL1, c0B) :
                                                     ops::CeilAlign(runInfo_.baseN, c0B) * curKL1;
        uint64_t bL1Size = GetSizeWithDataType(bL1Elems, matmulInfoPtr_->aDtype);
        if (CalcUbSize(runInfo_.baseN, curKL1) > compileInfoPtr_->ubSize ||
            (aL1Size + bL1Size) * DB_SIZE > totalL1Size ||
            std::max(aL1Size, bL1Size) * DB_SIZE * NUM_TWO > compileInfoPtr_->l1Size) {
            break;
        }
        bool condNoRes = resKL1 == 0;
        bool condKAlign256B = curKL1 % GetShapeWithDataType(BASIC_BLOCK_K_256_BYTE, matmulInfoPtr_->aDtype) == 0;
        bool condKAlign = resKL1 % kAlignUnit != 0 &&
                          (condKAlign256B || (!condKAlign256B && singleMteSize < L1_SINGLE_SIZE_LIMIT));
        bool condMteSize = resKL1 % kAlignUnit == 0 && curKL1 % kAlignUnit == 0 && singleMteSize < L1_SINGLE_SIZE_LIMIT;
        if (condNoRes || condKAlign || condMteSize) {
            resKL1 = curKL1;
            singleMteSize = std::max(aL1Size, bL1Size);
        }
    }
    runInfo_.stepKa = resKL1 / runInfo_.baseK;
    runInfo_.stepKb = resKL1 / runInfo_.baseK;
}

void WeightQuantBatchMatmulV2TilingASWVC::CalL1BufferNum()
{
    uint64_t c0B = GetShapeWithDataType(L1_ALIGN_SIZE, matmulInfoPtr_->aDtype);
    uint64_t kL1B = runInfo_.baseK * runInfo_.stepKb;
    uint64_t bL1Elems = matmulInfoPtr_->transB ? runInfo_.baseN * ops::CeilAlign(kL1B, c0B) :
                                                 ops::CeilAlign(runInfo_.baseN, c0B) * kL1B;
    uint64_t abL1TensorSize = GetSizeWithDataType(runInfo_.baseK * runInfo_.stepKa * runInfo_.baseM,
                                                  matmulInfoPtr_->aDtype) +
                              GetSizeWithDataType(bL1Elems, matmulInfoPtr_->aDtype);
    uint64_t fixedL1Size = (matmulInfoPtr_->hasBias ?
                                runInfo_.baseN * ge::GetSizeByDataType(matmulInfoPtr_->biasDtype) :
                                0UL) *
                           DB_SIZE;
    fixedL1Size += matmulInfoPtr_->antiQuantType == QuantType::PER_CHANNEL ?
                       runInfo_.baseN * sizeof(uint64_t) * NUM_FOUR :
                       0UL;
    runInfo_.l1BufferNum = abL1TensorSize * NUM_FOUR + fixedL1Size <= compileInfoPtr_->l1Size ? NUM_FOUR : DB_SIZE;
}

uint64_t WeightQuantBatchMatmulV2TilingASWVC::CalcUbSize(uint64_t baseN, uint64_t kL1) const
{
    uint64_t nMax = ops::CeilAlign(baseN, CUBE_BLOCK);
    uint64_t scaleSingleElems = (ops::CeilDiv(kL1, matmulInfoPtr_->groupSize) + 1UL) * nMax;
    uint64_t stagingBytes = DB_SIZE * GetSizeWithDataType(nMax * kL1, matmulInfoPtr_->aDtype);
    uint64_t lowBitBytes = DB_SIZE * (nMax * kL1 / 2UL);
    uint64_t scaleBytes = DB_SIZE * GetSizeWithDataType(scaleSingleElems, matmulInfoPtr_->antiQuantScaleDtype);
    uint64_t offsetBytes = matmulInfoPtr_->hasAntiQuantOffset ? scaleBytes : 0UL;
    return stagingBytes + lowBitBytes + scaleBytes + offsetBytes;
}

void WeightQuantBatchMatmulV2TilingASWVC::MapRunInfoToTiling()
{
    basicTiling_.usedCoreNum = static_cast<uint32_t>(runInfo_.usedCoreNum);
    basicTiling_.baseM = static_cast<uint32_t>(runInfo_.baseM);
    basicTiling_.baseN = static_cast<uint32_t>(runInfo_.baseN);
    basicTiling_.baseK = static_cast<uint32_t>(runInfo_.baseK);
    basicTiling_.stepKa = static_cast<uint32_t>(runInfo_.stepKa);
    basicTiling_.stepKb = static_cast<uint32_t>(runInfo_.stepKb);
    basicTiling_.dbL0c = static_cast<uint32_t>(runInfo_.dbL0c);

    adaptiveWin_.mBlockCnt = runInfo_.mBlockCnt;
    adaptiveWin_.nBlockCnt = runInfo_.nBlockCnt;
    adaptiveWin_.mTailTile = runInfo_.mTailCnt;
    adaptiveWin_.nTailTile = runInfo_.nTailCnt;
}

uint64_t WeightQuantBatchMatmulV2TilingASWVC::GetShapeWithDataType(uint64_t shapeSize, ge::DataType dtype) const
{
    bool is4BitInput = (dtype == ge::DT_FLOAT4_E2M1 || dtype == ge::DT_INT4);
    if (is4BitInput) {
        return shapeSize + shapeSize;
    }
    return shapeSize / static_cast<uint64_t>(ge::GetSizeByDataType(dtype));
}

uint64_t WeightQuantBatchMatmulV2TilingASWVC::GetSizeWithDataType(uint64_t shapeSize, ge::DataType dtype) const
{
    bool is4BitInput = (dtype == ge::DT_FLOAT4_E2M1 || dtype == ge::DT_INT4);
    if (is4BitInput) {
        OP_TILING_CHECK(
            shapeSize % 2 != 0,
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName_, "elements", std::to_string(shapeSize).c_str(),
                                                      "When the dtype of the input is FLOAT4 or INT4, the shape size "
                                                      "of the input must be a positive even number"),
            return 0);
        return shapeSize / 2;
    }
    return shapeSize * static_cast<uint64_t>(ge::GetSizeByDataType(dtype));
}

bool WeightQuantBatchMatmulV2TilingASWVC::CheckAntiQuantScale(uint64_t baseN, uint64_t dbL0c) const
{
    uint64_t maxScaleBaseN = dbL0c == 1 ? BASIC_BLOCK_SIZE_512 : BASIC_BLOCK_SIZE_256;
    return baseN <= maxScaleBaseN;
}

wqbmmv2_tiling::L2CacheMode WeightQuantBatchMatmulV2TilingASWVC::SetDisableL2cache(
    uint32_t mL1, uint32_t kaL1, uint32_t kbL1, uint32_t nL1) const
{
    if (!enableUncache_) {
        OP_LOGD(opName_, "enable_uncache is not set to 1, L2 uncache disabled.");
        return wqbmmv2_tiling::L2CacheMode::L2_CACHE_DEFAULT;
    }
    uint64_t totalSize = matmulInfoPtr_->mSize * matmulInfoPtr_->nSize * ge::GetSizeByDataType(matmulInfoPtr_->cDtype) +
                         matmulInfoPtr_->mSize * matmulInfoPtr_->kSize * ge::GetSizeByDataType(matmulInfoPtr_->aDtype) +
                         matmulInfoPtr_->kSize * matmulInfoPtr_->nSize * ge::GetSizeByDataType(matmulInfoPtr_->bDtype);
    wqbmmv2_tiling::L2CacheMode cacheMode = wqbmmv2_tiling::L2CacheMode::L2_CACHE_DEFAULT;
    uint64_t innerB = matmulInfoPtr_->transB ? matmulInfoPtr_->kSize : matmulInfoPtr_->nSize;
    bool flagB = matmulInfoPtr_->transB ?
                     (GetSizeWithDataType(static_cast<uint64_t>(kbL1), matmulInfoPtr_->bDtype) % L2_ALIGN_SIZE == 0UL) :
                     (GetSizeWithDataType(static_cast<uint64_t>(nL1), matmulInfoPtr_->bDtype) % L2_ALIGN_SIZE == 0UL);
    bool rightNotL2Cache = basicTiling_.baseM >= matmulInfoPtr_->mSize && adaptiveWin_.mBlockCnt <= 1UL &&
                           GetSizeWithDataType(innerB, matmulInfoPtr_->bDtype) % L2_ALIGN_SIZE == 0UL && flagB;
    if (totalSize < compileInfoPtr_->l2Size) {
        if (rightNotL2Cache) {
            cacheMode = wqbmmv2_tiling::L2CacheMode::B_L2_CACHE_DISABLE;
        }
        OP_LOGD(opName_, "L2 cache params: totalSize:%lu, flagB:%d, rightNotL2Cache:%d, cacheMode:%d.", totalSize,
                static_cast<int32_t>(flagB), static_cast<int32_t>(rightNotL2Cache), static_cast<int32_t>(cacheMode));
        return cacheMode;
    }
    uint64_t innerA = matmulInfoPtr_->transA ? matmulInfoPtr_->mSize : matmulInfoPtr_->kSize;
    bool flagA = matmulInfoPtr_->transA ?
                     (GetSizeWithDataType(static_cast<uint64_t>(mL1), matmulInfoPtr_->aDtype) % L2_ALIGN_SIZE == 0UL) :
                     (GetSizeWithDataType(static_cast<uint64_t>(kaL1), matmulInfoPtr_->aDtype) % L2_ALIGN_SIZE == 0UL);
    bool leftNotL2Cache = basicTiling_.baseN >= matmulInfoPtr_->nSize && adaptiveWin_.nBlockCnt <= 1UL &&
                          GetSizeWithDataType(innerA, matmulInfoPtr_->aDtype) % L2_ALIGN_SIZE == 0UL && flagA;
    if (leftNotL2Cache && rightNotL2Cache) {
        cacheMode = wqbmmv2_tiling::L2CacheMode::ALL_L2_CACHE_DISABLE;
    } else if (leftNotL2Cache) {
        cacheMode = wqbmmv2_tiling::L2CacheMode::A_L2_CACHE_DISABLE;
    } else if (rightNotL2Cache) {
        cacheMode = wqbmmv2_tiling::L2CacheMode::B_L2_CACHE_DISABLE;
    }
    OP_LOGD(opName_,
            "L2 cache params: totalSize:%lu, flagA:%d, flagB:%d, leftNotL2Cache:%d, rightNotL2Cache:%d, cacheMode:%d.",
            totalSize, static_cast<int32_t>(flagA), static_cast<int32_t>(flagB), static_cast<int32_t>(leftNotL2Cache),
            static_cast<int32_t>(rightNotL2Cache), static_cast<int32_t>(cacheMode));
    return cacheMode;
}

void WeightQuantBatchMatmulV2TilingASWVC::SetTilingData()
{
    tilingData_->mTailCnt = adaptiveWin_.mTailTile;
    tilingData_->nTailCnt = adaptiveWin_.nTailTile;
    tilingData_->mmadParam = static_cast<uint8_t>(shiftValue_);
    tilingData_->l2CacheDisable = SetDisableL2cache(basicTiling_.baseM, basicTiling_.stepKa * basicTiling_.baseK,
                                                    basicTiling_.stepKb * basicTiling_.baseK, basicTiling_.baseN);
}

void WeightQuantBatchMatmulV2TilingASWVC::SetBatchParams()
{
    tilingData_->batchDimAll = static_cast<uint32_t>(matmulInfoPtr_->batchY);
    tilingData_->batchA1 = matmulInfoPtr_->batchX0;
    tilingData_->batchA2 = matmulInfoPtr_->batchX1;
    tilingData_->batchA3 = matmulInfoPtr_->batchX2;
    tilingData_->batchA4 = matmulInfoPtr_->batchX3;
    tilingData_->batchB1 = matmulInfoPtr_->batchWeight0;
    tilingData_->batchB2 = matmulInfoPtr_->batchWeight1;
    tilingData_->batchB3 = matmulInfoPtr_->batchWeight2;
    tilingData_->batchB4 = matmulInfoPtr_->batchWeight3;
    tilingData_->batchC1 = matmulInfoPtr_->batchY0;
    tilingData_->batchC2 = matmulInfoPtr_->batchY1;
    tilingData_->batchC3 = matmulInfoPtr_->batchY2;
    tilingData_->batchC4 = matmulInfoPtr_->batchY3;
    tilingData_->biasWithBatch = static_cast<uint64_t>(matmulInfoPtr_->biasWithBatch);
}

ge::graphStatus WeightQuantBatchMatmulV2TilingASWVC::DoLibApiTiling()
{
    tilingData_->m = matmulInfoPtr_->mSize;
    tilingData_->n = matmulInfoPtr_->nSize;
    tilingData_->k = matmulInfoPtr_->kSize;
    tilingData_->usedCoreNum = basicTiling_.usedCoreNum;
    tilingData_->baseM = basicTiling_.baseM;
    tilingData_->baseN = basicTiling_.baseN;
    tilingData_->baseK = basicTiling_.baseK;
    tilingData_->stepKa = basicTiling_.stepKa;
    tilingData_->stepKb = basicTiling_.stepKb;
    tilingData_->isBias = matmulInfoPtr_->hasBias;
    // baseM*baseN*4B*2不超过L0C时开启L0C双缓冲（另含scale约束，见CheckAntiQuantScale）
    tilingData_->l0cDB = static_cast<uint8_t>(basicTiling_.dbL0c);
    tilingData_->l1BufferNum = static_cast<uint8_t>(runInfo_.l1BufferNum);
    MapToVcTilingData();
    return ge::GRAPH_SUCCESS;
}

void WeightQuantBatchMatmulV2TilingASWVC::MapToVcTilingData()
{
    const auto* base = tilingData_.get();
    vcTilingData_->usedCoreNum = base->usedCoreNum;
    vcTilingData_->m = base->m;
    vcTilingData_->n = base->n;
    vcTilingData_->k = base->k;
    vcTilingData_->baseM = base->baseM;
    vcTilingData_->baseN = base->baseN;
    vcTilingData_->baseK = base->baseK;
    // NZ n1 块边界约束：尾块重切分无法保证 16 对齐，v1 固定不重切
    vcTilingData_->mTailCnt = 1;
    vcTilingData_->nTailCnt = 1;
    const int32_t a16w8Shift = static_cast<int32_t>(base->mmadParam);
    int32_t vcFixShift = FIX_SHIFT_VAL_LEN_A16W16 - (FIX_SHIFT_VAL_LEN_A16W8 - a16w8Shift);
    if (vcFixShift <FIX_SHIFT_VAL_MIN_F16XF16 || vcFixShift > FIX_SHIFT_VAL_MAX_F16XF16) {
        OP_LOGW(opName_, "asw-vc fixShiftVal %d converted from a16w8 shift %d is out of valid range [%d, %d], clamped for f16xf16 mmad", vcFixShift, a16w8Shift, FIX_SHIFT_VAL_MIN_F16XF16, FIX_SHIFT_VAL_MAX_F16XF16);
        vcFixShift = vcFixShift < FIX_SHIFT_VAL_MIN_F16XF16 ? FIX_SHIFT_VAL_MIN_F16XF16 : FIX_SHIFT_VAL_MAX_F16XF16;
    }
    vcTilingData_->mmadParam = static_cast<uint8_t>(vcFixShift);
    vcTilingData_->l1BufferNum = base->l1BufferNum;
    vcTilingData_->l0cDB = base->l0cDB;
    vcTilingData_->l2CacheDisable = base->l2CacheDisable;
    vcTilingData_->batchDimAll = base->batchDimAll;
    vcTilingData_->stepKa = base->stepKa;
    vcTilingData_->stepKb = base->stepKb;
    vcTilingData_->isBias = base->isBias;
    vcTilingData_->groupSize = static_cast<uint32_t>(matmulInfoPtr_->groupSize);
    vcTilingData_->batchA1 = base->batchA1;
    vcTilingData_->batchA2 = base->batchA2;
    vcTilingData_->batchA3 = base->batchA3;
    vcTilingData_->batchA4 = base->batchA4;
    vcTilingData_->batchB1 = base->batchB1;
    vcTilingData_->batchB2 = base->batchB2;
    vcTilingData_->batchB3 = base->batchB3;
    vcTilingData_->batchB4 = base->batchB4;
    vcTilingData_->batchC1 = base->batchC1;
    vcTilingData_->batchC2 = base->batchC2;
    vcTilingData_->batchC3 = base->batchC3;
    vcTilingData_->batchC4 = base->batchC4;
    vcTilingData_->biasWithBatch = base->biasWithBatch;

    std::cout << "==== WeightQuantBatchMatmulV2ASWVC TilingData ====" << std::endl;
    std::cout << "usedCoreNum: " << vcTilingData_->usedCoreNum << std::endl;
    std::cout << "m: " << vcTilingData_->m << ", n: " << vcTilingData_->n << ", k: " << vcTilingData_->k << std::endl;
    std::cout << "baseM: " << vcTilingData_->baseM << ", baseN: " << vcTilingData_->baseN
              << ", baseK: " << vcTilingData_->baseK << std::endl;
    std::cout << "mTailCnt: " << vcTilingData_->mTailCnt << ", nTailCnt: " << vcTilingData_->nTailCnt << std::endl;
    std::cout << "mmadParam: " << static_cast<uint32_t>(vcTilingData_->mmadParam) << std::endl;
    std::cout << "l1BufferNum: " << static_cast<uint32_t>(vcTilingData_->l1BufferNum)
              << ", l0cDB: " << static_cast<uint32_t>(vcTilingData_->l0cDB)
              << ", l2CacheDisable: " << static_cast<uint32_t>(vcTilingData_->l2CacheDisable) << std::endl;
    std::cout << "batchDimAll: " << vcTilingData_->batchDimAll << std::endl;
    std::cout << "stepKa: " << vcTilingData_->stepKa << ", stepKb: " << vcTilingData_->stepKb << std::endl;
    std::cout << "isBias: " << vcTilingData_->isBias << ", groupSize: " << vcTilingData_->groupSize << std::endl;
    std::cout << "batchA1: " << vcTilingData_->batchA1 << ", batchA2: " << vcTilingData_->batchA2
              << ", batchA3: " << vcTilingData_->batchA3 << ", batchA4: " << vcTilingData_->batchA4 << std::endl;
    std::cout << "batchB1: " << vcTilingData_->batchB1 << ", batchB2: " << vcTilingData_->batchB2
              << ", batchB3: " << vcTilingData_->batchB3 << ", batchB4: " << vcTilingData_->batchB4 << std::endl;
    std::cout << "batchC1: " << vcTilingData_->batchC1 << ", batchC2: " << vcTilingData_->batchC2
              << ", batchC3: " << vcTilingData_->batchC3 << ", batchC4: " << vcTilingData_->batchC4 << std::endl;
    std::cout << "biasWithBatch: " << vcTilingData_->biasWithBatch << std::endl;
    std::cout << "tilingKey: " << GetTilingKey() << ", tilingDataSize: " << vcTilingDataSize_ << std::endl;
    std::cout << "=================================================" << std::endl;
}

uint64_t WeightQuantBatchMatmulV2TilingASWVC::GetTilingKey() const
{
    uint64_t socVersionType = WQBMMV2_SOC_SUPPORT_MMAD_S8S4;
    uint64_t subSocVersionType = WQBMMV2_DEFAULT;
    uint64_t antiquantScenario = WQBMMV2_DEFAULT;
    // 反量化在 vector 核完成（ASW 为 FIXPIPE_ANTIQUANT），算法大类归 VECTOR_ANTIQUANT
    uint64_t algorithm = WQBMMV2_ALGO_VECTOR_ANTIQUANT;
    uint64_t subAlgorithm = WQBMMV2_SUB_ALGO_ASW_VC;
    uint64_t templateCustom = static_cast<uint64_t>(Mte2Configuration::MTE2_INNER_SIZE_512_BUF_NUM_2);
    uint64_t apiConstexpr = 0UL;
    bool transA = false; // 场景约束：int4 NZ pergroup 不支持转置（IsCapable 已保证）
    bool transB = false;
    uint64_t antiquantType = static_cast<uint64_t>(matmulInfoPtr_->antiQuantType);
    uint64_t quantType = static_cast<uint64_t>(QuantType::NONE);
    bool hasAntiquantOffset = matmulInfoPtr_->hasAntiQuantOffset;
    bool hasBias = matmulInfoPtr_->hasBias;
    bool isBiasFp32 = matmulInfoPtr_->biasDtype == ge::DT_FLOAT && matmulInfoPtr_->hasBias;
    bool isWeightNz = true;
    uint64_t tilingKey = GET_TPL_TILING_KEY(socVersionType, subSocVersionType, antiquantScenario, algorithm,
                                            subAlgorithm, templateCustom, apiConstexpr, transA, transB, antiquantType,
                                            quantType, hasAntiquantOffset, hasBias, isBiasFp32, isWeightNz);
    return tilingKey;
}

ge::graphStatus WeightQuantBatchMatmulV2TilingASWVC::GetWorkspaceSize()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus WeightQuantBatchMatmulV2TilingASWVC::PostTiling()
{
    OP_LOGD(opName_, "final tiling data size: %zu", vcTilingDataSize_);
    OP_TILING_CHECK(vcTilingDataSize_ % sizeof(uint64_t) != 0,
                    OP_LOGE(opName_, "tiling data size[%zu] is not aligned to 8", vcTilingDataSize_),
                    return ge::GRAPH_FAILED);
    errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                           static_cast<const void*>(vcTilingData_.get()), vcTilingDataSize_);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "memcpy_s failed, ret=%d", ret);
        return ge::GRAPH_FAILED;
    }
    // 本平台每个 block 含 1 AIC + 1 AIV（MIX_AIC_1_1），blockDim 与 ASW 一致为 usedCoreNum 个 block
    context_->SetBlockDim(basicTiling_.usedCoreNum);
    context_->GetRawTilingData()->SetDataSize(vcTilingDataSize_);
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("WeightQuantBatchMatmulV2", WeightQuantBatchMatmulV2TilingASWVC, ASW_VC_PRIORITY);
} // namespace weight_quant_batch_matmul_v2
} // namespace optiling
