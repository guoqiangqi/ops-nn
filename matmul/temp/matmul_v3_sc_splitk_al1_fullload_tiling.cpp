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
 * \file matmul_v3_sc_splitk_al1_fullload_tiling.cpp
 * \brief Tiling strategy for Single Core Split K with AL1 Full Load template
 * 
 * 临时文件，实现后需合并到 matmul_v3_base_tiling.cpp
 */

#include "matmul_v3_base_tiling.h"
#include "util/math_util.h"
#include "log/log.h"

using namespace optiling::matmul_v3;
using Ops::NN::MathUtil;

namespace {

constexpr uint64_t AL1_FULLLOAD_M_MAX = 256;
constexpr uint64_t AL1_FULLLOAD_K_MIN = 4096;
constexpr uint64_t AL1_FULLLOAD_N_MIN = 4096;
constexpr uint64_t L1_SIZE_910B = 512 * 1024;
constexpr uint64_t BIAS_TABLE_SIZE = 1024;
constexpr uint64_t C0_SIZE_FP16 = 16;
constexpr uint64_t DEFAULT_BASE_M = 128;
constexpr uint64_t DEFAULT_BASE_N = 256;
constexpr uint64_t DEFAULT_BASE_K = 64;

}

namespace optiling {
namespace matmul_v3 {

bool MatmulV3BaseTiling::IsSupportSingleCoreSplitKAL1FullLoad() const
{
    if (!compileInfo_.supportL0c2out) {
        OP_LOGI(args_.opName, "Not support L0c2out, skip AL1 full load split K template");
        return false;
    }

    if (args_.isATrans) {
        OP_LOGI(args_.opName, "A transposed not supported yet, skip AL1 full load split K template");
        return false;
    }

    if (args_.mValue > AL1_FULLLOAD_M_MAX) {
        OP_LOGI(args_.opName, "M=%lu > %lu, skip AL1 full load split K template",
            args_.mValue, AL1_FULLLOAD_M_MAX);
        return false;
    }

    if (args_.kValue < AL1_FULLLOAD_K_MIN) {
        OP_LOGI(args_.opName, "K=%lu < %lu, skip AL1 full load split K template",
            args_.kValue, AL1_FULLLOAD_K_MIN);
        return false;
    }

    if (args_.nValue < AL1_FULLLOAD_N_MIN) {
        OP_LOGI(args_.opName, "N=%lu < %lu, skip AL1 full load split K template",
            args_.nValue, AL1_FULLLOAD_N_MIN);
        return false;
    }

    return true;
}

bool MatmulV3BaseTiling::DoSingleCoreSplitKAL1FullLoadTiling()
{
    OP_LOGI(args_.opName, "Start DoSingleCoreSplitKAL1FullLoadTiling");

    if (!IsSupportSingleCoreSplitKAL1FullLoad()) {
        return false;
    }

    MatmulV3RunInfo tmpRunInfo = runInfo_;

    tmpRunInfo.baseM = DEFAULT_BASE_M;
    tmpRunInfo.baseN = args_.hasBias ? DEFAULT_BASE_N : DEFAULT_BASE_M;
    tmpRunInfo.baseK = DEFAULT_BASE_K;

    if (args_.hasBias) {
        if (tmpRunInfo.baseN * aDtypeSize_ >= BIAS_TABLE_SIZE) {
            tmpRunInfo.baseN = BIAS_TABLE_SIZE / aDtypeSize_;
            tmpRunInfo.baseN = ops::FloorAlign(tmpRunInfo.baseN, BASIC_ALIGN_16);
        }
    }

    tmpRunInfo.stepM = 1;
    tmpRunInfo.stepN = 1;

    uint64_t totalL1Size = compileInfo_.l1Size;
    uint64_t biasL1Size = args_.hasBias ? tmpRunInfo.baseN * DATA_SIZE_FP32 : 0;
    uint64_t availableL1Size = totalL1Size - biasL1Size;
    uint64_t halfL1Size = availableL1Size / 2;

    uint64_t maxAL1Size = halfL1Size;
    uint64_t maxBL1Size = halfL1Size;

    uint64_t aL1ElementCount = maxAL1Size / aDtypeSize_;
    uint64_t bL1ElementCount = maxBL1Size / bDtypeSize_;

    uint64_t singleCoreKFromAL1 = aL1ElementCount / args_.mValue;
    singleCoreKFromAL1 = ops::FloorAlign(singleCoreKFromAL1, C0_SIZE_FP16);
    singleCoreKFromAL1 = std::max(singleCoreKFromAL1, tmpRunInfo.baseK);

    uint64_t nAlignForBL1 = ops::CeilAlign(tmpRunInfo.baseN, C0_SIZE_FP16);
    uint64_t singleCoreKFromBL1 = bL1ElementCount / (nAlignForBL1 * tmpRunInfo.baseK);
    singleCoreKFromBL1 = ops::FloorAlign(singleCoreKFromBL1, BASIC_ALIGN_16);
    singleCoreKFromBL1 = std::max(singleCoreKFromBL1, tmpRunInfo.baseK);

    tmpRunInfo.singleCoreK = std::min(singleCoreKFromAL1, singleCoreKFromBL1);
    tmpRunInfo.singleCoreK = std::min(tmpRunInfo.singleCoreK, args_.kValue);
    tmpRunInfo.singleCoreK = ops::CeilAlign(tmpRunInfo.singleCoreK, tmpRunInfo.baseK);

    uint64_t depthA1 = tmpRunInfo.singleCoreK / tmpRunInfo.baseK;
    uint64_t depthB1 = tmpRunInfo.singleCoreK / tmpRunInfo.baseK;

    tmpRunInfo.depthA1 = depthA1;
    tmpRunInfo.depthB1 = depthB1;
    tmpRunInfo.stepKa = depthA1;
    tmpRunInfo.stepKb = depthB1;

    uint64_t nCnt = MathUtil::CeilDivision(args_.nValue, tmpRunInfo.baseN * tmpRunInfo.stepN);
    uint64_t usedCoreNum = std::min(nCnt, compileInfo_.aicNum);
    tmpRunInfo.usedCoreNum = usedCoreNum;

    uint64_t singleCoreN = MathUtil::CeilDivision(args_.nValue, usedCoreNum);
    singleCoreN = ops::CeilAlign(singleCoreN, BASIC_ALIGN_16);
    singleCoreN = std::min(singleCoreN, args_.nValue);
    tmpRunInfo.singleCoreN = singleCoreN;

    tmpRunInfo.singleCoreM = args_.mValue;

    tmpRunInfo.iterateOrder = 0;
    tmpRunInfo.dbL0A = 1;
    tmpRunInfo.dbL0B = 1;
    tmpRunInfo.dbL0c = 1;

    uint64_t actualAL1Size = tmpRunInfo.singleCoreM * tmpRunInfo.singleCoreK * aDtypeSize_;
    uint64_t nAlignForC0 = ops::CeilAlign(tmpRunInfo.singleCoreN, C0_SIZE_FP16);
    uint64_t actualBL1Size = nAlignForC0 * tmpRunInfo.singleCoreK * bDtypeSize_;
    uint64_t actualBiasL1Size = args_.hasBias ? tmpRunInfo.baseN * DATA_SIZE_FP32 : 0;
    uint64_t totalActualL1Size = actualAL1Size + actualBL1Size + actualBiasL1Size;

    if (totalActualL1Size > totalL1Size) {
        OP_LOGI(args_.opName, "L1 size overflow: AL1=%lu + BL1=%lu + Bias=%lu = %lu > %lu",
            actualAL1Size, actualBL1Size, actualBiasL1Size, totalActualL1Size, totalL1Size);
        
        while (tmpRunInfo.singleCoreK > tmpRunInfo.baseK && totalActualL1Size > totalL1Size) {
            tmpRunInfo.singleCoreK -= tmpRunInfo.baseK;
            depthA1 = tmpRunInfo.singleCoreK / tmpRunInfo.baseK;
            depthB1 = tmpRunInfo.singleCoreK / tmpRunInfo.baseK;
            tmpRunInfo.depthA1 = depthA1;
            tmpRunInfo.depthB1 = depthB1;
            tmpRunInfo.stepKa = depthA1;
            tmpRunInfo.stepKb = depthB1;

            actualAL1Size = tmpRunInfo.singleCoreM * tmpRunInfo.singleCoreK * aDtypeSize_;
            actualBL1Size = nAlignForC0 * tmpRunInfo.singleCoreK * bDtypeSize_;
            totalActualL1Size = actualAL1Size + actualBL1Size + actualBiasL1Size;
        }

        if (totalActualL1Size > totalL1Size) {
            OP_LOGI(args_.opName, "L1 size still overflow after adjustment, skip template");
            return false;
        }
    }

    OP_LOGI(args_.opName, "AL1 Full Load Split K Tiling: M=%lu, N=%lu, K=%lu, "
        "singleCoreM=%lu, singleCoreN=%lu, singleCoreK=%lu, "
        "baseM=%lu, baseN=%lu, baseK=%lu, "
        "depthA1=%lu, depthB1=%lu, usedCoreNum=%lu",
        args_.mValue, args_.nValue, args_.kValue,
        tmpRunInfo.singleCoreM, tmpRunInfo.singleCoreN, tmpRunInfo.singleCoreK,
        tmpRunInfo.baseM, tmpRunInfo.baseN, tmpRunInfo.baseK,
        tmpRunInfo.depthA1, tmpRunInfo.depthB1, tmpRunInfo.usedCoreNum);

    if (!CheckSingleTilingOk(tmpRunInfo)) {
        OP_LOGI(args_.opName, "CheckSingleTilingOk failed");
        return false;
    }

    runInfo_ = tmpRunInfo;
    runInfo_.needUpdate = true;
    tilingEnable_.tilingEnableFullLoad = TilingEnableFullLoad::AL1_FULLLOAD;
    tilingEnable_.tilingEnableSplitCore = TilingEnableSplitCore::SINGLE_CORE_SPLIT_K;

    return true;
}

}
}