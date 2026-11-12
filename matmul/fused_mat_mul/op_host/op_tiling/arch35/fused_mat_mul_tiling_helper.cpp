/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file fused_mat_mul_tiling_helper.cpp
 * \brief Shared vector epilogue tiling calculations.
 */
#include "fused_mat_mul_tiling_helper.h"

#include <algorithm>

#include "matmul/common/op_host/math_util_nn.h"

namespace optiling {
namespace fused_matmul {
using namespace matmul_v3_advanced;

MatMulV3L0C2Out FusedMatMulTilingHelper::GetVectorOutputMode(const MatmulV3CompileInfo& compileInfo)
{
    return MatMulV3TilingHelper::GetAivToAicRatio(compileInfo) == NUM_ONE ? MatMulV3L0C2Out::ND_FIXPIPE_1_1 :
                                                                            MatMulV3L0C2Out::ND_FIXPIPE_1_2;
}

bool FusedMatMulTilingHelper::AdjustBasicTile(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args,
                                              MatMulV3RunInfo& runInfo, uint64_t batch)
{
    if (MatMulV3TilingHelper::GetAivToAicRatio(compileInfo) != NUM_ONE) {
        return true;
    }
    // A single AIV holds the complete FP32 accumulator and up to two GELU scratch rows.
    // This budget also covers the FP16/BF16 staging row used by sigmoid and scale_add.
    runInfo.baseM = std::min(runInfo.baseM, BASIC_BLOCK_SIZE_128);
    runInfo.baseN = std::min(runInfo.baseN, BASIC_BLOCK_SIZE_128);
    auto fits = [&]() {
        const uint64_t accBytes = runInfo.baseM * runInfo.baseN * DATA_SIZE_FP32;
        const uint64_t scratchBytes = NUM_TWO * runInfo.baseN * DATA_SIZE_FP32;
        return accBytes + scratchBytes <= compileInfo.ubSize && accBytes <= compileInfo.l0CSize;
    };
    while (!fits()) {
        uint64_t& base = runInfo.baseM >= runInfo.baseN ? runInfo.baseM : runInfo.baseN;
        if (base <= BASIC_BLOCK_SIZE_16) {
            return false;
        }
        base = std::max(BASIC_BLOCK_SIZE_16, ops::FloorAlign(base / NUM_TWO, BASIC_BLOCK_SIZE_16));
    }
    runInfo.stepM = BASE_STEP;
    runInfo.stepN = BASE_STEP;
    const uint64_t tileCnt = ops::CeilDiv(args.mValue, runInfo.baseM) * ops::CeilDiv(args.nValue, runInfo.baseN);
    runInfo.usedCoreNum = std::min(compileInfo.aicNum, batch * tileCnt);
    runInfo.singleCoreM = runInfo.baseM;
    runInfo.singleCoreN = runInfo.baseN;
    runInfo.mBaseTailSplitCnt = INIT_SPLIT_CNT;
    runInfo.nBaseTailSplitCnt = INIT_SPLIT_CNT;
    runInfo.tailInfo.mCnt = INIT_SPLIT_CNT;
    runInfo.tailInfo.nCnt = INIT_SPLIT_CNT;
    runInfo.tailInfo.mTailMain = INIT_SPLIT_VALUE;
    runInfo.tailInfo.nTailMain = INIT_SPLIT_VALUE;
    runInfo.dbL0C = runInfo.baseM * runInfo.baseN * DATA_SIZE_FP32 * DB_SIZE <= compileInfo.l0CSize ? DB_SIZE :
                                                                                                      DB_OFF_SIZE;
    runInfo.mixInfo.ubDB = DB_OFF_SIZE;
    MatMulV3TilingHelper::CalL1Tiling(compileInfo, args, runInfo);
    return runInfo.usedCoreNum != 0;
}

bool FusedMatMulTilingHelper::CheckGeluStreamKTile(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args,
                                                   const MatMulV3RunInfo& runInfo)
{
    if (MatMulV3TilingHelper::GetAivToAicRatio(compileInfo) != NUM_ONE) {
        return true;
    }
    // MM can rebalance its candidate during admission. GELU only supports pure SK.
    const uint64_t tileCnt = ops::CeilDiv(args.mValue, runInfo.baseM) * ops::CeilDiv(args.nValue, runInfo.baseN);
    const uint64_t kParts = runInfo.tailInfo.kCnt;
    if (tileCnt > compileInfo.aicNum / NUM_TWO || kParts < NUM_TWO) {
        return false;
    }
    const uint64_t kAlign = !args.isATrans || args.isBTrans ? BASIC_BLOCK_K_256_BYTE / args.aDtypeSize :
                                                              BASIC_BLOCK_SIZE_16;
    if (ops::CeilAlign(ops::CeilDiv(args.kValue, kParts), kAlign) >= args.kValue) {
        return false;
    }
    const uint64_t rowElems = ops::CeilAlign(runInfo.baseN, BASIC_BLOCK_SIZE_32);
    return compileInfo.aicNum != 0 && rowElems <= compileInfo.ubSize / DATA_SIZE_FP32 / compileInfo.aicNum;
}

} // namespace fused_matmul
} // namespace optiling
