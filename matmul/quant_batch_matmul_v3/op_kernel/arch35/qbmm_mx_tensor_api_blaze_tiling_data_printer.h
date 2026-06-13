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
 * \file quant_matmul_activation_quant_tiling_data_printer.h
 * \brief Printer utility for QuantMatmulActivationQuantTilingData
 */

#pragma once
#include "quant_batch_matmul_v3_tiling_data.h"

__aicore__ inline void PrintQuantBatchMatmulV3BasicAPIDataParams(const DequantBmm::QuantBatchMatmulV3BasicAPIDataParams& params)
{
    AscendC::PRINTF("=== QuantBatchMatmulV3BasicAPIDataParams ===\n");
    AscendC::PRINTF("batchA: %u, batchB: %u, batchC: %u\n", params.batchA, params.batchB, params.batchC);
    AscendC::PRINTF("batchA1: %u, batchA2: %u, batchA3: %u, batchA4: %u\n", 
                    params.batchA1, params.batchA2, params.batchA3, params.batchA4);
    AscendC::PRINTF("batchB1: %u, batchB2: %u, batchB3: %u, batchB4: %u\n", 
                    params.batchB1, params.batchB2, params.batchB3, params.batchB4);
    AscendC::PRINTF("batchC1: %u, batchC2: %u, batchC3: %u, batchC4: %u\n", 
                    params.batchC1, params.batchC2, params.batchC3, params.batchC4);
    AscendC::PRINTF("x1QuantMode: %u, x2QuantMode: %u\n", params.x1QuantMode, params.x2QuantMode);
    AscendC::PRINTF("biasThreeDim: %u, biasDtype: %u\n", params.biasThreeDim, params.biasDtype);
    AscendC::PRINTF("groupSizeM: %u, groupSizeN: %u, groupSizeK: %u\n", 
                    params.groupSizeM, params.groupSizeN, params.groupSizeK);
}
__aicore__ inline void PrintBasicAPICubeTiling(const DequantBmm::BasicAPICubeTiling& matmulTiling)
{
    AscendC::PRINTF("=== BasicAPICubeTiling ===\n");
    AscendC::PRINTF("m: %u, n: %u, k: %u\n", matmulTiling.m, matmulTiling.n, matmulTiling.k);
    AscendC::PRINTF("baseM: %u, baseN: %u, baseK: %u\n", 
                    matmulTiling.baseM, matmulTiling.baseN, matmulTiling.baseK);
    AscendC::PRINTF("scaleKL1: %u\n", matmulTiling.scaleKL1);
    AscendC::PRINTF("stepKa: %u, stepKb: %u\n", matmulTiling.stepKa, matmulTiling.stepKb);
    AscendC::PRINTF("scaleFactorA: %u, scaleFactorB: %u\n", 
                    matmulTiling.scaleFactorA, matmulTiling.scaleFactorB);
    AscendC::PRINTF("nBufferNum: %u, isBias: %u, dbL0C: %u, reserved: %u\n", 
                    matmulTiling.nBufferNum, matmulTiling.isBias, matmulTiling.dbL0C, matmulTiling.reserved);
}
__aicore__ inline void PrintSlidingWindowParams(const DequantBmm::SlidingWindowParams& adaptiveSlidingWin)
{
    AscendC::PRINTF("=== SlidingWindowParams ===\n");
    AscendC::PRINTF("mTailTile: %u, nTailTile: %u\n", adaptiveSlidingWin.mTailTile, adaptiveSlidingWin.nTailTile);
    AscendC::PRINTF("mBaseTailSplitCnt: %u, nBaseTailSplitCnt: %u\n", 
                    adaptiveSlidingWin.mBaseTailSplitCnt, adaptiveSlidingWin.nBaseTailSplitCnt);
    AscendC::PRINTF("mTailMain: %u, nTailMain: %u\n", adaptiveSlidingWin.mTailMain, adaptiveSlidingWin.nTailMain);
}
__aicore__ inline void PrintQuantMatmulActivationQuantTilingData(const DequantBmm::QuantBatchMatmulV3BasicAPITilingData& tilingData)
{
    AscendC::PRINTF("\n========== QuantMatmulActivationQuantTilingData ==========\n");
    PrintQuantBatchMatmulV3BasicAPIDataParams(tilingData.params);
    PrintBasicAPICubeTiling(tilingData.matmulTiling);
    PrintSlidingWindowParams(tilingData.adaptiveSlidingWin);
    AscendC::PRINTF("==========================================================\n\n");
}