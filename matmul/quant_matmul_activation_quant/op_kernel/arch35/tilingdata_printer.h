#pragma once
#include "quant_matmul_activation_quant_tiling_data.h"

__aicore__ inline void PrintQuantBatchMatmulV3BasicAPITiling(const DequantBmm::QuantBatchMatmulV3BasicAPITilingData& t)
{
    AscendC::PRINTF("QuantBatchMatmulV3BasicAPITilingData {\n");
    AscendC::PRINTF("  params {\n");
    AscendC::PRINTF("    batchA=%u batchB=%u batchC=%u\n", t.params.batchA, t.params.batchB, t.params.batchC);
    AscendC::PRINTF("    batchA1=%u batchA2=%u batchA3=%u batchA4=%u\n",
                    t.params.batchA1, t.params.batchA2, t.params.batchA3, t.params.batchA4);
    AscendC::PRINTF("    batchB1=%u batchB2=%u batchB3=%u batchB4=%u\n",
                    t.params.batchB1, t.params.batchB2, t.params.batchB3, t.params.batchB4);
    AscendC::PRINTF("    batchC1=%u batchC2=%u batchC3=%u batchC4=%u\n",
                    t.params.batchC1, t.params.batchC2, t.params.batchC3, t.params.batchC4);
    AscendC::PRINTF("    x1QuantMode=%u x2QuantMode=%u biasThreeDim=%u biasDtype=%u\n",
                    t.params.x1QuantMode, t.params.x2QuantMode, t.params.biasThreeDim, t.params.biasDtype);
    AscendC::PRINTF("    groupSizeM=%u groupSizeN=%u groupSizeK=%u\n",
                    t.params.groupSizeM, t.params.groupSizeN, t.params.groupSizeK);
    AscendC::PRINTF("  }\n");
    AscendC::PRINTF("  matmulTiling {\n");
    AscendC::PRINTF("    m=%u n=%u k=%u\n", t.matmulTiling.m, t.matmulTiling.n, t.matmulTiling.k);
    AscendC::PRINTF("    baseM=%u baseN=%u baseK=%u\n",
                    t.matmulTiling.baseM, t.matmulTiling.baseN, t.matmulTiling.baseK);
    AscendC::PRINTF("    kAL1=%u kBL1=%u scaleKL1=%u\n",
                    t.matmulTiling.kAL1, t.matmulTiling.kBL1, t.matmulTiling.scaleKL1);
    AscendC::PRINTF("    nBufferNum=%u isBias=%u dbL0C=%u reserved0=%u\n",
                    (uint32_t)t.matmulTiling.nBufferNum, (uint32_t)t.matmulTiling.isBias,
                    (uint32_t)t.matmulTiling.dbL0C, (uint32_t)t.matmulTiling.reserved0);
    AscendC::PRINTF("  }\n");
    AscendC::PRINTF("  adaptiveSlidingWin {\n");
    AscendC::PRINTF("    mTailTile=%u nTailTile=%u\n",
                    t.adaptiveSlidingWin.mTailTile, t.adaptiveSlidingWin.nTailTile);
    AscendC::PRINTF("    mBaseTailSplitCnt=%u nBaseTailSplitCnt=%u\n",
                    t.adaptiveSlidingWin.mBaseTailSplitCnt, t.adaptiveSlidingWin.nBaseTailSplitCnt);
    AscendC::PRINTF("    mTailMain=%u nTailMain=%u\n",
                    t.adaptiveSlidingWin.mTailMain, t.adaptiveSlidingWin.nTailMain);
    AscendC::PRINTF("  }\n");
    AscendC::PRINTF("}\n");
}

__aicore__ inline void PrintQuantMatmulActivationQuantTiling(const QMMAQ::QuantMatmulActivationQuantTilingData& t)
{
    AscendC::PRINTF("QuantMatmulActivationQuantTilingData {\n");
    PrintQuantBatchMatmulV3BasicAPITiling(t.mmTilingData);
    AscendC::PRINTF("  activationType: %u\n", (uint32_t)t.activationType);
    AscendC::PRINTF("  scaleAlg: %u\n", (uint32_t)t.scaleAlg);
    AscendC::PRINTF("  roundMode: %u\n", (uint32_t)t.roundMode);
    AscendC::PRINTF("  dstTypeMax: %f\n", (float)t.dstTypeMax);
    AscendC::PRINTF("}\n");
}