/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file ada_layer_norm_grad_tiling.h
 * \brief
 */

#ifndef ADA_LAYER_NORM_GRAD_TILING_H
#define ADA_LAYER_NORM_GRAD_TILING_H

#include "register/tilingdata_base.h"
#include "log/log.h"
#include "error_util.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "tiling_base/tiling_base.h"
#include "op_common/op_host/util/platform_util.h"
#include "tiling_base/tiling_templates_registry.h"



namespace optiling
{
constexpr uint64_t LNG_TEMPLATE_KEY_WEIGHT = 100;
constexpr uint64_t LNG_DETERMINISTIC_KEY_WEIGHT = 10;
constexpr uint64_t B32_BLOCK_ALIGN_NUM = 8;
constexpr uint64_t B16_BLOCK_ALIGN_NUM = 16;
constexpr uint64_t BLOCK_SIZE = 32;
constexpr uint64_t FLOAT_SIZE = 4;
constexpr uint64_t HALF_SIZE = 2;
const uint64_t ULONG_BIT_LEN = 64;

BEGIN_TILING_DATA_DEF(AdaLayerNormGradTilingData)
TILING_DATA_FIELD_DEF(uint32_t, colSize);
TILING_DATA_FIELD_DEF(uint32_t, rowSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad, AdaLayerNormGradTilingData)

// AdaLayerNormGradTilingDataTranspose
// BEGIN_TILING_DATA_DEF(AdaLayerNormGradTilingDataTranspose)
// TILING_DATA_FIELD_DEF(uint64_t, row);                          // 输入tensor的行
// TILING_DATA_FIELD_DEF(uint64_t, col);                          // 输入tensor的列，即reduce的轴
// TILING_DATA_FIELD_DEF(uint64_t, blockDim);                     // 实际使用的core数量
// TILING_DATA_FIELD_DEF(uint64_t, blockFormer);                  // 整核处理的row大小
// TILING_DATA_FIELD_DEF(uint64_t, blockTail);                    // 尾核处理的row大小
// TILING_DATA_FIELD_DEF(uint64_t, ubFormer);                     // ub整循环处理的row大小
// TILING_DATA_FIELD_DEF(uint64_t, ubLoopOfFormerBlock);          // 整核处理的ub循环次数
// TILING_DATA_FIELD_DEF(uint64_t, ubLoopOfTailBlock);            // 尾核处理的ub循环次数
// TILING_DATA_FIELD_DEF(uint64_t, ubTailOfFormerBlock);          // 整核ub尾循环处理的row大小
// TILING_DATA_FIELD_DEF(uint64_t, ubTailOfTailBlock);            // 尾核ub尾循环处理的row大小
// TILING_DATA_FIELD_DEF(uint64_t, bFormer);                      // ubFormer借轴大小，ubFormer->16*bFormer
// TILING_DATA_FIELD_DEF(uint64_t, dichotomizeAddDiffSize);       // row与小于row的最近二次幂的差值
// TILING_DATA_FIELD_DEF(uint64_t, deterministicComputeWspSize);  // 确定性计算需要的pdGamma或pdBeta workspace size大小
// TILING_DATA_FIELD_DEF(float, coefficient);                     // 1/col
// TILING_DATA_FIELD_DEF(float, placeHolder);
// END_TILING_DATA_DEF;

// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_301, AdaLayerNormGradTilingDataTranspose)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_302, AdaLayerNormGradTilingDataTranspose)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_303, AdaLayerNormGradTilingDataTranspose)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_304, AdaLayerNormGradTilingDataTranspose)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_305, AdaLayerNormGradTilingDataTranspose)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_311, AdaLayerNormGradTilingDataTranspose)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_312, AdaLayerNormGradTilingDataTranspose)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_313, AdaLayerNormGradTilingDataTranspose)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_314, AdaLayerNormGradTilingDataTranspose)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_315, AdaLayerNormGradTilingDataTranspose)

// AdaLayerNormGradTilingDataWorkspace
// BEGIN_TILING_DATA_DEF(AdaLayerNormGradTilingDataWorkspace)
// TILING_DATA_FIELD_DEF(int64_t, row);
// TILING_DATA_FIELD_DEF(int64_t, col);
// TILING_DATA_FIELD_DEF(int64_t, blockNum);
// TILING_DATA_FIELD_DEF(int64_t, blockFormer);
// TILING_DATA_FIELD_DEF(int64_t, blockTail);
// TILING_DATA_FIELD_DEF(int64_t, ubLoop);
// TILING_DATA_FIELD_DEF(int64_t, ubFormer);
// TILING_DATA_FIELD_DEF(int64_t, ubTail);
// TILING_DATA_FIELD_DEF(int64_t, colAlignM);
// TILING_DATA_FIELD_DEF(int64_t, colAlignV);
// END_TILING_DATA_DEF;

// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_201, AdaLayerNormGradTilingDataWorkspace)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_202, AdaLayerNormGradTilingDataWorkspace)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_203, AdaLayerNormGradTilingDataWorkspace)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_204, AdaLayerNormGradTilingDataWorkspace)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_205, AdaLayerNormGradTilingDataWorkspace)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_211, AdaLayerNormGradTilingDataWorkspace)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_212, AdaLayerNormGradTilingDataWorkspace)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_213, AdaLayerNormGradTilingDataWorkspace)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_214, AdaLayerNormGradTilingDataWorkspace)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_215, AdaLayerNormGradTilingDataWorkspace)

// AdaLayerNormGradTilingDataSingleRead
// BEGIN_TILING_DATA_DEF(AdaLayerNormGradTilingDataSingleRead)
// TILING_DATA_FIELD_DEF(int64_t, row);
// TILING_DATA_FIELD_DEF(int64_t, col);
// TILING_DATA_FIELD_DEF(int64_t, colAlignM);
// TILING_DATA_FIELD_DEF(int64_t, colAlignV);
// TILING_DATA_FIELD_DEF(int64_t, blockNum);
// TILING_DATA_FIELD_DEF(int64_t, blockFormer);
// TILING_DATA_FIELD_DEF(int64_t, blockTail);
// TILING_DATA_FIELD_DEF(int64_t, ubFormer);
// TILING_DATA_FIELD_DEF(int64_t, ubLoopOfFormerBlock);
// TILING_DATA_FIELD_DEF(int64_t, ubLoopOfTailBlock);
// TILING_DATA_FIELD_DEF(int64_t, ubTailOfFormerBlock);
// TILING_DATA_FIELD_DEF(int64_t, ubTailOfTailBlock);
// TILING_DATA_FIELD_DEF(int64_t, bufferElemNums);
// END_TILING_DATA_DEF;

// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_101, AdaLayerNormGradTilingDataSingleRead)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_102, AdaLayerNormGradTilingDataSingleRead)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_103, AdaLayerNormGradTilingDataSingleRead)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_104, AdaLayerNormGradTilingDataSingleRead)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_105, AdaLayerNormGradTilingDataSingleRead)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_111, AdaLayerNormGradTilingDataSingleRead)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_112, AdaLayerNormGradTilingDataSingleRead)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_113, AdaLayerNormGradTilingDataSingleRead)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_114, AdaLayerNormGradTilingDataSingleRead)
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_115, AdaLayerNormGradTilingDataSingleRead)

// AdaLayerNormGradTilingDataCommon
BEGIN_TILING_DATA_DEF(AdaLayerNormGradTilingDataCommon)
TILING_DATA_FIELD_DEF(int64_t, batch);
TILING_DATA_FIELD_DEF(int64_t, seq);
TILING_DATA_FIELD_DEF(int64_t, row);
TILING_DATA_FIELD_DEF(int64_t, col);
TILING_DATA_FIELD_DEF(int64_t, colAlignM);
TILING_DATA_FIELD_DEF(int64_t, colAlignV);
TILING_DATA_FIELD_DEF(int64_t, blockNum);
TILING_DATA_FIELD_DEF(int64_t, blockFormer);
TILING_DATA_FIELD_DEF(int64_t, blockTail);
TILING_DATA_FIELD_DEF(int64_t, ubFormer);
TILING_DATA_FIELD_DEF(int64_t, ubLoopOfFormerBlock);
TILING_DATA_FIELD_DEF(int64_t, ubLoopOfTailBlock);
TILING_DATA_FIELD_DEF(int64_t, ubTailOfFormerBlock);
TILING_DATA_FIELD_DEF(int64_t, ubTailOfTailBlock);
TILING_DATA_FIELD_DEF(int64_t, wholeBufferBytes);
TILING_DATA_FIELD_DEF(int64_t, lastRBufferBytes);
TILING_DATA_FIELD_DEF(int64_t, nlastRBufferBytes);
TILING_DATA_FIELD_DEF(int64_t, lastBrcbBufferBytes);
TILING_DATA_FIELD_DEF(int64_t, blockFormerScaleBufferBytes);//每个block计算batch数的scale行
TILING_DATA_FIELD_DEF(int64_t, blockTailScaleBufferBytes);
TILING_DATA_FIELD_DEF(int64_t, wholeBufferElemNums);
TILING_DATA_FIELD_DEF(int64_t, blockFormerScaleBufferElemNums);
TILING_DATA_FIELD_DEF(int64_t, blockTailScaleBufferElemNums);

END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_401, AdaLayerNormGradTilingDataCommon)
REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_402, AdaLayerNormGradTilingDataCommon)
REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_403, AdaLayerNormGradTilingDataCommon)
REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_404, AdaLayerNormGradTilingDataCommon)
REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_405, AdaLayerNormGradTilingDataCommon)
REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_411, AdaLayerNormGradTilingDataCommon)
REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_412, AdaLayerNormGradTilingDataCommon)
REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_413, AdaLayerNormGradTilingDataCommon)
REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_414, AdaLayerNormGradTilingDataCommon)
REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_415, AdaLayerNormGradTilingDataCommon)

// AdaLayerNormGradTilingDataRecompute
// BEGIN_TILING_DATA_DEF(AdaLayerNormGradTilingDataRecompute)
// TILING_DATA_FIELD_DEF(int64_t, row);
// TILING_DATA_FIELD_DEF(int64_t, col);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaMainBlockFactor);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaNloopMainBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaNtailMainBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaNloopTailBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaNtailTailBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaMtail);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaBasicBlockLoop);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaMainFoldCount);
// TILING_DATA_FIELD_DEF(int64_t, backwardMainBlockFactor);
// TILING_DATA_FIELD_DEF(int64_t, backwardMainBlockCount);
// TILING_DATA_FIELD_DEF(int64_t, backwardTailBlockCount);
// TILING_DATA_FIELD_DEF(int64_t, backwardTailBlockFactor);
// TILING_DATA_FIELD_DEF(int64_t, backwardMLoopMain);
// TILING_DATA_FIELD_DEF(int64_t, backwardMLoopTail);
// TILING_DATA_FIELD_DEF(int64_t, backwardMLoopTailTail);
// TILING_DATA_FIELD_DEF(int64_t, backwardMTailTail);
// TILING_DATA_FIELD_DEF(int64_t, backwardNLoopMain);
// TILING_DATA_FIELD_DEF(int64_t, backwardNTotalLoopMain);
// TILING_DATA_FIELD_DEF(int64_t, backwardNLoopTail);
// TILING_DATA_FIELD_DEF(int64_t, backwardBasicBlockLoop);
// TILING_DATA_FIELD_DEF(int64_t, backwardMainFoldCount);
// TILING_DATA_FIELD_DEF(int64_t, backwardNfactorBlockAligned);
// TILING_DATA_FIELD_DEF(int64_t, backwardMfactorBlockAligned);
// TILING_DATA_FIELD_DEF(int64_t, backwardCeilVLCount);
// TILING_DATA_FIELD_DEF(int64_t, backwardFoldPoint);
// TILING_DATA_FIELD_DEF(int64_t, backwardFoldSize);
// TILING_DATA_FIELD_DEF(int32_t, gammaBetaBlockDim);
// TILING_DATA_FIELD_DEF(int32_t, gammaBetaCacheBufferCount);
// TILING_DATA_FIELD_DEF(int32_t, gammaBetaResultCacheID);
// TILING_DATA_FIELD_DEF(int32_t, gammaBetaNfactor);
// TILING_DATA_FIELD_DEF(int32_t, gammaBetaMfactor);
// TILING_DATA_FIELD_DEF(int32_t, backwardBlockDim);
// TILING_DATA_FIELD_DEF(int32_t, backwardMfactor);
// TILING_DATA_FIELD_DEF(int32_t, backwardNfactor);
// TILING_DATA_FIELD_DEF(int32_t, backwardCacheBufferCountMain);
// TILING_DATA_FIELD_DEF(int32_t, backwardResultCacheIDMain);
// TILING_DATA_FIELD_DEF(int32_t, pdxIsRequire);
// TILING_DATA_FIELD_DEF(int32_t, pdgammaIsRequire);
// TILING_DATA_FIELD_DEF(int32_t, pdbetaIsRequire);
// END_TILING_DATA_DEF;
// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_500, AdaLayerNormGradTilingDataRecompute)


// AdaLayerNormGradTilingDataGroupedReduceBigM
// BEGIN_TILING_DATA_DEF(AdaLayerNormGradTilingDataGroupedReduceBigM)
// TILING_DATA_FIELD_DEF(int64_t, row);
// TILING_DATA_FIELD_DEF(int64_t, col);

// TILING_DATA_FIELD_DEF(int64_t, gammaBetaUsableBlocks);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaMPerBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaMReminder);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaNloop);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaNtail);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaMfactorBlockAligned);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaNfactorBlockAligned);
// TILING_DATA_FIELD_DEF(int64_t, gammabetaMToProcessMainBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammabetaMLoopMainBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammabetaMTotalLoopMainBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammabetaMTailMainBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammabetaBasicBlockLoopMainBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammabetaMainFoldCountMainBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammabetaCacheBufferCountMainBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammabetaResultCacheIDMainBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammabetaMToProcessTailBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammabetaMLoopTailBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammabetaMTotalLoopTailBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammabetaMTailTailBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammabetaBasicBlockLoopTailBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammabetaMainFoldCountTailBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammabetaCacheBufferCountTailBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammabetaResultCacheIDTailBlock);

// TILING_DATA_FIELD_DEF(int64_t, gammaBetaMTailStg2);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaMBasicBlockLoopStg2);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaMMainFoldCountStg2);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaMResultCacheIDStg2);

// TILING_DATA_FIELD_DEF(int32_t, pdxIsRequire);
// TILING_DATA_FIELD_DEF(int32_t, pdgammaIsRequire);
// TILING_DATA_FIELD_DEF(int32_t, pdbetaIsRequire);
// END_TILING_DATA_DEF;

// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_600, AdaLayerNormGradTilingDataGroupedReduceBigM)

// AdaLayerNormGradTilingDataGroupedReduceBigN
// BEGIN_TILING_DATA_DEF(AdaLayerNormGradTilingDataGroupedReduceBigN)
// TILING_DATA_FIELD_DEF(int64_t, row);
// TILING_DATA_FIELD_DEF(int64_t, col);
// // pdgamma, pdbeta
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaMainBlockFactor);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaBlockDim);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaNloopMainBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaNtailMainBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaNloopTailBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaNtailTailBlock);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaMtail);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaBasicBlockLoop);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaMainFoldCount);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaCacheBufferCount);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaResultCacheID);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaNfactor);
// TILING_DATA_FIELD_DEF(int64_t, gammaBetaMfactor);
// // pdx
// TILING_DATA_FIELD_DEF(int64_t, backwardBlockDim);
// TILING_DATA_FIELD_DEF(int64_t, backwardNPerBlock);
// TILING_DATA_FIELD_DEF(int64_t, backwardNRem);
// TILING_DATA_FIELD_DEF(int64_t, nToProcessMain);
// TILING_DATA_FIELD_DEF(int64_t, nToProcessTail);
// TILING_DATA_FIELD_DEF(int64_t, backwardMTotalLoop);
// TILING_DATA_FIELD_DEF(int64_t, backwardMtail);
// TILING_DATA_FIELD_DEF(int64_t, backwardNloopMain);
// TILING_DATA_FIELD_DEF(int64_t, backwardNtailMain);
// TILING_DATA_FIELD_DEF(int64_t, backwardBasicBlockLoopMain);
// TILING_DATA_FIELD_DEF(int64_t, backwardMainFoldCountMain);
// TILING_DATA_FIELD_DEF(int64_t, backwardNfactorBlockAligned);
// TILING_DATA_FIELD_DEF(int64_t, backwardMfactor);
// TILING_DATA_FIELD_DEF(int64_t, backwardMfactorBlockAligned);
// TILING_DATA_FIELD_DEF(int64_t, backwardCacheBufferCountMain);
// TILING_DATA_FIELD_DEF(int64_t, backwardResultCacheIDMain);
// TILING_DATA_FIELD_DEF(int64_t, backwardNloopTail);
// TILING_DATA_FIELD_DEF(int64_t, backwardNtailTail);
// TILING_DATA_FIELD_DEF(int64_t, backwardBasicBlockLoopTail);
// TILING_DATA_FIELD_DEF(int64_t, backwardMainFoldCountTail);
// TILING_DATA_FIELD_DEF(int64_t, backwardCacheBufferCountTail);
// TILING_DATA_FIELD_DEF(int64_t, backwardResultCacheIDTail);

// TILING_DATA_FIELD_DEF(int32_t, pdxIsRequire);
// TILING_DATA_FIELD_DEF(int32_t, pdgammaIsRequire);
// TILING_DATA_FIELD_DEF(int32_t, pdbetaIsRequire);

// END_TILING_DATA_DEF;

// REGISTER_TILING_DATA_CLASS(AdaLayerNormGrad_700, AdaLayerNormGradTilingDataGroupedReduceBigN)

// TilingKey生成方式：LNGTemplateKey * 100 + isDeterministicKey * 10 + dtypeKey
enum class LNGDtypeKey : int {
    FLOAT_FLOAT = 1,
    FLOAT16_FLOAT16 = 2,
    FLOAT16_FLOAT = 3,
    BFLOAT16_BFLOAT16 = 4,
    BFLOAT16_FLOAT = 5
};

enum class LNGTemplateKey : int {
    SINGEL_READ = 1,
    WORKSPACE = 2,
    TRANSPOSE = 3,
    COMMON = 4,
    RECOMPUTE = 5,
    GROUPED_REDUCE_BIG_M = 6,
    GROUPED_REDUCE_BIG_N = 7
};

struct ParamsAdaLayerNormGrad {
    uint32_t coreNum = 0;
    uint64_t ubSizePlatForm = 0;
    int64_t blockSize = 0;
    int64_t vlFp32 = 0;
    uint64_t batchSize = 1;
    uint64_t seqSize = 1;
    uint64_t colSize = 1;
    uint64_t rowSize = 1;
    uint64_t colAlign = 1;
    ge::DataType dyDtype;
    ge::DataType xDtype;
    ge::DataType rstdDtype;
    ge::DataType meanDtype;
    ge::DataType scaleDtype;
    ge::DataType gammaDtype;
    ge::DataType betaDtype;
    ge::DataType dxDtype;
    ge::DataType dgammaDtype;
    ge::DataType dbetaDtype;
    ge::DataType dscaleDtype;
    ge::DataType dshiftDtype;

    uint64_t isDeterministicKey;
    LNGDtypeKey dtypeKey;
    bool isRegBase = false;
    bool pdxIsRequire = true;
    bool pdgammaIsRequire = true;
    bool pdbetaIsRequire = true;
    bool pdscaleIsRequire = true;
    bool pdshiftIsRequire = true;
};

struct AdaLayerNormGradCompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSizePlatForm = 0;
    int64_t blockSize = 0;
    int64_t vlFp32 = 0;
    bool isRegBase = false;
};

class AdaLayerNormGradTilingBase : public Ops::NN::Optiling::TilingBaseClass
{
public:
    explicit AdaLayerNormGradTilingBase(gert::TilingContext* context) : Ops::NN::Optiling::TilingBaseClass(context)
    {
    }
    ~AdaLayerNormGradTilingBase() override = default;
    ParamsAdaLayerNormGrad commonParams;

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;
    int64_t FindNearestPower2(const int64_t value);
    int64_t GetCacheID(const int64_t idx);
};

// class AdaLayerNormGradWorkspaceTiling : public AdaLayerNormGradTilingBase
// {
// public:
//     explicit AdaLayerNormGradWorkspaceTiling(gert::TilingContext* context) : AdaLayerNormGradTilingBase(context)
//     {
//     }
//     ~AdaLayerNormGradWorkspaceTiling() override = default;
//     AdaLayerNormGradTilingDataWorkspace td_;

// protected:
//     bool IsCapable() override;
//     ge::graphStatus DoOpTiling() override;
//     ge::graphStatus GetWorkspaceSize() override;
//     ge::graphStatus PostTiling() override;
//     uint64_t GetTilingKey() const override;
// };

// class AdaLayerNormGradSingleReadTiling : public AdaLayerNormGradTilingBase
// {
// public:
//     explicit AdaLayerNormGradSingleReadTiling(gert::TilingContext* context) : AdaLayerNormGradTilingBase(context)
//     {
//     }
//     ~AdaLayerNormGradSingleReadTiling() override = default;
//     AdaLayerNormGradTilingDataSingleRead td_;

// protected:
//     bool IsCapable() override;
//     ge::graphStatus DoOpTiling() override;
//     ge::graphStatus GetWorkspaceSize() override;
//     ge::graphStatus PostTiling() override;
//     uint64_t GetTilingKey() const override;

// private:
//     // for vector
//     int64_t colAlignV;
//     // for mte
//     // colAlignM >= colAlignV
//     int64_t colAlignM;
//     bool dbFlag;
// };

// class AdaLayerNormGradTransposeTiling : public AdaLayerNormGradTilingBase
// {
// public:
//     explicit AdaLayerNormGradTransposeTiling(gert::TilingContext* context) : AdaLayerNormGradTilingBase(context)
//     {
//     }
//     ~AdaLayerNormGradTransposeTiling() override = default;
//     AdaLayerNormGradTilingDataTranspose td_;

// protected:
//     bool IsCapable() override;
//     ge::graphStatus DoOpTiling() override;
//     ge::graphStatus GetWorkspaceSize() override;
//     ge::graphStatus PostTiling() override;
//     uint64_t GetTilingKey() const override;

// private:
//     uint64_t CalcBorrowFactor(uint64_t oriFactor);
//     uint32_t FindDichotomizeAddDiffSize();
// };

class AdaLayerNormGradCommonTiling : public AdaLayerNormGradTilingBase
{
public:
    explicit AdaLayerNormGradCommonTiling(gert::TilingContext* context) : AdaLayerNormGradTilingBase(context)
    {
    }
    ~AdaLayerNormGradCommonTiling() override = default;
    AdaLayerNormGradTilingDataCommon td_;

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;
    int64_t CalculateUbFormer();

private:
    int64_t batch_{-1};
    int64_t seq_{-1};
    int64_t row_{-1};
    int64_t col_{-1};
    // for vector
    int64_t colAlignV_{-1};
    // for mte
    // colAlignM >= colAlignV
    int64_t colAlignM_{-1};
};

// class AdaLayerNormGradRecomputeTiling : public AdaLayerNormGradTilingBase
// {
// public:
//     explicit AdaLayerNormGradRecomputeTiling(gert::TilingContext* context) : AdaLayerNormGradTilingBase(context)
//     {
//     }
//     ~AdaLayerNormGradRecomputeTiling() override = default;
//     AdaLayerNormGradTilingDataRecompute td_;

// protected:
//     bool IsCapable() override;
//     ge::graphStatus DoOpTiling() override;
//     ge::graphStatus GetWorkspaceSize() override;
//     ge::graphStatus PostTiling() override;
//     uint64_t GetTilingKey() const override;

// private:
//     ge::graphStatus GammaBetaKernelTiling();
//     ge::graphStatus BackwardKernelTiling();
// };

// class AdaLayerNormGradGroupedReduceBigMTiling : public AdaLayerNormGradTilingBase
// {
// public:
//     explicit AdaLayerNormGradGroupedReduceBigMTiling(gert::TilingContext* context) : AdaLayerNormGradTilingBase(context)
//     {
//     }
//     ~AdaLayerNormGradGroupedReduceBigMTiling() override = default;
//     AdaLayerNormGradTilingDataGroupedReduceBigM td_;

// protected:
//     bool IsCapable() override;
//     ge::graphStatus DoOpTiling() override;
//     ge::graphStatus GetWorkspaceSize() override;
//     ge::graphStatus PostTiling() override;
//     uint64_t GetTilingKey() const override;

// private:
//     ge::graphStatus GammaBetaKernelTiling();
//     ge::graphStatus BackwardKernelTiling();
// };

// class AdaLayerNormGradGroupedReduceBigNTiling : public AdaLayerNormGradTilingBase
// {
// public:
//     explicit AdaLayerNormGradGroupedReduceBigNTiling(gert::TilingContext* context) : AdaLayerNormGradTilingBase(context)
//     {
//     }
//     ~AdaLayerNormGradGroupedReduceBigNTiling() override = default;
//     AdaLayerNormGradTilingDataGroupedReduceBigN td_;

// protected:
//     bool IsCapable() override;
//     ge::graphStatus DoOpTiling() override;
//     ge::graphStatus GetWorkspaceSize() override;
//     ge::graphStatus PostTiling() override;
//     uint64_t GetTilingKey() const override;

// private:
//     ge::graphStatus GammaBetaKernelTiling();
//     ge::graphStatus BackwardKernelTiling();
// };

}  // namespace optiling

namespace ops
{
template <typename T>
inline auto CeilAlign(T num1, T num2) -> T
{
    return Ops::Base::CeilAlign(num1, num2);
}

template <typename T>
inline auto FloorAlign(T num1, T num2) -> T
{
    return Ops::Base::FloorAlign(num1, num2);
}

template <typename T>
inline auto FloorDiv(T num1, T num2) -> T
{
    return Ops::Base::FloorDiv(num1, num2);
}

template <typename T>
inline auto CeilDiv(T num1, T num2) -> T
{
    return Ops::Base::CeilDiv(num1, num2);
}
}  // namespace ops
#endif  // ADA_LAYER_NORM_GRAD_TILING_H