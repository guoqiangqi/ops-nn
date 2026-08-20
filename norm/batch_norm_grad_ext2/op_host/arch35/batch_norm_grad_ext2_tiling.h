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
 * \file batch_norm_grad_ext2_tiling.h
 * \brief
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_BATCH_NORM_GRAD_EXT2_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_BATCH_NORM_GRAD_EXT2_H_
#include "op_host/tiling_base.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "op_common/op_host/util/platform_util.h"
#include "util/math_util.h"

namespace optiling {
constexpr int64_t INDEX_0 = 0;
constexpr int64_t INDEX_1 = 1;
constexpr int64_t INDEX_2 = 2;
constexpr int64_t INDEX_3 = 3;
constexpr int64_t INDEX_4 = 4;
constexpr int64_t INDEX_5 = 5;

static constexpr int64_t DIM_NUM_4 = 4;
static constexpr int64_t DIM_NUM_5 = 5;

static constexpr int64_t INPUT_NUM = 5;

// Attr属性 index
constexpr int64_t PARAM_ATTRS_EPSILON_INDEX = 0;
constexpr int64_t PARAM_ATTRS_DATA_FORMAT_INDEX = 1;
constexpr int64_t PARAM_ATTRS_ISTRAING_INDEX = 2;
constexpr int64_t PARAM_ATTRS_OUTPUT_MASK = 3;

constexpr int64_t PARAM_INPUT_DY = 0;               // dy
constexpr int64_t PARAM_INPUT_WEIGHT_INDEX = 2;     // wweight、scale
constexpr int64_t PARAM_INPUT_RUNNINGVAR_INDEX = 4; // reserve_space2  train模式：rstd，infer模式：var
constexpr int64_t PARAM_OUTPUT_DX_INDEX = 0;        // x_backprop

constexpr float DEFAULT_EPSILON = 1e-4;

static constexpr const char* inputParamNames[] = {"y_backprop", "x", "scale", "reserve_space_1", "reserve_space_2"};
static constexpr const char* outputParamNames[] = {"x_backprop", "scale_backprop", "offset_backprop", "reserve_space_3",
                                                   "reserve_space_4"};

BEGIN_TILING_DATA_DEF(BatchNormGradExt2BaseTilingData)
TILING_DATA_FIELD_DEF(int64_t, r1Dim);          // R1AR0 R外轴
TILING_DATA_FIELD_DEF(int64_t, aDim);           // R1AR0 A轴
TILING_DATA_FIELD_DEF(int64_t, r0Dim);          // R1AR0 R0内轴
TILING_DATA_FIELD_DEF(int64_t, rAlign);         // 用于随路转置为AR，R轴对齐
TILING_DATA_FIELD_DEF(int64_t, blockNum);       // 参与计算的所有核数
TILING_DATA_FIELD_DEF(int64_t, tailBlockNum);   // 尾核的个数
TILING_DATA_FIELD_DEF(int64_t, formerBlockDim); // 整核分配的A轴个数，aDim/blockNum 向下取整
TILING_DATA_FIELD_DEF(int64_t, tailBlockDim);   // 尾核分配的A轴个数，aDim/blockNum 向上取整
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatchNormGradExt2BaseTilingDataOp, BatchNormGradExt2BaseTilingData);

BEGIN_TILING_DATA_DEF(BatchNormGradExt2TilingData)
TILING_DATA_FIELD_DEF(int64_t, dummy);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatchNormGradExt2, BatchNormGradExt2TilingData);

BEGIN_TILING_DATA_DEF(BatchNormGradExt2BinaryAddTilingData)
TILING_DATA_FIELD_DEF(int64_t, binaryAddQuotient);
TILING_DATA_FIELD_DEF(int64_t, binaryAddk);
TILING_DATA_FIELD_DEF(int64_t, binaryAddLastNum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatchNormGradExt2BinaryAddTilingDataOp, BatchNormGradExt2BinaryAddTilingData);

BEGIN_TILING_DATA_DEF(BatchNormGradExt2RARFullLoadTilingData)
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradExt2BaseTilingData, baseTilingData);
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradExt2BinaryAddTilingData, binaryAddTilingData);
TILING_DATA_FIELD_DEF(int64_t, formerUbDim);         // 一次完整的UB内，循环执行A轴的次数
TILING_DATA_FIELD_DEF(int64_t, ubLoopOfFormerBlock); // 整核进行UB循环的次数，formerBlockDim/formerUbDim 向上取整
TILING_DATA_FIELD_DEF(int64_t, ubTailOfFormerBlock); // 整核最后一轮UB循环，处理的A轴个数
TILING_DATA_FIELD_DEF(int64_t, ubLoopOfTailBlock); // 尾核进行UB循环的次数，tailBlockDim/formerUbDim 向上取整
TILING_DATA_FIELD_DEF(int64_t, ubTailOfTailBlock); // 尾核最后一轮UB循环，处理的A轴个数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatchNormGradExt2_10000000, BatchNormGradExt2RARFullLoadTilingData);

BEGIN_TILING_DATA_DEF(BatchNormGradExt2RARRecomputeTilingData)
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradExt2BaseTilingData, baseTilingData);
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradExt2BinaryAddTilingData, generalBinAddTilingData); // 整块的二分累加参数
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradExt2BinaryAddTilingData, tailBinAddTilingData); // 整块+尾块的二分累加参数
TILING_DATA_FIELD_DEF(int64_t, ubRDimFactor);              // 一次完整的UB内，循环执行R轴的个数
TILING_DATA_FIELD_DEF(int64_t, ubRDimFactorAlign);         // 一次完整的UB内，循环对齐到block的R轴大小
TILING_DATA_FIELD_DEF(int64_t, ubRDimLoopNum);             // 核内R轴UB循环的次数
TILING_DATA_FIELD_DEF(int64_t, ubRDimTail);                // R轴尾块大小，R - ubRDimFactor * ubRDimLoopNum
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailFactor);          // R轴尾块一次循环处理的R轴个数
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailFactorAlign);     // R轴尾块一次循环对齐到block的R轴大小
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailLoopNum);         // R轴尾块循环次数
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailTail);            // R轴尾块的尾块的个数
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailTailFactor);      // R轴尾块的尾块一次循环处理的R轴个数
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailTailFactorAlign); // R轴尾块的尾块一次循环对齐到block的R轴大小
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailTailLoopNum);     // R轴尾块的尾块的循环次数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatchNormGradExt2_31000000, BatchNormGradExt2RARRecomputeTilingData);
REGISTER_TILING_DATA_CLASS(BatchNormGradExt2_32000000, BatchNormGradExt2RARRecomputeTilingData);

BEGIN_TILING_DATA_DEF(BatchNormGradExt2RAFullLoadTilingData)
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradExt2BaseTilingData, baseTilingData);
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradExt2BinaryAddTilingData, binaryAddTilingData);
TILING_DATA_FIELD_DEF(int64_t, numBlocks);
TILING_DATA_FIELD_DEF(int64_t, mainBlockFactor);
TILING_DATA_FIELD_DEF(int64_t, tailBlockFactor);
TILING_DATA_FIELD_DEF(int64_t, mainBlockCount);
TILING_DATA_FIELD_DEF(int64_t, tailBlockCount);
TILING_DATA_FIELD_DEF(int64_t, mainALoopFactor);
TILING_DATA_FIELD_DEF(int64_t, mainALoopFactorAligned);
TILING_DATA_FIELD_DEF(int64_t, tailALoopFactor);
TILING_DATA_FIELD_DEF(int64_t, tailALoopFactorAligned);
TILING_DATA_FIELD_DEF(int64_t, foldLoopStep1);
TILING_DATA_FIELD_DEF(int64_t, foldLoopOffset1);
TILING_DATA_FIELD_DEF(int64_t, foldLoopStep2);
TILING_DATA_FIELD_DEF(int64_t, foldLoopOffset2);
TILING_DATA_FIELD_DEF(int64_t, foldLoopStep3);
TILING_DATA_FIELD_DEF(int64_t, foldLoopOffset3);
TILING_DATA_FIELD_DEF(int64_t, reduceRecursionLoop);
TILING_DATA_FIELD_DEF(int64_t, reduceLoopTimes);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatchNormGradExt2_20000000, BatchNormGradExt2RAFullLoadTilingData);

BEGIN_TILING_DATA_DEF(BatchNormGradExt2RARecomputeTilingData)
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradExt2BaseTilingData, baseTilingData);
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradExt2BinaryAddTilingData, binaryAddTilingData);
TILING_DATA_FIELD_DEF(int64_t, numBlocks);
TILING_DATA_FIELD_DEF(int64_t, mainBlockFactor);
TILING_DATA_FIELD_DEF(int64_t, tailBlockFactor);
TILING_DATA_FIELD_DEF(int64_t, mainBlockCount);
TILING_DATA_FIELD_DEF(int64_t, tailBlockCount);
TILING_DATA_FIELD_DEF(int64_t, aLoopFactor);
TILING_DATA_FIELD_DEF(int64_t, aLoopFactorAligned);
TILING_DATA_FIELD_DEF(int64_t, rLoopFactor);
TILING_DATA_FIELD_DEF(int64_t, rLoopTimes);
TILING_DATA_FIELD_DEF(int64_t, rLoopTail);
TILING_DATA_FIELD_DEF(int64_t, binaryFoldPoint);
TILING_DATA_FIELD_DEF(int64_t, binaryBlockCount);
TILING_DATA_FIELD_DEF(int64_t, binaryTailBlock);
TILING_DATA_FIELD_DEF(int64_t, cacheBufferCount);
TILING_DATA_FIELD_DEF(float, reciprocal);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatchNormGradExt2_40000000, BatchNormGradExt2RARecomputeTilingData);

BEGIN_TILING_DATA_DEF(BatchNormGradExt2RASplitRTilingData)
TILING_DATA_FIELD_DEF(int64_t, rDim);
TILING_DATA_FIELD_DEF(int64_t, aDim);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);       // 需要多少个核
TILING_DATA_FIELD_DEF(int64_t, rLoopFactor);       // 一次循环处理多少个R
TILING_DATA_FIELD_DEF(int64_t, blockFactor);       // 每个核处理多少个R
TILING_DATA_FIELD_DEF(int64_t, tailBlockFactor);   // 尾核处理多少个R
TILING_DATA_FIELD_DEF(int64_t, binaryBlockCnt);    // ub内rLoopFactor需要循环几次
TILING_DATA_FIELD_DEF(int64_t, binaryFoldPoint);   // ub内二分折叠点
TILING_DATA_FIELD_DEF(int64_t, binaryBlockTail);   // 最后一次处理多少个R
TILING_DATA_FIELD_DEF(int64_t, lastCoreBlockCnt);  // 尾核ub内rLoopFactor需要循环几次
TILING_DATA_FIELD_DEF(int64_t, lastCoreFoldPoint); // 尾核ub内二分折叠点
TILING_DATA_FIELD_DEF(int64_t, lastCoreLoopTail);  // 尾核最后一次处理多少个R
TILING_DATA_FIELD_DEF(int64_t, aFactor);           // 一次循环可以A轴处理多少
TILING_DATA_FIELD_DEF(int64_t, aFactorAlign);      // a方向对齐大小
TILING_DATA_FIELD_DEF(int64_t, aFactorTail);       // 最后一次处理多少
TILING_DATA_FIELD_DEF(int64_t, aLoopTimes);        // A轴需要处理多少次
TILING_DATA_FIELD_DEF(int64_t, dxLoopFactor);      // 计算dx时一次处理多少行
TILING_DATA_FIELD_DEF(int64_t, dxLoopTail);        // 计算dx时尾块处理多少行
TILING_DATA_FIELD_DEF(int64_t, dxLoopTimes);       // 计算dx时R轴需要循环多少次
TILING_DATA_FIELD_DEF(int64_t, dxLastCoreFactor);  // 计算dx时尾核一次处理多少行
TILING_DATA_FIELD_DEF(int64_t, dxLastCoreTail);    // 计算dx时尾核尾块处理多少行
TILING_DATA_FIELD_DEF(int64_t, dxLastCoreTimes);   // 计算dx时尾核R轴需要循环多少次
TILING_DATA_FIELD_DEF(int64_t, cacheBuffCnt);      // cacheBuffer个数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatchNormGradExt2_50000000, BatchNormGradExt2RASplitRTilingData);

// inference
BEGIN_TILING_DATA_DEF(BatchNormGradExt2InferChannelLastDxTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalTiles);
TILING_DATA_FIELD_DEF(int64_t, tilesPerCore);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNums);
TILING_DATA_FIELD_DEF(int64_t, aDim);
TILING_DATA_FIELD_DEF(int64_t, aOuter);
TILING_DATA_FIELD_DEF(int64_t, bOuter);
TILING_DATA_FIELD_DEF(int64_t, tileBlockALen);
TILING_DATA_FIELD_DEF(int64_t, tileBlockATail);
TILING_DATA_FIELD_DEF(int64_t, tileBlockAPaddingNum);
TILING_DATA_FIELD_DEF(int64_t, tileBlockBLen);
TILING_DATA_FIELD_DEF(int64_t, tileBlockBTail);
TILING_DATA_FIELD_DEF(float, epsilon);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatchNormGradExt2InferChannelLastDxTilingDataOp,
                           BatchNormGradExt2InferChannelLastDxTilingData);

BEGIN_TILING_DATA_DEF(BatchNormGradExt2InferChannelLastTilingData)
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradExt2InferChannelLastDxTilingData, dxTilingData);
TILING_DATA_FIELD_DEF(int64_t, binAddRFactorStg1);
TILING_DATA_FIELD_DEF(int64_t, binAddRLoopStg1);
TILING_DATA_FIELD_DEF(int64_t, binAddRTotalLoopStg1);
TILING_DATA_FIELD_DEF(int64_t, binAddRTailStg1);
TILING_DATA_FIELD_DEF(int64_t, binAddBasicBlockLoopStg1);
TILING_DATA_FIELD_DEF(int64_t, binAddMainFoldCountStg1);
TILING_DATA_FIELD_DEF(int64_t, binAddCacheBufferCountStg1);
TILING_DATA_FIELD_DEF(int64_t, binAddResultCacheIDStg1);
TILING_DATA_FIELD_DEF(int64_t, aDimStg1);
TILING_DATA_FIELD_DEF(int64_t, aOuterStg1);
TILING_DATA_FIELD_DEF(int64_t, aInnerStg1);
TILING_DATA_FIELD_DEF(int64_t, aTailStg1);
TILING_DATA_FIELD_DEF(int64_t, aOuterPerCoreStg1);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNumsStg1);
TILING_DATA_FIELD_DEF(int32_t, enableDx);
TILING_DATA_FIELD_DEF(int32_t, enableDgamma);
TILING_DATA_FIELD_DEF(int32_t, enableDbeta);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatchNormGradExt2_900000, BatchNormGradExt2InferChannelLastTilingData);

BEGIN_TILING_DATA_DEF(BatchNormGradExt2InferDxTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalTiles);
TILING_DATA_FIELD_DEF(int64_t, tilesPerCore);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNums);
TILING_DATA_FIELD_DEF(int64_t, r1Dim);
TILING_DATA_FIELD_DEF(int64_t, aDim);
TILING_DATA_FIELD_DEF(int64_t, r0Dim);
TILING_DATA_FIELD_DEF(int64_t, r1Outer);
TILING_DATA_FIELD_DEF(int64_t, aOuter);
TILING_DATA_FIELD_DEF(int64_t, r0Outer);
TILING_DATA_FIELD_DEF(int64_t, tileBlockR1Len);
TILING_DATA_FIELD_DEF(int64_t, tileBlockR1Tail);
TILING_DATA_FIELD_DEF(int64_t, tileBlockALen);
TILING_DATA_FIELD_DEF(int64_t, tileBlockATail);
TILING_DATA_FIELD_DEF(int64_t, tileBlockR0Len);
TILING_DATA_FIELD_DEF(int64_t, tileBlockR0Tail);
TILING_DATA_FIELD_DEF(int64_t, tileBlockAPaddingNum);
TILING_DATA_FIELD_DEF(float, epsilon);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatchNormGradExt2InferDxTilingDataOp, BatchNormGradExt2InferDxTilingData);

BEGIN_TILING_DATA_DEF(BatchNormGradExt2InferTilingData)
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradExt2InferDxTilingData, baseTilingData);
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradExt2BinaryAddTilingData, generalBinAddTilingData); // 整块的二分累加参数
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradExt2BinaryAddTilingData, tailBinAddTilingData); // 整块+尾块的二分累加参数
TILING_DATA_FIELD_DEF(int64_t, blockNum);                                                 // 参与计算的所有核数
TILING_DATA_FIELD_DEF(int64_t, tailBlockNum);                                             // 尾核的个数
TILING_DATA_FIELD_DEF(int64_t, formerBlockDim);            // 整核分配的A轴个数，aDim/blockNum 向下取整
TILING_DATA_FIELD_DEF(int64_t, tailBlockDim);              // 尾核分配的A轴个数，aDim/blockNum 向上取整
TILING_DATA_FIELD_DEF(int64_t, ubRDimFactor);              // 一次完整的UB内，循环执行R轴的个数
TILING_DATA_FIELD_DEF(int64_t, ubRDimFactorAlign);         // 一次完整的UB内，循环对齐到block的R轴大小
TILING_DATA_FIELD_DEF(int64_t, ubRDimLoopNum);             // 核内R轴UB循环的次数
TILING_DATA_FIELD_DEF(int64_t, ubRDimTail);                // R轴尾块大小，R - ubRDimFactor * ubRDimLoopNum
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailFactor);          // R轴尾块一次循环处理的R轴个数
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailFactorAlign);     // R轴尾块一次循环对齐到block的R轴大小
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailLoopNum);         // R轴尾块循环次数
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailTail);            // R轴尾块的尾块的个数
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailTailFactor);      // R轴尾块的尾块一次循环处理的R轴个数
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailTailFactorAlign); // R轴尾块的尾块一次循环对齐到block的R轴大小
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailTailLoopNum);     // R轴尾块的尾块的循环次数
TILING_DATA_FIELD_DEF(int32_t, enableDx);
TILING_DATA_FIELD_DEF(int32_t, enableDgamma);
TILING_DATA_FIELD_DEF(int32_t, enableDbeta);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatchNormGradExt2_910001, BatchNormGradExt2InferTilingData); // SplitR1
REGISTER_TILING_DATA_CLASS(BatchNormGradExt2_910002, BatchNormGradExt2InferTilingData); // SplitR0

BEGIN_TILING_DATA_DEF(BatchNormGradExt2FullLoadTilingData)
TILING_DATA_FIELD_DEF(int64_t, b1Dim);
TILING_DATA_FIELD_DEF(int64_t, aDim);
TILING_DATA_FIELD_DEF(int64_t, b0Dim);
TILING_DATA_FIELD_DEF(int64_t, bAlign);
TILING_DATA_FIELD_DEF(int64_t, coreChannelNum);
TILING_DATA_FIELD_DEF(int64_t, coreChannelNumTail);
TILING_DATA_FIELD_DEF(int64_t, cUbBlock);
TILING_DATA_FIELD_DEF(int64_t, needCoreNum);
TILING_DATA_FIELD_DEF(float, epsilon);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatchNormGradExt2_10000, BatchNormGradExt2FullLoadTilingData);
REGISTER_TILING_DATA_CLASS(BatchNormGradExt2_30000, BatchNormGradExt2FullLoadTilingData);

BEGIN_TILING_DATA_DEF(BatchNormGradExt2RARSplitCoreR1TilingData)
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradExt2BaseTilingData, baseTilingData);
TILING_DATA_FIELD_DEF(int64_t, r1Dim);
TILING_DATA_FIELD_DEF(int64_t, aDim);
TILING_DATA_FIELD_DEF(int64_t, aDimAligned);
TILING_DATA_FIELD_DEF(int64_t, r0Dim);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNums);
TILING_DATA_FIELD_DEF(int64_t, r1Inner);
TILING_DATA_FIELD_DEF(int64_t, r1Tail);
TILING_DATA_FIELD_DEF(int64_t, r0InnerStg0);
TILING_DATA_FIELD_DEF(int64_t, r0OuterStg0);
TILING_DATA_FIELD_DEF(int64_t, r0TailStg0);
TILING_DATA_FIELD_DEF(int64_t, r0TailAlignedStg0);
TILING_DATA_FIELD_DEF(int64_t, r1InnerInnerStg0);
TILING_DATA_FIELD_DEF(int64_t, r1InnerOuterStg0);
TILING_DATA_FIELD_DEF(int64_t, r1InnerTailStg0);
TILING_DATA_FIELD_DEF(int64_t, r1TailOuterStg0);
TILING_DATA_FIELD_DEF(int64_t, r1TailTailStg0);
TILING_DATA_FIELD_DEF(int64_t, aInnerStg0);
TILING_DATA_FIELD_DEF(int64_t, aInnerAlignedStg0);
TILING_DATA_FIELD_DEF(int64_t, aOuterStg0);
TILING_DATA_FIELD_DEF(int64_t, aTailStg0);
TILING_DATA_FIELD_DEF(int64_t, aInnerStg1);
TILING_DATA_FIELD_DEF(int64_t, aOuterStg1);
TILING_DATA_FIELD_DEF(int64_t, aTailStg1);
TILING_DATA_FIELD_DEF(int64_t, r0InnerStg2);
TILING_DATA_FIELD_DEF(int64_t, r0OuterStg2);
TILING_DATA_FIELD_DEF(int64_t, r0TailStg2);
TILING_DATA_FIELD_DEF(int64_t, r0TailAlignedStg2);
TILING_DATA_FIELD_DEF(int64_t, r1InnerInnerStg2);
TILING_DATA_FIELD_DEF(int64_t, r1InnerOuterStg2);
TILING_DATA_FIELD_DEF(int64_t, r1InnerTailStg2);
TILING_DATA_FIELD_DEF(int64_t, r1TailOuterStg2);
TILING_DATA_FIELD_DEF(int64_t, r1TailTailStg2);
TILING_DATA_FIELD_DEF(int64_t, aInnerStg2);
TILING_DATA_FIELD_DEF(int64_t, aInnerAlignedStg2);
TILING_DATA_FIELD_DEF(int64_t, aOuterStg2);
TILING_DATA_FIELD_DEF(int64_t, aTailStg2);
TILING_DATA_FIELD_DEF(int64_t, binAddBasicBlockLoop);
TILING_DATA_FIELD_DEF(int64_t, binAddMainFoldCount);
TILING_DATA_FIELD_DEF(int64_t, binAddCacheBufferCount);
TILING_DATA_FIELD_DEF(int64_t, binAddResultCacheID);
TILING_DATA_FIELD_DEF(int64_t, lastCoreBinAddBasicBlockLoop);
TILING_DATA_FIELD_DEF(int64_t, lastCoreBinAddMainFoldCount);
TILING_DATA_FIELD_DEF(int64_t, lastCoreBinAddResultCacheID);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatchNormGradExt2_1000, BatchNormGradExt2RARSplitCoreR1TilingData);

BEGIN_TILING_DATA_DEF(BatchNormGradExt2RARSplitCoreR0TilingData)
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradExt2BaseTilingData, baseTilingData);
TILING_DATA_FIELD_DEF(int64_t, r1Dim);
TILING_DATA_FIELD_DEF(int64_t, aDim);
TILING_DATA_FIELD_DEF(int64_t, aDimAligned);
TILING_DATA_FIELD_DEF(int64_t, r0Dim);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNums);
TILING_DATA_FIELD_DEF(int64_t, r0Inner);
TILING_DATA_FIELD_DEF(int64_t, r0Tail);
TILING_DATA_FIELD_DEF(int64_t, r0InnerInnerStg0);
TILING_DATA_FIELD_DEF(int64_t, r0InnerOuterStg0);
TILING_DATA_FIELD_DEF(int64_t, r0InnerTailStg0);
TILING_DATA_FIELD_DEF(int64_t, r0TailOuterStg0);
TILING_DATA_FIELD_DEF(int64_t, r0TailTailStg0);
TILING_DATA_FIELD_DEF(int64_t, r0TailTailAlignedStg0);
TILING_DATA_FIELD_DEF(int64_t, r1InnerStg0);
TILING_DATA_FIELD_DEF(int64_t, r1OuterStg0);
TILING_DATA_FIELD_DEF(int64_t, r1TailStg0);
TILING_DATA_FIELD_DEF(int64_t, aInnerStg0);
TILING_DATA_FIELD_DEF(int64_t, aInnerAlignedStg0);
TILING_DATA_FIELD_DEF(int64_t, aOuterStg0);
TILING_DATA_FIELD_DEF(int64_t, aTailStg0);
TILING_DATA_FIELD_DEF(int64_t, aInnerStg1);
TILING_DATA_FIELD_DEF(int64_t, aOuterStg1);
TILING_DATA_FIELD_DEF(int64_t, aTailStg1);
TILING_DATA_FIELD_DEF(int64_t, r1InnerStg2);
TILING_DATA_FIELD_DEF(int64_t, r1OuterStg2);
TILING_DATA_FIELD_DEF(int64_t, r1TailStg2);
TILING_DATA_FIELD_DEF(int64_t, r0InnerInnerStg2);
TILING_DATA_FIELD_DEF(int64_t, r0InnerOuterStg2);
TILING_DATA_FIELD_DEF(int64_t, r0InnerTailStg2);
TILING_DATA_FIELD_DEF(int64_t, r0TailOuterStg2);
TILING_DATA_FIELD_DEF(int64_t, r0TailTailStg2);
TILING_DATA_FIELD_DEF(int64_t, r0TailTailAlignedStg2);
TILING_DATA_FIELD_DEF(int64_t, aInnerStg2);
TILING_DATA_FIELD_DEF(int64_t, aInnerAlignedStg2);
TILING_DATA_FIELD_DEF(int64_t, aOuterStg2);
TILING_DATA_FIELD_DEF(int64_t, aTailStg2);
TILING_DATA_FIELD_DEF(int64_t, binAddBasicBlockLoop);
TILING_DATA_FIELD_DEF(int64_t, binAddMainFoldCount);
TILING_DATA_FIELD_DEF(int64_t, binAddCacheBufferCount);
TILING_DATA_FIELD_DEF(int64_t, binAddResultCacheID);
TILING_DATA_FIELD_DEF(int64_t, lastCoreBinAddBasicBlockLoop);
TILING_DATA_FIELD_DEF(int64_t, lastCoreBinAddMainFoldCount);
TILING_DATA_FIELD_DEF(int64_t, lastCoreBinAddResultCacheID);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatchNormGradExt2_1100, BatchNormGradExt2RARSplitCoreR0TilingData);

struct BatchNormGradExt2CompileInfo {
    int32_t coreNum;
    int64_t ubSize;
    int64_t blockSize;
    int64_t vlFp32;
};

class BatchNormGradExt2TilingBase : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit BatchNormGradExt2TilingBase(gert::TilingContext* context, BatchNormGradExt2BaseTilingData& baseTiling)
        : Ops::NN::Optiling::TilingBaseClass(context), baseTilingData(baseTiling)
    {}

protected:
    // 获取平台信息比如CoreNum、UB/L1/L0C资源大小
    ge::graphStatus GetPlatformInfo() override;
    // 获取INPUT/OUTPUT/ATTR信息
    ge::graphStatus GetShapeAttrsInfo() override;
    // 计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 计算高阶API的TilingData
    ge::graphStatus DoLibApiTiling() override;
    // UB内二分累加参数计算
    void DoBinaryAddTiling(BatchNormGradExt2BinaryAddTilingData& tilingData, int64_t quotient);

    const gert::Shape& EnsureNotScalar(const gert::Shape& in_shape);

    ge::graphStatus CheckInputDtypeValid();
    void BuildDtypeMismatchInfo(std::string& incorrectDtypeStr, std::string& expectedDtypesStr);
    ge::graphStatus CheckSmallShapesValid();
    ge::graphStatus CheckBigShapesValid();
    ge::graphStatus GetShapesAndCheckValid();
    ge::graphStatus GetDtypesAndCheckValid();

    uint32_t coreNum{0};
    uint64_t ubSize{0};
    uint64_t blockSize{0};
    uint64_t vlFp32{0};

    ge::Format dyFormat;
    ge::DataType dyDtype{ge::DataType::DT_FLOAT};
    ge::DataType weightDtype{ge::DataType::DT_FLOAT};
    int64_t r1Dim{0};          // R1AR0 R外轴
    int64_t aDim{0};           // R1AR0 A轴
    int64_t r0Dim{0};          // R1AR0 R0内轴
    int64_t rAlign{0};         // 用于随路转置为AR，R轴对齐
    int64_t onceProcUbNeed{0}; // A轴上执行一次，需要占用的ub大小
    BatchNormGradExt2BaseTilingData& baseTilingData;
};

class BatchNormGradExt2RARFullLoadTilingBase : public BatchNormGradExt2TilingBase {
public:
    explicit BatchNormGradExt2RARFullLoadTilingBase(gert::TilingContext* context)
        : BatchNormGradExt2TilingBase(context, tilingData.baseTilingData)
    {}

protected:
    bool IsCapable() override;
    // 计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 计算TilingKey
    uint64_t GetTilingKey() const override;
    // 计算Workspace 大小
    ge::graphStatus GetWorkspaceSize() override;
    // 保存Tiling数据
    ge::graphStatus PostTiling() override;

private:
    int64_t reservUbSizeForAlign{0};
    int64_t binaryAddUbNeed{0};
    int64_t binaryAddQuotient{0};
    BatchNormGradExt2RARFullLoadTilingData tilingData;
};

class BatchNormGradExt2RARRecomputeTilingBase : public BatchNormGradExt2TilingBase {
public:
    explicit BatchNormGradExt2RARRecomputeTilingBase(gert::TilingContext* context)
        : BatchNormGradExt2TilingBase(context, tilingData.baseTilingData)
    {}

protected:
    bool IsCapable() override;
    // 计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 计算TilingKey
    uint64_t GetTilingKey() const override;
    // 计算Workspace 大小
    ge::graphStatus GetWorkspaceSize() override;
    // 保存Tiling数据
    ge::graphStatus PostTiling() override;

private:
    void DoRecomputeTilingSplitR1();
    void DoRecomputeTilingSplitR0();

    uint64_t binaryAddBufSize{0};
    uint64_t subTilingKey{0};
    int64_t r1Factor{0};
    int64_t r0Factor{0};
    int64_t ubRDimLoopNum{0};
    int64_t ubRDimFactor{0};
    int64_t ubRDimFactorAlign{0};
    int64_t ubRDimTailFactor{0};
    int64_t ubRDimTailFactorAlign{0};
    int64_t ubRDimTail{0};
    int64_t ubRDimTailLoopNum{0};
    int64_t ubRDimTailTail{0};
    int64_t ubRDimTailTailFactor{0};
    int64_t ubRDimTailTailFactorAlign{0};
    int64_t ubRDimTailTailLoopNum{0};
    BatchNormGradExt2RARRecomputeTilingData tilingData;
};

class BatchNormGradExt2RAFullLoadTilingBase : public BatchNormGradExt2TilingBase {
public:
    explicit BatchNormGradExt2RAFullLoadTilingBase(gert::TilingContext* context)
        : BatchNormGradExt2TilingBase(context, tilingData.baseTilingData)
    {}

protected:
    bool IsCapable() override;
    // 计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 计算TilingKey
    uint64_t GetTilingKey() const override;
    // 计算Workspace 大小
    ge::graphStatus GetWorkspaceSize() override;
    // 保存Tiling数据
    ge::graphStatus PostTiling() override;

private:
    void SetBlockFactors(int64_t aDim_, int64_t dtypeSize);
    void CalculateLoopFactors(int64_t dtypeSize, int64_t weightDtypeSize, int64_t rDim_, int64_t power2k);
    void SetReduceLoopTimes(int64_t power2k, int64_t rDim_);

private:
    int64_t reservUbSizeForAlign{0};
    int64_t binaryAddUbNeed{0};
    int64_t binaryAddQuotient{0};
    BatchNormGradExt2RAFullLoadTilingData tilingData;
};

class BatchNormGradExt2RARecomputeTilingBase : public BatchNormGradExt2TilingBase {
public:
    explicit BatchNormGradExt2RARecomputeTilingBase(gert::TilingContext* context)
        : BatchNormGradExt2TilingBase(context, tilingData.baseTilingData)
    {}

protected:
    bool IsCapable() override;
    // 计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 计算TilingKey
    uint64_t GetTilingKey() const override;
    // 计算Workspace 大小
    ge::graphStatus GetWorkspaceSize() override;
    // 保存Tiling数据
    ge::graphStatus PostTiling() override;

private:
    void SetBlockFactors(int64_t aDim_, int64_t dtypeSize);

private:
    int64_t reservUbSizeForAlign{0};
    int64_t binaryAddUbNeed{0};
    int64_t binaryAddQuotient{0};
    BatchNormGradExt2RARecomputeTilingData tilingData;
};

} // namespace optiling

#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_BATCH_NORM_GRAD_EXT2_H_
