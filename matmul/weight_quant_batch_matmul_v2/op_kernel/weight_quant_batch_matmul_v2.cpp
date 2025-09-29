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
 * \file weight_quant_batch_matmul_v2.cpp
 * \brief
 */

#define K_MAX_SHAPE_DIM 0

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
#include "weight_quant_batch_matmul_v2_constant.h"
#include "tool.h"
#if (                                      \
    defined(ORIG_DTYPE_ANTIQUANT_SCALE) && \
    ((ORIG_DTYPE_ANTIQUANT_SCALE == DT_UINT64) || (ORIG_DTYPE_ANTIQUANT_SCALE == DT_INT64)))
#include "fixpipe/weight_quant_batch_matmul_v2_fixpipe.h"
#else
#include "weight_quant_batch_matmul_v2_custom.h"
#if (defined(ORIG_DTYPE_Y) && ORIG_DTYPE_Y != DT_INT8)
#include "weight_quant_batch_matmul_v2_msd_multicore.h"
#include "weight_quant_batch_matmul_v2_msd_group.h"
#include "weight_quant_batch_matmul_v2_msd_split_k.h"
#include "weight_quant_batch_matmul_v2_custom_mix_splitk.h"
#if (defined(FORMAT_WEIGHT) && (FORMAT_WEIGHT == FORMAT_FRACTAL_NZ))
#include "weight_quant_batch_matmul_v2_custom_weight_nz.h"
#include "weight_quant_batch_matmul_v2_custom_nz_splitk.h"
#endif
using WeightQuantBatchMatmulV2Msd::WeightQuantBatchMatmulV2MsdMultiCoreKernel;
#endif
#endif
#else
#include "weight_quant_batch_matmul_v2_weight_nz_performance.h"
#endif
using namespace WeightQuantBatchMatmulV2;

// if run with ttk without bias, can't get DTYPE_BIAS macro
#ifndef DTYPE_BIAS
#if defined(ORIG_DTYPE_X) && defined(DT_FLOAT16) && ORIG_DTYPE_X == DT_FLOAT16
#define DTYPE_BIAS DTYPE_X
#else
#define DTYPE_BIAS float
#endif
#endif

#ifndef DTYPE_ANTIQUANT_OFFSET
#if defined(ORIG_DTYPE_ANTIQUANT_SCALE) && defined(DT_UINT64) && ORIG_DTYPE_ANTIQUANT_SCALE != DT_UINT64 && \
    ORIG_DTYPE_ANTIQUANT_SCALE != DT_INT64
#define DTYPE_ANTIQUANT_OFFSET DTYPE_ANTIQUANT_SCALE
#else
#define DTYPE_ANTIQUANT_OFFSET int32_t
#endif
#endif

#if defined(ORIG_DTYPE_WEIGHT) && defined(DT_INT32) && ORIG_DTYPE_WEIGHT == DT_INT32
#undef DTYPE_WEIGHT
#define DTYPE_WEIGHT AscendC::int4b_t
#endif

#if !defined(__DAV_C310__)
#define INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(templateClass, ...)                                                      \
    do {                                                                                                         \
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2TilingData, tilingDataIn, tiling);                   \
        templateClass<DTYPE_X, DTYPE_WEIGHT, DTYPE_BIAS, DTYPE_Y, __VA_ARGS__> op;                               \
        op.Init(                                                                                                 \
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn, \
            &tPipe);                                                                                             \
        op.Process();                                                                                            \
    } while (0)

#define INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(templateClass, ...)                                                  \
    do {                                                                                                         \
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2MsdTilingData, tilingDataIn, tiling);                \
        templateClass<DTYPE_X, DTYPE_WEIGHT, DTYPE_BIAS, DTYPE_Y, __VA_ARGS__> op;                               \
        op.Init(                                                                                                 \
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn, \
            &tPipe);                                                                                             \
        op.Process();                                                                                            \
    } while (0)

#define INVOKE_WEIGHT_QUANT_BMM_OP_FIXPIPE_IMPL(templateClass, ...)                                              \
    do {                                                                                                         \
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2FixpipeTilingData, tilingDataIn, tiling);            \
        templateClass<DTYPE_ANTIQUANT_OFFSET, DTYPE_BIAS, __VA_ARGS__> op;                                       \
        op.Init(                                                                                                 \
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn, \
            &tPipe);                                                                                             \
        op.Process();                                                                                            \
    } while (0)

#define INVOKE_WEIGHT_QUANT_BMM_OP_IMPL_DTYPE(templateClass, ...)                                                \
    do {                                                                                                         \
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2TilingData, tilingDataIn, tiling);                   \
        templateClass<__VA_ARGS__> op;                                                                           \
        op.Init(                                                                                                 \
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn, \
            &tPipe);                                                                                             \
        op.Process();                                                                                            \
    } while (0)

#define INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(templateClass, ...)                                                   \
    do {                                                                                                         \
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2NzTilingData, tilingDataIn, tiling);                 \
        templateClass<DTYPE_X, DTYPE_WEIGHT, DTYPE_BIAS, DTYPE_Y, __VA_ARGS__> op;                               \
        op.Init(                                                                                                 \
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn, \
            &tPipe);                                                                                             \
        op.Process();                                                                                            \
    } while (0)

#define INVOKE_WEIGHT_QUANT_BMM_OP_CUSTOM_SPLITK_IMPL(templateClass, ...)                                        \
    do {                                                                                                         \
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2CustomNzSplitKTilingData, tilingDataIn, tiling);     \
        templateClass<DTYPE_X, DTYPE_WEIGHT, DTYPE_BIAS, DTYPE_Y, __VA_ARGS__> op;                               \
        op.Init(                                                                                                 \
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn, \
            &tPipe);                                                                                             \
        op.Process();                                                                                            \
    } while (0)
#endif

/*
The TiligKey of weight_quant_batch_matmul_v2 includes 19 bits. The meaning of each bit are shown below:
Idx0: Major Platform Category；
    Reserved: 0 ; SUPPORT_L0C_TO_OUT: 1; SUPPORT_L1_TO_BT_BF16
Idx1: Minor Plafform Category；
    Reserved: 0
Idx2~3: Weight Quantization Scenario; 
    DEFAULT: 0
Idx4: Major Algorithom Catergory: 
    VECOT_ANTIQUANT: 0; MULTI_SCALE_DEQUANT:1; FIXPIPE_ANTIQUANT: 2; ALGO_CUSTOM: 3
Idx5: Minor Algorithom Catergory: 
    DEFAULT: 0; SPLIT_K: 1; N_FIRST_TAIL_RESPLIT: 2; N_FIRST_BASIC_BLOCK: 3
Idx6~7: INNER_PRECISE: 
    INNER_PRECISE_ZERO: 00; INNER_PRECISE_ONE: 10
Idx8~9: Fixp Template Custom Combination: 
    A_NORMAL_LOAD: 00; A_SINGLE_M_SINGLE_K_FULL_LOAD: 01
Idx10~14: API Constant Retention: 
    DEFAULT: 0000
Idx15: Transpose: 
    A_NOT_TRANS_B_NOT_TRANS: 0; A_NOT_TRANS_B_TRANS: 1; A_TRANS_B_NOT_TRANS: 2; A_TRANS_B_TRANS: 3;
Idx16: Antiquantization Type: 
    NONE: 0; PER_TENSOR:1; PER_CHANNEL: 2; PER_GROUP: 3; MX: 4
Idx17: Quantization Type: 
    NONE: 0; PER_TENSOR:1; PER_CHANNEL: 2; PER_GROUP: 3; MX: 4
Idx18: HasAntiquantOffset/hasBias: 
    ANTIQUANT_OFFSET_NOT_EXIST_BIAS_NOT_EXIST: 0;
    ANTIQUANT_OFFSET_NOT_EXIST_BIAS_EXIST: 1;
    ANTIQUANT_OFFSET_EXIST_BIAS_NOT_EXIST: 2;
    ANTIQUANT_OFFSET_EXIST_BIAS_EXIST: 3;
    ANTIQUANT_OFFSET_NOT_EXIST_BIAS_FP32_EXIST: 4;
    ANTIQUANT_OFFSET_EXIST_BIAS_FP32_EXIST: 6;
Idx19: Weight Format:
    WEIGHT_ND: 0; WEIGHT_NZ:1
*/
extern "C" __global__ __aicore__ void weight_quant_batch_matmul_v2(
    GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset, GM_ADDR quantScale, GM_ADDR quantOffset,
    GM_ADDR bias, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }
    AscendC::TPipe tPipe;
#if (defined(__CCE_AICORE__) && __CCE_AICORE__ == 220)
#if (                                      \
    defined(ORIG_DTYPE_ANTIQUANT_SCALE) && \
    ((ORIG_DTYPE_ANTIQUANT_SCALE == DT_UINT64) || (ORIG_DTYPE_ANTIQUANT_SCALE == DT_INT64)))
// fixp方案
#if ((ORIG_DTYPE_X == DT_FLOAT16) && (ORIG_DTYPE_Y == DT_FLOAT16) && (ORIG_DTYPE_WEIGHT == DT_INT8))
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIC {
        // 模板参数为Trans bTrans antiquantType quantType hasAntiquantOffset hasBias weightFormat aFullLoad
        // SUPPORT_L0C_TO_OUT/FIXPIPE_ANTIQUANT/A_NORMAL_LOAD/A_NOT_TRANS_B_TRANS/PER_CHANNEL/NONE/ANTIQUANT_OFFSET_NOT_EXIST_BIAS_NOT_EXIST/weightND
        if (TILING_KEY_IS(1000200000000012000UL)) { 
            INVOKE_WEIGHT_QUANT_BMM_OP_FIXPIPE_IMPL(
                WeightQuantBatchMatmulV2FixpipeKernel, false, true, QuantType::PER_CHANNEL, QuantType::NONE, false,
                false, CubeFormat::ND, false);
        // SUPPORT_L0C_TO_OUT/FIXPIPE_ANTIQUANT/A_SINGLE_M_SINGLE_K_FULL_LOAD/A_NOT_TRANS_B_TRANS/PER_CHANNEL/NONE/ANTIQUANT_OFFSET_NOT_EXIST_BIAS_NOT_EXIST/weightND
        } else if (TILING_KEY_IS(1000200001000012000UL)) {
            INVOKE_WEIGHT_QUANT_BMM_OP_FIXPIPE_IMPL(
                WeightQuantBatchMatmulV2FixpipeKernel, false, true, QuantType::PER_CHANNEL, QuantType::NONE, false,
                false, CubeFormat::ND, true);
        // SUPPORT_L0C_TO_OUT/FIXPIPE_ANTIQUANT/A_NORMAL_LOAD/A_NOT_TRANS_B_TRANS/PER_CHANNEL/NONE/ANTIQUANT_OFFSET_NOT_EXIST_BIAS_EXIST/weightND
        } else if (TILING_KEY_IS(1000200000000012010UL)) {
            INVOKE_WEIGHT_QUANT_BMM_OP_FIXPIPE_IMPL(
                WeightQuantBatchMatmulV2FixpipeKernel, false, true, QuantType::PER_CHANNEL, QuantType::NONE, false,
                true, CubeFormat::ND, false);
        // SUPPORT_L0C_TO_OUT/FIXPIPE_ANTIQUANT/A_SINGLE_M_SINGLE_K_FULL_LOAD/A_NOT_TRANS_B_TRANS/PER_CHANNEL/NONE/ANTIQUANT_OFFSET_NOT_EXIST_BIAS_EXIST/weightND
        } else if (TILING_KEY_IS(1000200001000012010UL)) {
            INVOKE_WEIGHT_QUANT_BMM_OP_FIXPIPE_IMPL(
                WeightQuantBatchMatmulV2FixpipeKernel, false, true, QuantType::PER_CHANNEL, QuantType::NONE, false,
                true, CubeFormat::ND, true);
        // SUPPORT_L0C_TO_OUT/FIXPIPE_ANTIQUANT/A_NORMAL_LOAD/A_NOT_TRANS_B_TRANS/PER_CHANNEL/NONE/ANTIQUANT_OFFSET_EXIST_BIAS_NOT_EXIST/weightND
        } else if (TILING_KEY_IS(1000200000000012020UL)) {
            INVOKE_WEIGHT_QUANT_BMM_OP_FIXPIPE_IMPL(
                WeightQuantBatchMatmulV2FixpipeKernel, false, true, QuantType::PER_CHANNEL, QuantType::NONE, true,
                false, CubeFormat::ND, false);
        // SUPPORT_L0C_TO_OUT/FIXPIPE_ANTIQUANT/A_SINGLE_M_SINGLE_K_FULL_LOAD/A_NOT_TRANS_B_TRANS/PER_CHANNEL/NONE/ANTIQUANT_OFFSET_EXIST_BIAS_NOT_EXIST/weightND
        } else if (TILING_KEY_IS(1000200001000012020UL)) {
            INVOKE_WEIGHT_QUANT_BMM_OP_FIXPIPE_IMPL(
                WeightQuantBatchMatmulV2FixpipeKernel, false, true, QuantType::PER_CHANNEL, QuantType::NONE, true,
                false, CubeFormat::ND, true);
        // SUPPORT_L0C_TO_OUT/FIXPIPE_ANTIQUANT/A_NORMAL_LOAD/A_NOT_TRANS_B_TRANS/PER_CHANNEL/NONE/ANTIQUANT_OFFSET_EXIST_BIAS_EXIST/weightND
        } else if (TILING_KEY_IS(1000200000000012030UL)) {
            INVOKE_WEIGHT_QUANT_BMM_OP_FIXPIPE_IMPL(
                WeightQuantBatchMatmulV2FixpipeKernel, false, true, QuantType::PER_CHANNEL, QuantType::NONE, true, true,
                CubeFormat::ND, false);
        // SUPPORT_L0C_TO_OUT/FIXPIPE_ANTIQUANT/A_SINGLE_M_SINGLE_K_FULL_LOAD/A_NOT_TRANS_B_TRANS/PER_CHANNEL/NONE/ANTIQUANT_OFFSET_EXIST_BIAS_EXIST/weightND
        } else if (TILING_KEY_IS(1000200001000012030UL)) {
            INVOKE_WEIGHT_QUANT_BMM_OP_FIXPIPE_IMPL(
                WeightQuantBatchMatmulV2FixpipeKernel, false, true, QuantType::PER_CHANNEL, QuantType::NONE, true, true,
                CubeFormat::ND, true);
        }
    }
#endif
#elif (ORIG_DTYPE_Y == DT_INT8)
    // Use Custom template algorithm. No Fixp template. Only the Mentioned tilingKey bits contain meaning in this Section. Weight Format is WEIGHT_ND.
    // Transpose / Antiquantization / Quantization / HasAntiquantOffset
    
    // A_NOT_TRANS_B_NOT_TRANS / PER_TENSOR / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    if (TILING_KEY_IS(310100UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_TENSOR, false, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_NOT_TRANS / PER_TENSOR / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311100UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_TENSOR, true, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_NOT_TRANS / PER_TENSOR / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(310110UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_TENSOR, false, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_TRANS / PER_TENSOR / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311110UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_TENSOR, true, QuantType::PER_TENSOR);
    // A_TRANS_B_NOT_TRANS / PER_TENSOR / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310101UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_TENSOR, false, QuantType::PER_TENSOR);
    // A_TRANS_B_NOT_TRANS / PER_TENSOR / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311101UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_TENSOR, true, QuantType::PER_TENSOR);
    // A_TRANS_B_TRANS / PER_TENSOR / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310111UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_TENSOR, false, QuantType::PER_TENSOR);
    // A_TRANS_B_TRANS / PER_TENSOR / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311111UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_TENSOR, true, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310200UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311200UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR);
    // A_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310201UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR);
    // A_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311201UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR);
    // A_TRANS_B_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310211UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR);
    // A_TRANS_B_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311211UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_NOT_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310300UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_GROUP, false, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310310UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_GROUP, false, QuantType::PER_TENSOR);
    // A_TRANS_B_NOT_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310301UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_GROUP, false, QuantType::PER_TENSOR);
    // A_TRANS_B_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310311UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_GROUP, false, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_NOT_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311300UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_GROUP, true, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311310UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_GROUP, true, QuantType::PER_TENSOR);
    // A_TRANS_B_NOT_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311301UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_GROUP, true, QuantType::PER_TENSOR);
    // A_TRANS_B_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311311UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_GROUP, true, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_NOT_TRANS / PER_GROUP / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(320300UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_GROUP, false, QuantType::PER_CHANNEL);
    // A_NOT_TRANS_B_TRANS / PER_GROUP / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(320310UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_GROUP, false, QuantType::PER_CHANNEL);
    // A_TRANS_B_NOT_TRANS / PER_GROUP / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(320301UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_GROUP, false, QuantType::PER_CHANNEL);
    // A_TRANS_B_TRANS / PER_GROUP / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(320311UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_GROUP, false, QuantType::PER_CHANNEL);
    // A_NOT_TRANS_B_NOT_TRANS / PER_GROUP / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(321300UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_GROUP, true, QuantType::PER_CHANNEL);
    // A_NOT_TRANS_B_TRANS / PER_GROUP / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(321310UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_GROUP, true, QuantType::PER_CHANNEL);
    // A_TRANS_B_NOT_TRANS / PER_GROUP / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(321301UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_GROUP, true, QuantType::PER_CHANNEL);
    // A_TRANS_B_TRANS / PER_GROUP / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(321311UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_GROUP, true, QuantType::PER_CHANNEL);
    // A_NOT_TRANS_B_NOT_TRANS / PER_TENSOR / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(320100UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_TENSOR, false, QuantType::PER_CHANNEL);
    // A_NOT_TRANS_B_NOT_TRANS / PER_TENSOR / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(321100UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_TENSOR, true, QuantType::PER_CHANNEL);
    // A_NOT_TRANS_B_TRANS / PER_TENSOR / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(320110UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_TENSOR, false, QuantType::PER_CHANNEL);
    // A_NOT_TRANS_B_TRANS / PER_TENSOR / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(321110UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_TENSOR, true, QuantType::PER_CHANNEL);
    // A_TRANS_B_NOT_TRANS / PER_TENSOR / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(320101UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_TENSOR, false, QuantType::PER_CHANNEL);
    // A_TRANS_B_NOT_TRANS / PER_TENSOR / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(321101UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_TENSOR, true, QuantType::PER_CHANNEL);
    // A_TRANS_B_TRANS / PER_TENSOR / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(320111UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_TENSOR, false, QuantType::PER_CHANNEL);
    // A_TRANS_B_TRANS / PER_TENSOR / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(321111UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_TENSOR, true, QuantType::PER_CHANNEL);
    // A_NOT_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(320200UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_CHANNEL, false, QuantType::PER_CHANNEL);
    // A_NOT_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(321200UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_CHANNEL, true, QuantType::PER_CHANNEL);
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(320210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_CHANNEL, false, QuantType::PER_CHANNEL);
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(321210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_CHANNEL, true, QuantType::PER_CHANNEL);
    // A_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(320201UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_CHANNEL, false, QuantType::PER_CHANNEL);
    // A_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(321201UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_CHANNEL, true, QuantType::PER_CHANNEL);
    // A_TRANS_B_TRANS / PER_CHANNEL / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(320211UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_CHANNEL, false, QuantType::PER_CHANNEL);
    // A_TRANS_B_TRANS / PER_CHANNEL / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(321211UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_CHANNEL, true, QuantType::PER_CHANNEL);
    }
#else
// Use Custom template algorithm. No Fixp template. Only the Mentioned tilingKey bits contain meaning in this Section. Weight Format is WEIGHT_ND.
// Transpose / Antiquantization / Quantization / HasAntiquantOffset
#if (defined(FORMAT_WEIGHT) && (FORMAT_WEIGHT != FORMAT_FRACTAL_NZ))
    // A_NOT_TRANS_B_NOT_TRANS / PER_TENSOR / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    if (TILING_KEY_IS(310100UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_TENSOR, false, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_NOT_TRANS / PER_TENSOR / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311100UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_TENSOR, true, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_TRANS / PER_TENSOR / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310110UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_TENSOR, false, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_TRANS / PER_TENSOR / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311110UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_TENSOR, true, QuantType::PER_TENSOR);
    // A_TRANS_B_NOT_TRANS / PER_TENSOR / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310101UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_TENSOR, false, QuantType::PER_TENSOR);
    // A_TRANS_B_NOT_TRANS / PER_TENSOR / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311101UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_TENSOR, true, QuantType::PER_TENSOR);
    // A_TRANS_B_TRANS / PER_TENSOR / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310111UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_TENSOR, false, QuantType::PER_TENSOR);
    // A_TRANS_B_TRANS / PER_TENSOR / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311111UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_TENSOR, true, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310200UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311200UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR);
    // A_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310201UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR);
    // A_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311201UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR);
    // A_TRANS_B_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310211UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR);
    // A_TRANS_B_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311211UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_NOT_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310300UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_GROUP, false, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310310UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_GROUP, false, QuantType::PER_TENSOR);
    // A_TRANS_B_NOT_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310301UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_GROUP, false, QuantType::PER_TENSOR);
    // A_TRANS_B_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(310311UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_GROUP, false, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_NOT_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311300UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_GROUP, true, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311310UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_GROUP, true, QuantType::PER_TENSOR);
    // A_TRANS_B_NOT_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311301UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_GROUP, true, QuantType::PER_TENSOR);
    // A_TRANS_B_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(311311UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_GROUP, true, QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_NOT_TRANS / PER_GROUP / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(320300UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_GROUP, false, QuantType::PER_CHANNEL);
    // A_NOT_TRANS_B_TRANS / PER_GROUP / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(320310UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_GROUP, false, QuantType::PER_CHANNEL);
    // A_TRANS_B_NOT_TRANS / PER_GROUP / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(320301UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_GROUP, false, QuantType::PER_CHANNEL);
    // A_TRANS_B_TRANS / PER_GROUP / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(320311UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_GROUP, false, QuantType::PER_CHANNEL);
    // A_NOT_TRANS_B_NOT_TRANS / PER_GROUP / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(321300UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, false, QuantType::PER_GROUP, true, QuantType::PER_CHANNEL);
    // A_NOT_TRANS_B_TRANS / PER_GROUP / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(321310UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, false, true, QuantType::PER_GROUP, true, QuantType::PER_CHANNEL);
    // A_TRANS_B_NOT_TRANS / PER_GROUP / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(321301UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, false, QuantType::PER_GROUP, true, QuantType::PER_CHANNEL);
    // A_TRANS_B_TRANS / PER_GROUP / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(321311UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomKernel, true, true, QuantType::PER_GROUP, true, QuantType::PER_CHANNEL);
// Use Custom MSD algorithm. No Fixp template. Only the Mentioned tilingKey bits contain meaning in this Section. Weight Format is WEIGHT_ND.
    // A_NOT_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(611200UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdMultiCoreKernel, false, false, QuantType::PER_CHANNEL, true,
            QuantType::PER_TENSOR, CubeFormat::ND);
    // A_NOT_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(610200UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdMultiCoreKernel, false, false, QuantType::PER_CHANNEL, false,
            QuantType::PER_TENSOR, CubeFormat::ND);
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(611210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdMultiCoreKernel, false, true, QuantType::PER_CHANNEL, true,
            QuantType::PER_TENSOR, CubeFormat::ND);
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST
    } else if (TILING_KEY_IS(610210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdMultiCoreKernel, false, true, QuantType::PER_CHANNEL, false,
            QuantType::PER_TENSOR, CubeFormat::ND);
    // Transpose / Antiquantization / HasAntiquantOffset / Quantization
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST / PER_TENSOR
    } else if (TILING_KEY_IS(10611200UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdSplitKKernel, false, false, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR,
            CubeFormat::ND);
    // A_NOT_TRANS_B_NOT_TRANS / PER_GROUP / ANTIQUANT_OFFSET_EXIST / PER_TENSOR 
    } else if (TILING_KEY_IS(10611300UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdSplitKKernel, false, false, QuantType::PER_GROUP, true, QuantType::PER_GROUP,
            CubeFormat::ND);
    // A_NOT_TRANS_B_NOT_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST / PER_TENSOR 
    } else if (TILING_KEY_IS(10610200UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdSplitKKernel, false, false, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR,
            CubeFormat::ND);
    // A_NOT_TRANS_B_NOT_TRANS / PER_GROUP / ANTIQUANT_OFFSET_NOT_EXIST / PER_TENSOR
    } else if (TILING_KEY_IS(10610300UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdSplitKKernel, false, false, QuantType::PER_GROUP, false, QuantType::PER_GROUP,
            CubeFormat::ND);

    // SUPPORT_L0C_TO_OUT/MULTI_SCALE_DEQUANT/A_NORMAL_LOAD/A_NOT_TRANS_B_NOT_TRANS/PER_GROUP/NONE/ANTIQUANT_OFFSET_EXIST_BIAS_NOT_EXIST/weightND
    } else if (TILING_KEY_IS(1000111000000003020UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdSplitKKernel, false, false, QuantType::PER_GROUP, true, QuantType::PER_GROUP,
            CubeFormat::ND, HighPerformanceType);
    // SUPPORT_L0C_TO_OUT/MULTI_SCALE_DEQUANT/A_NORMAL_LOAD/A_NOT_TRANS_B_NOT_TRANS/PER_GROUP/NONE/ANTIQUANT_OFFSET_NOT_EXIST_BIAS_NOT_EXIST/weightND
    } else if (TILING_KEY_IS(1000111000000003000UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdSplitKKernel, false, false, QuantType::PER_GROUP, false, QuantType::PER_GROUP,
            CubeFormat::ND, HighPerformanceType);
    // Transpose / Antiquantization / HasAntiquantOffset / Quantization
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST / PER_TENSOR   
    } else if (TILING_KEY_IS(10611210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdSplitKKernel, false, true, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR,
            CubeFormat::ND);
     // A_NOT_TRANS_B_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST / PER_TENSOR 
    } else if (TILING_KEY_IS(10610210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdSplitKKernel, false, true, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR,
            CubeFormat::ND);
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST / PER_TENSOR / HIGH_PRECISION
    } else if (TILING_KEY_IS(20611210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdMultiCoreKernel, false, true, QuantType::PER_CHANNEL, true,
            QuantType::PER_TENSOR, CubeFormat::ND, PrecisionType::HIGH_PRECISION);
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST / PER_TENSOR / HIGH_PRECISION
    } else if (TILING_KEY_IS(20610210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdMultiCoreKernel, false, true, QuantType::PER_CHANNEL, false,
            QuantType::PER_TENSOR, CubeFormat::ND, PrecisionType::HIGH_PRECISION);
    // A_NOT_TRANS_B_NOT_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(711300UL)) {
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2MsdGroupTilingData, tilingDataIn, tiling);
        WeightQuantBatchMatMulV2MsdGroupKernel<
            DTYPE_X, DTYPE_WEIGHT, DTYPE_BIAS, DTYPE_Y, false, false, QuantType::PER_GROUP, true, QuantType::PER_TENSOR,
            CubeFormat::ND, HighPreciseType>
            op;
        op.Init(
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn,
            &tPipe);
        op.Process();
    // A_NOT_TRANS_B_NOT_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST_BIAS_NOT_EXIST
    } else if (TILING_KEY_IS(710300UL)) {
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2MsdGroupTilingData, tilingDataIn, tiling);
        WeightQuantBatchMatMulV2MsdGroupKernel<
            DTYPE_X, DTYPE_WEIGHT, DTYPE_BIAS, DTYPE_Y, false, false, QuantType::PER_GROUP, false,
            QuantType::PER_TENSOR, CubeFormat::ND, HighPreciseType>
            op;
        op.Init(
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn,
            &tPipe);
        op.Process();
    // SUPPORT_L0C_TO_OUT/MULTI_SCALE_DEQUANT/A_NORMAL_LOAD/A_NOT_TRANS_B_NOT_TRANS/PER_GROUP/NONE/ANTIQUANT_OFFSET_EXIST_BIAS_NOT_EXIST/weightND
    } else if (TILING_KEY_IS(1000101000000003020UL)) {
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2MsdGroupTilingData, tilingDataIn, tiling);
        WeightQuantBatchMatMulV2MsdGroupKernel<
            DTYPE_X, DTYPE_WEIGHT, DTYPE_BIAS, DTYPE_Y, false, false, QuantType::PER_GROUP, true, QuantType::PER_TENSOR,
            CubeFormat::ND, HighPerformanceType>
            op;
        op.Init(
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn,
            &tPipe);
        op.Process();
    // SUPPORT_L0C_TO_OUT/MULTI_SCALE_DEQUANT/A_NORMAL_LOAD/A_NOT_TRANS_B_NOT_TRANS/PER_GROUP/NONE/ANTIQUANT_OFFSET_NOT_EXIST_BIAS_NOT_EXIST/weightND
    } else if (TILING_KEY_IS(1000101000000003000UL)) {
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2MsdGroupTilingData, tilingDataIn, tiling);
        WeightQuantBatchMatMulV2MsdGroupKernel<
            DTYPE_X, DTYPE_WEIGHT, DTYPE_BIAS, DTYPE_Y, false, false, QuantType::PER_GROUP, false,
            QuantType::PER_TENSOR, CubeFormat::ND, HighPerformanceType>
            op;
        op.Init(
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn,
            &tPipe);
        op.Process();
    // A_NOT_TRANS_B_NOT_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_EXIST
    } else if (TILING_KEY_IS(911300UL)) {
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2TilingData, tilingDataIn, tiling);
        WeightQuantBatchMatmulV2MixSplitKKernel<
            bfloat16_t, int8_t, float, bfloat16_t, false, false, QuantType::PER_GROUP, true, QuantType::PER_TENSOR>
            op;
        op.Init(
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn,
            &tPipe);
        op.Process();
    }
#else
// Use Custom template algorithm. No Fixp template. Only the Mentioned tilingKey bits contain meaning in this Section. Weight Format is WEIGHT_NZ.
// Transpose / Antiquantization / Quantization / HasAntiquantOffset
    // A_NOT_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST / WEIGHT_NZ
    if (TILING_KEY_IS(810200UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomWeightNzKernel, false, false, QuantType::PER_CHANNEL, false,
            QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_EXIST / WEIGHT_NZ
    } else if (TILING_KEY_IS(811200UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomWeightNzKernel, false, false, QuantType::PER_CHANNEL, true,
            QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST / WEIGHT_NZ
    } else if (TILING_KEY_IS(810210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomWeightNzKernel, false, true, QuantType::PER_CHANNEL, false,
            QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_EXIST / WEIGHT_NZ
    } else if (TILING_KEY_IS(811210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomWeightNzKernel, false, true, QuantType::PER_CHANNEL, true,
            QuantType::PER_TENSOR);
    // A_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST / WEIGHT_NZ
    } else if (TILING_KEY_IS(810201UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomWeightNzKernel, true, false, QuantType::PER_CHANNEL, false,
            QuantType::PER_TENSOR);
    // A_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_EXIST / WEIGHT_NZ
    } else if (TILING_KEY_IS(811201UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomWeightNzKernel, true, false, QuantType::PER_CHANNEL, true,
            QuantType::PER_TENSOR);
    // A_TRANS_B_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST / WEIGHT_NZ
    } else if (TILING_KEY_IS(810211UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomWeightNzKernel, true, true, QuantType::PER_CHANNEL, false,
            QuantType::PER_TENSOR);
    // A_TRANS_B_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_EXIST / WEIGHT_NZ
    } else if (TILING_KEY_IS(811211UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomWeightNzKernel, true, true, QuantType::PER_CHANNEL, true,
            QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_NOT_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST / WEIGHT_NZ
    } else if (TILING_KEY_IS(810300UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomWeightNzKernel, false, false, QuantType::PER_GROUP, false,
            QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_NOT_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_EXIST / WEIGHT_NZ
    } else if (TILING_KEY_IS(811300UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomWeightNzKernel, false, false, QuantType::PER_GROUP, true,
            QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST / WEIGHT_NZ
    } else if (TILING_KEY_IS(810310UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomWeightNzKernel, false, true, QuantType::PER_GROUP, false,
            QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_TRANS / PER_GROUP / PER_TENSOR / ANTIQUANT_OFFSET_EXIST / WEIGHT_NZ
    } else if (TILING_KEY_IS(811310UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(
            WeightQuantBatchMatmulV2CustomWeightNzKernel, false, true, QuantType::PER_GROUP, true,
            QuantType::PER_TENSOR);
    // A_NOT_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_EXIST_BIAS_NOT_EXIST / WEIGHT_NZ
    } else if (TILING_KEY_IS(8611200UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdMultiCoreKernel, false, false, QuantType::PER_CHANNEL, true,
            QuantType::PER_TENSOR, CubeFormat::NZ);
    // A_NOT_TRANS_B_NOT_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST_BIAS_NOT_EXIST / WEIGHT_NZ
    } else if (TILING_KEY_IS(8610200UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdMultiCoreKernel, false, false, QuantType::PER_CHANNEL, false,
            QuantType::PER_TENSOR, CubeFormat::NZ);
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_EXIST_BIAS_NOT_EXIST / WEIGHT_NZ
    } else if (TILING_KEY_IS(8611210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdMultiCoreKernel, false, true, QuantType::PER_CHANNEL, true,
            QuantType::PER_TENSOR, CubeFormat::NZ);
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST_BIAS_NOT_EXIST / WEIGHT_NZ
    } else if (TILING_KEY_IS(8610210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdMultiCoreKernel, false, true, QuantType::PER_CHANNEL, false,
            QuantType::PER_TENSOR, CubeFormat::NZ);
    // SUPPORT_L0C_TO_OUT/MULTI_SCALE_DEQUANT/A_NORMAL_LOAD/A_NOT_TRANS_B_NOT_TRANS/PER_GROUP/NONE/ANTIQUANT_OFFSET_EXIST_BIAS_NOT_EXIST/weightNZ
    } else if (TILING_KEY_IS(1000111000000003021UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdSplitKKernel, false, false, QuantType::PER_GROUP, true, QuantType::PER_GROUP,
            CubeFormat::NZ, HighPerformanceType);
    // SUPPORT_L0C_TO_OUT/MULTI_SCALE_DEQUANT/A_NORMAL_LOAD/A_NOT_TRANS_B_NOT_TRANS/PER_GROUP/NONE/ANTIQUANT_OFFSET_EXIST_BIAS_NOT_EXIST/weightNZ
    } else if (TILING_KEY_IS(1000110000000003021UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdSplitKKernel, false, false, QuantType::PER_GROUP, true, QuantType::PER_GROUP,
            CubeFormat::NZ, HighPreciseType);
    // SUPPORT_L0C_TO_OUT/MULTI_SCALE_DEQUANT/A_NORMAL_LOAD/A_NOT_TRANS_B_NOT_TRANS/PER_GROUP/NONE/ANTIQUANT_OFFSET_NOT_EXIST_BIAS_NOT_EXIST/weightNZ
    } else if (TILING_KEY_IS(1000111000000003001UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdSplitKKernel, false, false, QuantType::PER_GROUP, false, QuantType::PER_GROUP,
            CubeFormat::NZ, HighPerformanceType);
    // SUPPORT_L0C_TO_OUT/MULTI_SCALE_DEQUANT/A_NORMAL_LOAD/A_NOT_TRANS_B_NOT_TRANS/PER_GROUP/NONE/ANTIQUANT_OFFSET_NOT_EXIST_BIAS_NOT_EXIST/weightNZ
    } else if (TILING_KEY_IS(1000110000000003001UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdSplitKKernel, false, false, QuantType::PER_GROUP, false, QuantType::PER_GROUP,
            CubeFormat::NZ, HighPreciseType);
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST / PER_TENSOR / WEIGHT_NZ / HighPreciseType
    } else if (TILING_KEY_IS(28611210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdMultiCoreKernel, false, true, QuantType::PER_CHANNEL, true,
            QuantType::PER_TENSOR, CubeFormat::NZ, PrecisionType::HIGH_PRECISION);
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST / PER_TENSOR / WEIGHT_NZ / HighPreciseType
    } else if (TILING_KEY_IS(28610210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdMultiCoreKernel, false, true, QuantType::PER_CHANNEL, false,
            QuantType::PER_TENSOR, CubeFormat::NZ, PrecisionType::HIGH_PRECISION);
    // A_NOT_TRANS_B_NOT_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST / PER_TENSOR / WEIGHT_NZ
    } else if (TILING_KEY_IS(18611200UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdSplitKKernel, false, false, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR,
            CubeFormat::NZ);
    // A_NOT_TRANS_B_NOT_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST / PER_TENSOR / WEIGHT_NZ
    } else if (TILING_KEY_IS(18610200UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdSplitKKernel, false, false, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR,
            CubeFormat::NZ);
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST / PER_TENSOR / WEIGHT_NZ
    } else if (TILING_KEY_IS(18611210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdSplitKKernel, false, true, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR,
            CubeFormat::NZ);
    // A_NOT_TRANS_B_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST / PER_TENSOR / WEIGHT_NZ
    } else if (TILING_KEY_IS(18610210UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_MSD_IMPL(
            WeightQuantBatchMatmulV2MsdSplitKKernel, false, true, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR,
            CubeFormat::NZ);
    // SUPPORT_L0C_TO_OUT/MULTI_SCALE_DEQUANT/A_NORMAL_LOAD/A_NOT_TRANS_B_NOT_TRANS/PER_GROUP/NONE/ANTIQUANT_OFFSET_EXIST_BIAS_NOT_EXIST/weightNZ
    } else if (TILING_KEY_IS(1000100000000003021UL)) {
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2MsdGroupTilingData, tilingDataIn, tiling);
        WeightQuantBatchMatMulV2MsdGroupKernel<
            DTYPE_X, DTYPE_WEIGHT, DTYPE_BIAS, DTYPE_Y, false, false, QuantType::PER_GROUP, true, QuantType::PER_TENSOR,
            CubeFormat::NZ, HighPreciseType>
            op;
        op.Init(
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn,
            &tPipe);
        op.Process();
    // SUPPORT_L0C_TO_OUT/MULTI_SCALE_DEQUANT/A_NORMAL_LOAD/A_NOT_TRANS_B_NOT_TRANS/PER_GROUP/NONE/ANTIQUANT_OFFSET_NOT_EXIST_BIAS_NOT_EXIST/weightNZ
    } else if (TILING_KEY_IS(1000100000000003001UL)) {
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2MsdGroupTilingData, tilingDataIn, tiling);
        WeightQuantBatchMatMulV2MsdGroupKernel<
            DTYPE_X, DTYPE_WEIGHT, DTYPE_BIAS, DTYPE_Y, false, false, QuantType::PER_GROUP, false,
            QuantType::PER_TENSOR, CubeFormat::NZ, HighPreciseType>
            op;
        op.Init(
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn,
            &tPipe);
        op.Process();
    // SUPPORT_L0C_TO_OUT/MULTI_SCALE_DEQUANT/A_NORMAL_LOAD/A_NOT_TRANS_B_NOT_TRANS/PER_GROUP/NONE/ANTIQUANT_OFFSET_EXIST_BIAS_NOT_EXIST/weightNZ
    } else if (TILING_KEY_IS(1000101000000003021UL)) {
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2MsdGroupTilingData, tilingDataIn, tiling);
        WeightQuantBatchMatMulV2MsdGroupKernel<
            DTYPE_X, DTYPE_WEIGHT, DTYPE_BIAS, DTYPE_Y, false, false, QuantType::PER_GROUP, true, QuantType::PER_TENSOR,
            CubeFormat::NZ, HighPerformanceType>
            op;
        op.Init(
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn,
            &tPipe);
        op.Process();
    // SUPPORT_L0C_TO_OUT/MULTI_SCALE_DEQUANT/A_NORMAL_LOAD/A_NOT_TRANS_B_NOT_TRANS/PER_GROUP/NONE/ANTIQUANT_OFFSET_NOT_EXIST_BIAS_NOT_EXIST/weightNZ
    } else if (TILING_KEY_IS(1000101000000003001UL)) {
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2MsdGroupTilingData, tilingDataIn, tiling);
        WeightQuantBatchMatMulV2MsdGroupKernel<
            DTYPE_X, DTYPE_WEIGHT, DTYPE_BIAS, DTYPE_Y, false, false, QuantType::PER_GROUP, false,
            QuantType::PER_TENSOR, CubeFormat::NZ, HighPerformanceType>
            op;
        op.Init(
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn,
            &tPipe);
        op.Process();
    // SUPPORT_L0C_TO_OUT/VECTOR_ANTIQUANT/A_NORMAL_LOAD/A_NOT_TRANS_B_TRANS/PER_CHANNEL/NONE/ANTIQUANT_OFFSET_NOT_EXIST_BIAS_NOT_EXIST/weightNZ
    } else if (TILING_KEY_IS(1000010000000012001UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_CUSTOM_SPLITK_IMPL(
            WeightQuantBatchMatmulV2CustomNzSplitkKernel, false, true, QuantType::PER_CHANNEL, false,
            QuantType::PER_TENSOR, false);
    // SUPPORT_L0C_TO_OUT/VECTOR_ANTIQUANT/A_NORMAL_LOAD/A_NOT_TRANS_B_TRANS/PER_CHANNEL/NONE/ANTIQUANT_OFFSET_EXIST_BIAS_NOT_EXIST/weightNZ
    } else if (TILING_KEY_IS(1000010000000012021UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_CUSTOM_SPLITK_IMPL(
            WeightQuantBatchMatmulV2CustomNzSplitkKernel, false, true, QuantType::PER_CHANNEL, true,
            QuantType::PER_TENSOR, false);
    // SUPPORT_L0C_TO_OUT/VECTOR_ANTIQUANT/A_SINGLE_M_SINGLE_K_FULL_LOAD/A_NOT_TRANS_B_TRANS/PER_CHANNEL/NONE/ANTIQUANT_OFFSET_NOT_EXIST_BIAS_NOT_EXIST/weightNZ
    } else if (TILING_KEY_IS(1000010001000012001UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_CUSTOM_SPLITK_IMPL(
            WeightQuantBatchMatmulV2CustomNzSplitkKernel, false, true, QuantType::PER_CHANNEL, false,
            QuantType::PER_TENSOR, true);
     // SUPPORT_L0C_TO_OUT/VECTOR_ANTIQUANT/A_SINGLE_M_SINGLE_K_FULL_LOAD/A_NOT_TRANS_B_TRANS/PER_CHANNEL/NONE/ANTIQUANT_OFFSET_EXIST_BIAS_NOT_EXIST/weightNZ
    } else if (TILING_KEY_IS(1000010001000012021UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_CUSTOM_SPLITK_IMPL(
            WeightQuantBatchMatmulV2CustomNzSplitkKernel, false, true, QuantType::PER_CHANNEL, true,
            QuantType::PER_TENSOR, true);
    }
#endif
#endif
#else
    //ATrans / antiQuantType / hasAntiQuantOffset / L1FullLoadMode / WeightType / Batch
    // A_NOT_TRANS / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ZERO
    if (TILING_KEY_IS(80010)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzPerformanceKernel, false, true, QuantType::PER_TENSOR, false);
    // A_TRANS / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ZERO
    } else if (TILING_KEY_IS(80011)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzPerformanceKernel, true, true, QuantType::PER_TENSOR, false);
    // A_NOT_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ZERO
    } else if (TILING_KEY_IS(80020)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzPerformanceKernel, false, true, QuantType::PER_CHANNEL, false);
    // A_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ZERO
    } else if (TILING_KEY_IS(80021)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzPerformanceKernel, true, true, QuantType::PER_CHANNEL, false);
    // A_NOT_TRANS / PER_GROUP / ANTIQUANT_OFFSET_NOT_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ZERO
    } else if (TILING_KEY_IS(80030)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzPerformanceKernel, false, true, QuantType::PER_GROUP, false);
    // A_TRANS / PER_GROUP / ANTIQUANT_OFFSET_NOT_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ZERO
    } else if (TILING_KEY_IS(80031)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzPerformanceKernel, true, true, QuantType::PER_GROUP, false);
    // A_NOT_TRANS / PER_TENSOR / ANTIQUANT_OFFSET_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ZERO
    } else if (TILING_KEY_IS(80110)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzPerformanceKernel, false, true, QuantType::PER_TENSOR, true);
    // A_TRANS / PER_TENSOR / ANTIQUANT_OFFSET_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ZERO
    } else if (TILING_KEY_IS(80111)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzPerformanceKernel, true, true, QuantType::PER_TENSOR, true);
    // A_NOT_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ZERO
    } else if (TILING_KEY_IS(80120)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzPerformanceKernel, false, true, QuantType::PER_CHANNEL, true);
    // A_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ZERO
    } else if (TILING_KEY_IS(80121)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzPerformanceKernel, true, true, QuantType::PER_CHANNEL, true);
    // A_NOT_TRANS / PER_GROUP / ANTIQUANT_OFFSET_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ZERO
    } else if (TILING_KEY_IS(80130)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzPerformanceKernel, false, true, QuantType::PER_GROUP, true);
    // A_TRANS / PER_GROUP / ANTIQUANT_OFFSET_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ZERO
    } else if (TILING_KEY_IS(80131)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzPerformanceKernel, true, true, QuantType::PER_GROUP, true);
    // A_NOT_TRANS / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ONE
    } else if (TILING_KEY_IS(180010)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzKernel, false, true, QuantType::PER_TENSOR, false);
    // A_TRANS / PER_TENSOR / ANTIQUANT_OFFSET_NOT_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ONE
    } else if (TILING_KEY_IS(180011)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzKernel, true, true, QuantType::PER_TENSOR, false);
    // A_NOT_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ONE
    } else if (TILING_KEY_IS(180020)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzKernel, false, true, QuantType::PER_CHANNEL, false);
    // A_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_NOT_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ONE
    } else if (TILING_KEY_IS(180021)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzKernel, true, true, QuantType::PER_CHANNEL, false);
    // A_NOT_TRANS / PER_GROUP / ANTIQUANT_OFFSET_NOT_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ONE
    } else if (TILING_KEY_IS(180030)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzKernel, false, true, QuantType::PER_GROUP, false);
    // A_TRANS / PER_GROUP / ANTIQUANT_OFFSET_NOT_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ONE
    } else if (TILING_KEY_IS(180031)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzKernel, true, true, QuantType::PER_GROUP, false);
    // A_NOT_TRANS / PER_TENSOR / ANTIQUANT_OFFSET_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ONE
    } else if (TILING_KEY_IS(180110)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzKernel, false, true, QuantType::PER_TENSOR, true);
    // A_TRANS / PER_TENSOR / ANTIQUANT_OFFSET_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ONE
    } else if (TILING_KEY_IS(180111)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzKernel, true, true, QuantType::PER_TENSOR, true);
    // A_NOT_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ONE
    } else if (TILING_KEY_IS(180120)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzKernel, false, true, QuantType::PER_CHANNEL, true);
    // A_TRANS / PER_CHANNEL / ANTIQUANT_OFFSET_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ONE
    } else if (TILING_KEY_IS(180121)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzKernel, true, true, QuantType::PER_CHANNEL, true);
    // A_NOT_TRANS / PER_GROUP / ANTIQUANT_OFFSET_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ONE
    } else if (TILING_KEY_IS(180130)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzKernel, false, true, QuantType::PER_GROUP, true);
    // A_TRANS / PER_GROUP / ANTIQUANT_OFFSET_EXIST / NONE_AB_K / WEIGHT_NZ / BATCH_ONE
    } else if (TILING_KEY_IS(180131)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_NZ_IMPL(
            WeightQuantBatchMatmulV2WeightNzKernel, true, true, QuantType::PER_GROUP, true);
    }
#endif
}