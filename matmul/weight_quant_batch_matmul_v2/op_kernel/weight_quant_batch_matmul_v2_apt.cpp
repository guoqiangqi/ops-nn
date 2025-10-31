/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/* !
 * \file weight_quant_batch_matmul_v2_apt.cpp
 * \brief
 */
#define ENABLE_L2_CACHE
#include "weight_quant_batch_matmul_v2_constant.h"
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "lib/matmul_intf.h"

using AscendC::int4b_t;
using AscendC::ONE_BLK_SIZE;

#if defined(ORIG_DTYPE_X) && ((defined(DT_BF16) && ORIG_DTYPE_X == DT_BF16)) || \
    ((defined(DT_FLOAT16) && ORIG_DTYPE_X == DT_FLOAT16))
#define A16
#endif
#if defined(ORIG_DTYPE_WEIGHT) && \
    ((defined(DT_INT4) && ORIG_DTYPE_WEIGHT == DT_INT4) || (defined(DT_INT32) && ORIG_DTYPE_WEIGHT == DT_INT32))
#define S4
#undef DTYPE_WEIGHT
#define DTYPE_WEIGHT AscendC::int4b_t
#undef ORIG_DTYPE_WEIGHT
#define ORIG_DTYPE_WEIGHT DT_INT4
#endif
#if defined(ORIG_DTYPE_ANTIQUANT_SCALE) && (ORIG_DTYPE_ANTIQUANT_SCALE == DT_FLOAT8_E8M0)
#define MICROSCALING
#endif
#if !defined(MICROSCALING) && defined(ORIG_DTYPE_WEIGHT) &&              \
    ((defined(DT_FLOAT4_E2M1) && ORIG_DTYPE_WEIGHT == DT_FLOAT4_E2M1) || \
     (defined(DT_FLOAT4_E1M2) && ORIG_DTYPE_WEIGHT == DT_FLOAT4_E1M2) || \
     (defined(DT_FLOAT) && ORIG_DTYPE_WEIGHT == DT_FLOAT))
#define F4
#if (defined(DT_FLOAT) && ORIG_DTYPE_WEIGHT == DT_FLOAT)
#undef DTYPE_WEIGHT
#define DTYPE_WEIGHT fp4x2_e2m1_t
#endif
#endif
#if defined(ORIG_DTYPE_WEIGHT) && (defined(DT_INT8) && ORIG_DTYPE_WEIGHT == DT_INT8)
#define S8
#endif
#if defined(ORIG_DTYPE_X) && defined(DT_BF16) && ORIG_DTYPE_X == DT_BF16
#define X_BF16
#endif
#if defined(FORMAT_WEIGHT) && defined(FORMAT_FRACTAL_NZ) && FORMAT_WEIGHT != FORMAT_FRACTAL_NZ
#define WEIGHT_ND
#endif

#if !defined(__DAV_310R6__)
#if defined(ORIG_DTYPE_WEIGHT)
#if (                                                                                                               \
    ORIG_DTYPE_WEIGHT == DT_INT8 || ORIG_DTYPE_WEIGHT == DT_FLOAT8_E5M2 || ORIG_DTYPE_WEIGHT == DT_FLOAT8_E4M3FN || \
    ORIG_DTYPE_WEIGHT == DT_HIFLOAT8)
#define WEIGHT_B8_BRANCH
#endif
#if (ORIG_DTYPE_WEIGHT == DT_FLOAT8_E5M2 || ORIG_DTYPE_WEIGHT == DT_FLOAT8_E4M3FN || ORIG_DTYPE_WEIGHT == DT_HIFLOAT8)
#define WEIGHT_F8_INPUT
#endif
#endif
#if defined(ORIG_DTYPE_WEIGHT) && defined(DT_FLOAT) && ORIG_DTYPE_WEIGHT == DT_FLOAT
#undef DTYPE_WEIGHT
#define DTYPE_WEIGHT fp4x2_e2m1_t
#endif
#endif

#if !defined(__DAV_310R6__) && !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102))
#if defined(A16) && (defined(S4) || defined(F4) || defined(S8))
#include "arch35/weight_quant_batch_matmul_v2_reg_base.h"
#endif

#if defined(A16) && (defined(S4) || defined(S8) || defined(WEIGHT_F8_INPUT) || defined(MICROSCALING))
#include "arch35/n_first/weight_quant_batch_matmul_v2_basic_block_controller.h"
#endif

#if defined(A16) && (defined(S4) || defined(S8) || defined(WEIGHT_F8_INPUT))
#include "arch35/act_convertor.h"
using WeightQuantBatchMatmulV2::Arch35::Act::InvokeActKernel;
#endif
#endif

#if defined(__DAV_310R6__)
#include "arch35/n_first/weight_quant_batch_matmul_v2_basic_block_controller.h"
#endif

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
#include "arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h"
#endif

using namespace WeightQuantBatchMatmulV2;
using namespace WeightQuantBatchMatmulV2::Arch35;

#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102))
static constexpr VecAntiQuantConfig VEC_ANTIQUANT_CONFIG_0 = {2, 512};
static constexpr VecAntiQuantConfig VEC_ANTIQUANT_CONFIG_1 = {4, 512};
static constexpr VecAntiQuantConfig VEC_ANTIQUANT_CONFIG_2 = {2, 1024};
static constexpr VecAntiQuantConfig VEC_ANTIQUANT_CONFIG_3 = {4, 256};
static constexpr VecAntiQuantConfig VEC_ANTIQUANT_CONFIG_4 = {2, 256};
#define INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(templateClass, ...)                                       \
    do {                                                                                                         \
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2ASTilingData, tilingDataIn, tiling);                 \
        templateClass<DTYPE_X, DTYPE_WEIGHT, DTYPE_ANTIQUANT_SCALE, DTYPE_BIAS, DTYPE_Y, __VA_ARGS__> op;        \
        op.Init(                                                                                                 \
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn, \
            &tPipe);                                                                                             \
        op.Process();                                                                                            \
    } while (0)
#endif

#if !defined(__DAV_310R6__) && !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102))
#define INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(templateClass, ...)                                             \
    do {                                                                                                         \
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2RegBaseTilingData, tilingDataIn, tiling);            \
        templateClass<DTYPE_X, DTYPE_WEIGHT, DTYPE_BIAS, DTYPE_Y, __VA_ARGS__> op;                               \
        op.Init(                                                                                                 \
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn, \
            &tPipe);                                                                                             \
        op.Process();                                                                                            \
    } while (0)
#endif

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
#define INVOKE_WEIGHT_QUANT_BMM_OP_ASW_IMPL(templateClass, ...)                                                  \
    do {                                                                                                         \
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2ASWTilingData, tilingDataIn, tiling);                \
        templateClass<DTYPE_X, DTYPE_WEIGHT, DTYPE_BIAS, DTYPE_Y, __VA_ARGS__> op;                               \
        op.Init(                                                                                                 \
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn, \
            &tPipe);                                                                                             \
        op.Process();                                                                                            \
    } while (0)
#endif

extern "C" __global__ __aicore__ void weight_quant_batch_matmul_v2(
    GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset, GM_ADDR quantScale, GM_ADDR quantOffset,
    GM_ADDR bias, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }
    AscendC::TPipe tPipe;

#if !defined(__DAV_310R6__) && !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102))
#undef DTYPE_BIAS
#define DTYPE_BIAS DTYPE_X
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(S8) && defined(WEIGHT_ND)
    if (TILING_KEY_IS(2000020000000012100UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:0
        InvokeActKernel<2000020000000012100UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020001000012100UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:1
        InvokeActKernel<2000020001000012100UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020002000012100UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:2
        InvokeActKernel<2000020002000012100UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020003000012100UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:3
        InvokeActKernel<2000020003000012100UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020000000012120UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:0
        InvokeActKernel<2000020000000012120UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020001000012120UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:1
        InvokeActKernel<2000020001000012120UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020002000012120UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:2
        InvokeActKernel<2000020002000012120UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020003000012120UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:3
        InvokeActKernel<2000020003000012120UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000030003000002100UL)) {
        // trans:FF per-channel hasOffset:F algo:func algo_sub:3
        InvokeActKernel<2000030003000002100UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000030003000002120UL)) {
        // trans:FF per-channel hasOffset:T algo:func algo_sub:3
        InvokeActKernel<2000030003000002120UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000030004000011100UL)) {
        // trans:FT per-tensor hasOffset:F algo:func algo_sub:4
        InvokeActKernel<2000030004000011100UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000030004000011120UL)) {
        // trans:FT per-tensor hasOffset:T algo:func algo_sub:4
        InvokeActKernel<2000030004000011120UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000030003000001100UL)) {
        // trans:FF per-tensor hasOffset:F algo:func algo_sub:3
        InvokeActKernel<2000030003000001100UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000030003000001120UL)) {
        // trans:FF per-tensor hasOffset:T algo:func algo_sub:3
        InvokeActKernel<2000030003000001120UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(100300)) {
        // trans:FF per-group hasOffset:F
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, false, false, QuantType::PER_GROUP, false);
    } else if (TILING_KEY_IS(100310)) {
        // trans:FT per-group hasOffset:F
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, true, false, QuantType::PER_GROUP, false);
    } else if (TILING_KEY_IS(101300)) {
        // trans:FF per-group hasOffset:T
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, false, true, QuantType::PER_GROUP, false);
    } else if (TILING_KEY_IS(101310)) {
        // trans:FT per-group hasOffset:T
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, true, true, QuantType::PER_GROUP, false);
    }
#if defined(X_BF16)
#undef DTYPE_BIAS
#define DTYPE_BIAS float
    if (TILING_KEY_IS(2000020000000012140UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:0
        InvokeActKernel<2000020000000012140UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020001000012140UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:1
        InvokeActKernel<2000020001000012140UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020002000012140UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:2
        InvokeActKernel<2000020002000012140UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020003000012140UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:3
        InvokeActKernel<2000020003000012140UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020000000012160UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:0
        InvokeActKernel<2000020000000012160UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020001000012160UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:1
        InvokeActKernel<2000020001000012160UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020002000012160UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:2
        InvokeActKernel<2000020002000012160UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020003000012160UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:3
        InvokeActKernel<2000020003000012160UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000030003000002140UL)) {
        // trans:FF per-channel hasOffset:F algo:func algo_sub:3
        InvokeActKernel<2000030003000002140UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000030003000002160UL)) {
        // trans:FF per-channel hasOffset:T algo:func algo_sub:3
        InvokeActKernel<2000030003000002160UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000030004000011140UL)) {
        // trans:FT per-tensor hasOffset:F algo:func algo_sub:4
        InvokeActKernel<2000030004000011140UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000030004000011160UL)) {
        // trans:FT per-tensor hasOffset:T algo:func algo_sub:4
        InvokeActKernel<2000030004000011160UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000030003000001140UL)) {
        // trans:FF per-tensor hasOffset:F algo:func algo_sub:3
        InvokeActKernel<2000030003000001140UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000030003000001160UL)) {
        // trans:FF per-tensor hasOffset:T algo:func algo_sub:3
        InvokeActKernel<2000030003000001160UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(1100300)) {
        // trans:FF per-group hasOffset:F
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, false, false, QuantType::PER_GROUP, false);
    } else if (TILING_KEY_IS(1100310)) {
        // trans:FT per-group hasOffset:F
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, true, false, QuantType::PER_GROUP, false);
    } else if (TILING_KEY_IS(1101300)) {
        // trans:FF per-group hasOffset:T
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, false, true, QuantType::PER_GROUP, false);
    } else if (TILING_KEY_IS(1101310)) {
        // trans:FT per-group hasOffset:T
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, true, true, QuantType::PER_GROUP, false);
    }
#endif
#endif

#if defined(WEIGHT_F8_INPUT) && defined(WEIGHT_ND)
    if (TILING_KEY_IS(2000020000000012100UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:0
        InvokeActKernel<2000020000000012100UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020001000012100UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:1
        InvokeActKernel<2000020001000012100UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020002000012100UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:2
        InvokeActKernel<2000020002000012100UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020003000012100UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:3
        InvokeActKernel<2000020003000012100UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020000000012120UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:0
        InvokeActKernel<2000020000000012120UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020001000012120UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:1
        InvokeActKernel<2000020001000012120UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020002000012120UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:2
        InvokeActKernel<2000020002000012120UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020003000012120UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:3
        InvokeActKernel<2000020003000012120UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000030003000002100UL)) {
        // trans:FF per-channel hasOffset:F algo:func algo_sub:3
        InvokeActKernel<2000030003000002100UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000030003000002120UL)) {
        // trans:FF per-channel hasOffset:T algo:func algo_sub:3
        InvokeActKernel<2000030003000002120UL>(KERNEL_PARAMS);
    }
#if defined(X_BF16)
#undef DTYPE_BIAS
#define DTYPE_BIAS float
    if (TILING_KEY_IS(2000020000000012140UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:0
        InvokeActKernel<2000020000000012140UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020001000012140UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:1
        InvokeActKernel<2000020001000012140UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020002000012140UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:2
        InvokeActKernel<2000020002000012140UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020003000012140UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:3
        InvokeActKernel<2000020003000012140UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020000000012160UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:0
        InvokeActKernel<2000020000000012160UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020001000012160UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:1
        InvokeActKernel<2000020001000012160UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020002000012160UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:2
        InvokeActKernel<2000020002000012160UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020003000012160UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:3
        InvokeActKernel<2000020003000012160UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000030003000002140UL)) {
        // trans:FF per-channel hasOffset:F algo:func algo_sub:3
        InvokeActKernel<2000030003000002140UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000030003000002160UL)) {
        // trans:FF per-channel hasOffset:T algo:func algo_sub:3
        InvokeActKernel<2000030003000002160UL>(KERNEL_PARAMS);
    }
#endif
#endif

#if (defined(MICROSCALING))
#if defined(WEIGHT_ND)
    if (TILING_KEY_IS(2000020002000014100UL)) {
        // trans:FT mx hasOffset:F algo:perf algo_sub:2
        static constexpr WqmmConfig wqmmCfg = {false,         true, QuantType::MX, false, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_2);
    } else if (TILING_KEY_IS(2000030003000004100UL)) {
        // trans:FF mx hasOffset:F algo:func algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {false,         false, QuantType::MX, false, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    }
#else
    if (TILING_KEY_IS(2000020003000004101UL)) {
        // trans:FF mx hasOffset:F algo:perf algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {false,         false, QuantType::MX, false, QuantType::PER_TENSOR,
                                               CubeFormat::NZ};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    } else if (TILING_KEY_IS(2000020001000004101UL)) {
        // trans:FF mx hasOffset:F algo:perf algo_sub:1
        static constexpr WqmmConfig wqmmCfg = {false,         false, QuantType::MX, false, QuantType::PER_TENSOR,
                                               CubeFormat::NZ};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_1);
    }
#endif
#if defined(X_BF16)
#undef DTYPE_BIAS
#define DTYPE_BIAS float
#if defined(WEIGHT_ND)
    if (TILING_KEY_IS(2000020002000014140UL)) {
        // trans:FT mx hasOffset:F algo:perf algo_sub:2
        static constexpr WqmmConfig wqmmCfg = {false,         true, QuantType::MX, false, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_2);
    } else if (TILING_KEY_IS(2000030003000004140UL)) {
        // trans:FF mx hasOffset:F algo:func algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {false,         false, QuantType::MX, false, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    }
#else
    if (TILING_KEY_IS(2000020003000004141UL)) {
        // trans:FF mx hasOffset:F algo:perf algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {false,         false, QuantType::MX, true, QuantType::PER_TENSOR,
                                               CubeFormat::NZ};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    } else if (TILING_KEY_IS(2000020001000004141UL)) {
        // trans:FF mx hasOffset:F algo:perf algo_sub:1
        static constexpr WqmmConfig wqmmCfg = {false,         false, QuantType::MX, true, QuantType::PER_TENSOR,
                                               CubeFormat::NZ};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_1);
    }
#endif
#endif
#endif

#if defined(F4) && !defined(WEIGHT_ND)
    if (TILING_KEY_IS(10100300UL)) {
        // trans:FF per-group hasOffset:F
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, false, false, QuantType::PER_GROUP, true);
    } else if (TILING_KEY_IS(10101300UL)) {
        // trans:FF per-group hasOffset:T
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, false, true, QuantType::PER_GROUP, true);
    }
#if defined(X_BF16)
#undef DTYPE_BIAS
#define DTYPE_BIAS float
    if (TILING_KEY_IS(11100300UL)) {
        // trans:FF per-group hasOffset:F
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, false, false, QuantType::PER_GROUP, true);
    } else if (TILING_KEY_IS(11101300UL)) {
        // trans:FF per-group hasOffset:T
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, false, true, QuantType::PER_GROUP, true);
    }
#endif
#endif

#if defined(S4)
#if defined(WEIGHT_ND)
    if (TILING_KEY_IS(100300UL)) {
        // trans:FF per-group hasOffset:F
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, false, false, QuantType::PER_GROUP);
    } else if (TILING_KEY_IS(100310UL)) {
        // trans:FT per-group hasOffset:F
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, true, false, QuantType::PER_GROUP);
    } else if (TILING_KEY_IS(101300UL)) {
        // trans:FF per-group hasOffset:T
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, false, true, QuantType::PER_GROUP);
    } else if (TILING_KEY_IS(101310UL)) {
        // trans:FT per-group hasOffset:T
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, true, true, QuantType::PER_GROUP);
    } else if (TILING_KEY_IS(2000030004000011100UL)) {
        // trans:FT per-tensor hasOffset:F algo:func algo_sub:4
        static constexpr WqmmConfig wqmmCfg = {false,         true, QuantType::PER_TENSOR, false, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_1);
    } else if (TILING_KEY_IS(2000030004000011120UL)) {
        // trans:FT per-tensor hasOffset:T algo:func algo_sub:4
        static constexpr WqmmConfig wqmmCfg = {false,         true, QuantType::PER_TENSOR, true, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_1);
    } else if (TILING_KEY_IS(2000030003000002100UL)) {
        // trans:FF per-channel hasOffset:F algo:func algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {
            false, false, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    } else if (TILING_KEY_IS(2000030003000002120UL)) {
        // trans:FF per-channel hasOffset:T algo:func algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {
            false, false, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    } else if (TILING_KEY_IS(2000030003000001100UL)) {
        // trans:FF per-tensor hasOffset:F algo:func algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {
            false, false, QuantType::PER_TENSOR, false, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    } else if (TILING_KEY_IS(2000030003000001120UL)) {
        // trans:FF per-tensor hasOffset:T algo:func algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {false,         false, QuantType::PER_TENSOR, true, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    } else if (TILING_KEY_IS(2000020000000012100UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:0
        static constexpr WqmmConfig wqmmCfg = {
            false, true, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_0);
    } else if (TILING_KEY_IS(2000020001000012100UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:1
        static constexpr WqmmConfig wqmmCfg = {
            false, true, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_1);
    } else if (TILING_KEY_IS(2000020002000012100UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:2
        static constexpr WqmmConfig wqmmCfg = {
            false, true, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_2);
    } else if (TILING_KEY_IS(2000020003000012100UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {
            false, true, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    } else if (TILING_KEY_IS(2000020000000012120UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:0
        static constexpr WqmmConfig wqmmCfg = {false,         true, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_0);
    } else if (TILING_KEY_IS(2000020001000012120UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:1
        static constexpr WqmmConfig wqmmCfg = {false,         true, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_1);
    } else if (TILING_KEY_IS(2000020002000012120UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:2
        static constexpr WqmmConfig wqmmCfg = {false,         true, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_2);
    } else if (TILING_KEY_IS(2000020003000012120UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {false,         true, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    }
#if defined(X_BF16)
#undef DTYPE_BIAS
#define DTYPE_BIAS float
    if (TILING_KEY_IS(1100300UL)) {
        // trans:FF per-group hasOffset:F
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, false, false, QuantType::PER_GROUP);
    } else if (TILING_KEY_IS(1100310UL)) {
        // trans:FT per-group hasOffset:F
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, true, false, QuantType::PER_GROUP);
    } else if (TILING_KEY_IS(1101300UL)) {
        // trans:FF per-group hasOffset:T
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, false, true, QuantType::PER_GROUP);
    } else if (TILING_KEY_IS(1101310UL)) {
        // trans:FT per-group hasOffset:T
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, true, true, QuantType::PER_GROUP);
    } else if (TILING_KEY_IS(2000030004000011140UL)) {
        // trans:FT per-tensor hasOffset:F algo:func algo_sub:4
        static constexpr WqmmConfig wqmmCfg = {false,         true, QuantType::PER_TENSOR, false, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_1);
    } else if (TILING_KEY_IS(2000030004000011160UL)) {
        // trans:FT per-tensor hasOffset:T algo:func algo_sub:4
        static constexpr WqmmConfig wqmmCfg = {false,         true, QuantType::PER_TENSOR, true, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_1);
    } else if (TILING_KEY_IS(2000030003000001140UL)) {
        // trans:FF per-tensor hasOffset:F algo:func algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {
            false, false, QuantType::PER_TENSOR, false, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    } else if (TILING_KEY_IS(2000030003000001160UL)) {
        // trans:FF per-tensor hasOffset:T algo:func algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {false,         false, QuantType::PER_TENSOR, true, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    } else if (TILING_KEY_IS(2000030003000002140UL)) {
        // trans:FF per-channel hasOffset:F algo:func algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {
            false, false, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    } else if (TILING_KEY_IS(2000030003000002160UL)) {
        // trans:FF per-channel hasOffset:T algo:func algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {
            false, false, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    } else if (TILING_KEY_IS(2000020000000012140UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:0
        static constexpr WqmmConfig wqmmCfg = {
            false, true, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_0);
    } else if (TILING_KEY_IS(2000020001000012140UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:1
        static constexpr WqmmConfig wqmmCfg = {
            false, true, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_1);
    } else if (TILING_KEY_IS(2000020002000012140UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:2
        static constexpr WqmmConfig wqmmCfg = {
            false, true, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_2);
    } else if (TILING_KEY_IS(2000020003000012140UL)) {
        // trans:FT per-channel hasOffset:F algo:perf algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {
            false, true, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    } else if (TILING_KEY_IS(2000020000000012160UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:0
        static constexpr WqmmConfig wqmmCfg = {false,         true, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_0);
    } else if (TILING_KEY_IS(2000020001000012160UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:1
        static constexpr WqmmConfig wqmmCfg = {false,         true, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_1);
    } else if (TILING_KEY_IS(2000020002000012160UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:2
        static constexpr WqmmConfig wqmmCfg = {false,         true, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_2);
    } else if (TILING_KEY_IS(2000020003000012160UL)) {
        // trans:FT per-channel hasOffset:T algo:perf algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {false,         true, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    }
#endif
#else
    if (TILING_KEY_IS(10100300UL)) {
        // trans:FF per-group hasOffset:F
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, false, false, QuantType::PER_GROUP, true);
    } else if (TILING_KEY_IS(10101300UL)) {
        // trans:FF per-group hasOffset:T
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, false, true, QuantType::PER_GROUP, true);
    } else if (TILING_KEY_IS(2000020003000002101UL)) {
        // trans:FF per-channel hasOffset:F algo:perf algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {
            false, false, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR, CubeFormat::NZ};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    } else if (TILING_KEY_IS(2000020003000002121UL)) {
        // trans:FF per-channel hasOffset:T algo:perf algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {
            false, false, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR, CubeFormat::NZ};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    } else if (TILING_KEY_IS(2000020002000003101UL)) {
        // trans:FF per-group hasOffset:F algo:perf algo_sub:2
        InvokeActKernel<2000020002000003101UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020002000003121UL)) {
        // trans:FF per-group hasOffset:T algo:perf algo_sub:2
        InvokeActKernel<2000020002000003121UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020001000003101UL)) {
        // trans:FF per-group hasOffset:F algo:perf algo_sub:1
        InvokeActKernel<2000020001000003101UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020001000003121UL)) {
        // trans:FF per-group hasOffset:T algo:perf algo_sub:1
        InvokeActKernel<2000020001000003121UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020006000003101UL)) {
        // trans:FF per-group hasOffset:F algo:perf algo_sub:6
        InvokeActKernel<2000020006000003101UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020006000003121UL)) {
        // trans:FF per-group hasOffset:T algo:perf algo_sub:6
        InvokeActKernel<2000020006000003121UL>(KERNEL_PARAMS);
    }
#if defined(X_BF16)
#undef DTYPE_BIAS
#define DTYPE_BIAS float
    if (TILING_KEY_IS(11100300UL)) {
        // trans:FF per-group hasOffset:F
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, false, false, QuantType::PER_GROUP, true);
    } else if (TILING_KEY_IS(11101300UL)) {
        // trans:FF per-group hasOffset:T
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(
            WeightQuantBatchMatmulV2RegBaseKernel, false, false, true, QuantType::PER_GROUP, true);
    } else if (TILING_KEY_IS(2000020003000002141UL)) {
        // trans:FF per-channel hasOffset:F algo:perf algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {
            false, false, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR, CubeFormat::NZ};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    } else if (TILING_KEY_IS(2000020003000002161UL)) {
        // trans:FF per-channel hasOffset:T algo:perf algo_sub:3
        static constexpr WqmmConfig wqmmCfg = {
            false, false, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR, CubeFormat::NZ};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_3);
    } else if (TILING_KEY_IS(2000020002000003141UL)) {
        // trans:FF per-group hasOffset:F algo:perf algo_sub:2
        InvokeActKernel<2000020002000003141UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020002000003161UL)) {
        // trans:FF per-group hasOffset:T algo:perf algo_sub:2
        InvokeActKernel<2000020002000003161UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020001000003141UL)) {
        // trans:FF per-group hasOffset:F algo:perf algo_sub:1
        InvokeActKernel<2000020001000003141UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020001000003161UL)) {
        // trans:FF per-group hasOffset:T algo:perf algo_sub:1
        InvokeActKernel<2000020001000003161UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020006000003141UL)) {
        // trans:FF per-group hasOffset:F algo:perf algo_sub:6
        InvokeActKernel<2000020006000003141UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(2000020006000003161UL)) {
        // trans:FF per-group hasOffset:T algo:perf algo_sub:6
        InvokeActKernel<2000020006000003161UL>(KERNEL_PARAMS);
    }
#endif
#endif
#endif
#endif

#if defined(__DAV_310R6__)
#undef DTYPE_BIAS
#define DTYPE_BIAS DTYPE_X
    // 该分支处理bias与A类型一致的情况
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#if defined(WEIGHT_ND)
    if (TILING_KEY_IS(5000030000000012100)) {
        static constexpr WqmmConfig wqmmCfg = {
            false, true, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_0);
    } else if (TILING_KEY_IS(5000030000000012120)) {
        static constexpr WqmmConfig wqmmCfg = {false,         true, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_0);
    } else if (TILING_KEY_IS(5000030005000002100)) {
        static constexpr WqmmConfig wqmmCfg = {
            false, false, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_4);
    } else if (TILING_KEY_IS(5000030005000002120)) {
        static constexpr WqmmConfig wqmmCfg = {
            false, false, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_4);
    }
#endif
#if defined(X_BF16)
#undef DTYPE_BIAS
#define DTYPE_BIAS float
    // 该分支处理A数据类型为BF16且bias为fp32的情况
    if (TILING_KEY_IS(5000030000000012140)) {
        static constexpr WqmmConfig wqmmCfg = {
            false, true, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_0);
    } else if (TILING_KEY_IS(5000030000000012160)) {
        static constexpr WqmmConfig wqmmCfg = {false,         true, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR,
                                               CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_0);
    } else if (TILING_KEY_IS(5000030005000002140)) {
        static constexpr WqmmConfig wqmmCfg = {
            false, false, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_4);
    } else if (TILING_KEY_IS(5000030005000002160)) {
        static constexpr WqmmConfig wqmmCfg = {
            false, false, QuantType::PER_CHANNEL, true, QuantType::PER_TENSOR, CubeFormat::ND};
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_4);
    }
#endif
#endif

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
#undef DTYPE_BIAS
#define DTYPE_BIAS DTYPE_X
#if (defined(FORMAT_WEIGHT) && (FORMAT_WEIGHT != FORMAT_FRACTAL_NZ))
    if (TILING_KEY_IS(3000240000000001100UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_ASW_IMPL(
            WeightQuantBatchMatmulV2ASWKernel, false, false, QuantType::PER_TENSOR, false, QuantType::PER_TENSOR);
    } else if (TILING_KEY_IS(3000240000000002100UL)) {
        INVOKE_WEIGHT_QUANT_BMM_OP_ASW_IMPL(
            WeightQuantBatchMatmulV2ASWKernel, false, false, QuantType::PER_CHANNEL, false, QuantType::PER_TENSOR);
    }
#endif
#endif
}