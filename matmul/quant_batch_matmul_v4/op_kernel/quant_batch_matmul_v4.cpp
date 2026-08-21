/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4.cpp
 * \brief
 */

// #define K_MAX_SHAPE_DIM 0
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "lib/matmul_intf.h"
#include "quant_batch_matmul_v4_tiling_key.h"
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220 || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3003) || (defined(__CCE_AICORE__) && __CCE_AICORE__ == 200)
    #include "quant_batch_matmul_v4_msd.h"
    #if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
        /* 310P: only MSD V200 kernel, perblock/pergroup are A2/A3-only */
        #include "quant_batch_matmul_v4_msd_v200.h"
        /* 310P: in-kernel ND->I4ZN weight conversion (replaces host pre-arrangement) */
        #include "quant_batch_matmul_v4_w4trans.h"
    #else
        /* A2/A3: MSD + perblock + pergroup */
        #include "quant_batch_matmul_v4_perblock.h"
        #include "quant_batch_matmul_v4_pergroup.h"
    #endif
#endif

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
#define QBMMV4_MSD_CLASS QuantBatchMatmulV4MsdV200
#else
#define QBMMV4_MSD_CLASS QuantBatchMatmulV4Msd
#endif

/* 310P unified core: ASCEND_IS_AIV / ASCEND_IS_AIC are both false in MIX mode
 * (310p-porting-skill RULE 9 — MIX-core conditional dead). Preprocessing must
 * run unconditionally on 310P. On A2/A3 only AIV cores do preprocessing. */
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
    #define MSD_DO_PREPROCESS true
    /* 310P: convert ND int4 x2 into I4ZN workspace in-kernel (A2/A3 keep
     * host-side arrangement; NZ-format x2 on 310P keeps its own path). */
    #define MSD_DO_W4TRANS(WeightNz) (!(WeightNz))
    /* 310P K_G: decode the trans_quant_param u64 scale into fp32 workspace
     * once per kernel (the manual fp32 dequant path reads it per group). */
    #define MSD_DO_SCALE_DECODE(Qt) ((Qt) == QuantType::K_G)
#else
    #define MSD_DO_PREPROCESS ASCEND_IS_AIV
    #define MSD_DO_W4TRANS(WeightNz) (false && (WeightNz))
    #define MSD_DO_SCALE_DECODE(Qt) (false)
#endif

#define QBMM_MSD_IMPL_CLASS(quantType, ...)                                                                                          \
    do {                                                                                                                             \
        GET_TILING_DATA_WITH_STRUCT(QuantBatchMatmulV4MsdTilingData, tilingDataIn, tiling);                                          \
        /* I4ZN region byte offset: right after the parallNum*coreNum*baseM*baseN half mmOut slots                                   \
         * (matches the tiling workspaceSize computation). */                                                                        \
        uint64_t znOff = static_cast<uint64_t>(tilingDataIn.parallNum) *                                                             \
                         tilingDataIn.coreNum * tilingDataIn.matmulTiling.baseM *                                                    \
                         tilingDataIn.matmulTiling.baseN * sizeof(int16_t);                                                          \
        uint64_t znBytes = static_cast<uint64_t>(tilingDataIn.kSize) * tilingDataIn.nSize / 2;                                       \
        if (MSD_DO_PREPROCESS) {                                                                                                     \
            QuantBatchMatmulV4MsdPre opPre;                                                                                          \
            opPre.Init(x1, x1, userWS, &tilingDataIn, &tPipe);                                                                       \
            opPre.Process();                                                                                                         \
            if (MSD_DO_W4TRANS(weightNz)) {                                                                                          \
                /* 310P ND x2: in-kernel ND->I4ZN conversion into workspace. */                                                      \
                QuantBatchMatmulV4W4TransPre w4Pre;                                                                                  \
                w4Pre.Init(x2, userWS, znOff, &tilingDataIn, &tPipe);                                                                \
                w4Pre.Process();                                                                                                     \
            }                                                                                                                        \
            if (MSD_DO_SCALE_DECODE(quantType)) {                                                                                    \
                /* 310P K_G: decode the trans_quant_param u64 scale (fp32 in the low                                                 \
                 * word) into a PER-CORE fp32 workspace region after the zn copies                                                   \
                 * (writer==reader; see ScaleDecodePre for the §8.3 rationale). */                                                   \
                QuantBatchMatmulV4ScaleDecodePre sPre;                                                                               \
                sPre.Init(x2_scale, userWS, znOff + tilingDataIn.coreNum * znBytes, &tilingDataIn);                                  \
                sPre.Process();                                                                                                      \
            }                                                                                                                        \
            tPipe.Reset();                                                                                                           \
            tPipe.Destroy();                                                                                                         \
            tPipe.Init();                                                                                                            \
        }                                                                                                                            \
        SyncAll<false>();                                                                                                            \
                                                                                                                            \
        QBMMV4_MSD_CLASS<AscendC::int4b_t, AscendC::int4b_t, float, DTYPE_Y, quantType, bTrans, weightNz> op;                        \
        op.Init(x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, y, userWS, &tilingDataIn, &tPipe);        \
        op.Process();                                                                                                                \
    } while(0)

template <int TRANS, int QUANT_TYPE, int OPTION_ATTRS, int WEIGHTNZ, int KERNEL_TEMPLATE_TYPE>
__global__ __aicore__ void quant_batch_matmul_v4(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale,
                                                 GM_ADDR x2_scale, GM_ADDR y_scale, GM_ADDR x1_offset,
                                                 GM_ADDR x2_offset, GM_ADDR y_offset, GM_ADDR x2_table, GM_ADDR y,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }

    AscendC::SetSysWorkspace(workspace);
    GM_ADDR userWS = AscendC::GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }
    REGISTER_TILING_DEFAULT(QuantBatchMatmulV4MsdTilingData);
    AscendC::TPipe tPipe;
    constexpr bool weightNz = (WEIGHTNZ == QUANT_BATCH_MATMUL_V4_IS_WEIGHT_NZ) ? true : false;
    constexpr bool bTrans = (TRANS == QUANT_BATCH_MATMUL_V4_B_TRANS || TRANS == QUANT_BATCH_MATMUL_V4_ALL_TRANS) ? true : false;
#if (defined(__CCE_AICORE__) && __CCE_AICORE__ == 220) || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3003) || (defined(__CCE_AICORE__) && __CCE_AICORE__ == 200)
#if (defined(ORIG_DTYPE_X1) && ORIG_DTYPE_X1 == DT_INT8) && (defined(ORIG_DTYPE_X2) && ORIG_DTYPE_X2 == DT_INT4)
#if defined(FORMAT_X2) && FORMAT_X2 != FORMAT_FRACTAL_NZ
    if constexpr (TRANS == QUANT_BATCH_MATMUL_V4_NOT_TRANS && QUANT_TYPE == QUANT_BATCH_MATMUL_V4_K_C &&
                  OPTION_ATTRS == QUANT_BATCH_MATMUL_V4_OPTION_ATTR_NONE &&
                  WEIGHTNZ == QUANT_BATCH_MATMUL_V4_NOT_WEIGHT_NZ &&
                  KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUL_V4_MSD_BASIS) {
        QBMM_MSD_IMPL_CLASS(QuantType::K_C);
    } else if constexpr (TRANS == QUANT_BATCH_MATMUL_V4_B_TRANS && QUANT_TYPE == QUANT_BATCH_MATMUL_V4_K_C &&
                         OPTION_ATTRS == QUANT_BATCH_MATMUL_V4_OPTION_ATTR_NONE &&
                         WEIGHTNZ == QUANT_BATCH_MATMUL_V4_NOT_WEIGHT_NZ &&
                         KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUL_V4_MSD_BASIS) {
        QBMM_MSD_IMPL_CLASS(QuantType::K_C);
    } else if constexpr (TRANS == QUANT_BATCH_MATMUL_V4_NOT_TRANS && QUANT_TYPE == QUANT_BATCH_MATMUL_V4_K_G &&
                         OPTION_ATTRS == QUANT_BATCH_MATMUL_V4_OPTION_ATTR_NONE &&
                         WEIGHTNZ == QUANT_BATCH_MATMUL_V4_NOT_WEIGHT_NZ &&
                         KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUL_V4_MSD_BASIS) {
        QBMM_MSD_IMPL_CLASS(QuantType::K_G);
    }
#else
    if constexpr (TRANS == QUANT_BATCH_MATMUL_V4_NOT_TRANS && QUANT_TYPE == QUANT_BATCH_MATMUL_V4_K_C &&
                  OPTION_ATTRS == QUANT_BATCH_MATMUL_V4_OPTION_ATTR_NONE &&
                  WEIGHTNZ == QUANT_BATCH_MATMUL_V4_IS_WEIGHT_NZ &&
                  KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUL_V4_MSD_BASIS) {
        QBMM_MSD_IMPL_CLASS(QuantType::K_C);
    } else if constexpr (TRANS == QUANT_BATCH_MATMUL_V4_B_TRANS && QUANT_TYPE == QUANT_BATCH_MATMUL_V4_K_C &&
                         OPTION_ATTRS == QUANT_BATCH_MATMUL_V4_OPTION_ATTR_NONE &&
                         WEIGHTNZ == QUANT_BATCH_MATMUL_V4_IS_WEIGHT_NZ &&
                         KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUL_V4_MSD_BASIS) {
        QBMM_MSD_IMPL_CLASS(QuantType::K_C);
    }
#endif
#elif (defined(ORIG_DTYPE_X1) && ORIG_DTYPE_X1 == DT_INT8) && (defined(ORIG_DTYPE_X2) && ORIG_DTYPE_X2 == DT_INT8)
#if !(defined(__NPU_ARCH__) && __NPU_ARCH__ == 3003)
    if constexpr (TRANS == QUANT_BATCH_MATMUL_V4_B_TRANS && QUANT_TYPE == QUANT_BATCH_MATMUL_V4_MX &&
                  OPTION_ATTRS == QUANT_BATCH_MATMUL_V4_OPTION_ATTR_NONE &&
                  WEIGHTNZ == QUANT_BATCH_MATMUL_V4_NOT_WEIGHT_NZ &&
                  KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUL_V4_PERBLOCK_BASIS) {
        GET_TILING_DATA_WITH_STRUCT(QuantBatchMatmulV4PerblockTilingData, tilingDataIn, tiling);
        AscendC::QuantBatchMatmulV4Perblock<int8_t, int8_t, float, float, float, bfloat16_t> op;
        op.Init(x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, y, userWS, &tilingDataIn,
                &tPipe);
        op.Process();
        tPipe.Destroy();
    }
#endif
#else
    if constexpr (TRANS == QUANT_BATCH_MATMUL_V4_NOT_TRANS && QUANT_TYPE == QUANT_BATCH_MATMUL_V4_MX &&
                  OPTION_ATTRS == QUANT_BATCH_MATMUL_V4_OPTION_ATTR_NONE &&
                  WEIGHTNZ == QUANT_BATCH_MATMUL_V4_NOT_WEIGHT_NZ &&
                  KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUL_V4_PERGROUP_BASIS) {
        GET_TILING_DATA_WITH_STRUCT(QuantBatchMatmulV3TilingData, tilingDataIn, tiling);
        AscendC::QuantBatchMatmulV4Pergroup<AscendC::int4b_t, AscendC::int4b_t, float, float, DTYPE_Y> op;
        op.Init(x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, y, userWS, &tilingDataIn,
                &tPipe);
        op.Process();
        tPipe.Destroy();
    }
#endif
#endif
}
