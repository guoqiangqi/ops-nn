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
    /* Parens INSIDE the macro: the shared call site is the paren-less
     * `if MSD_DO_PREPROCESS {` (CANN idiom, required by ASCEND_IS_AIV's
     * `constexpr(...)` device form). `(true)` expands to `if (true) {`,
     * ASCEND_IS_AIV expands to `if constexpr(...) {` — both valid. */
    #define MSD_DO_PREPROCESS (true)
    /* 310P: convert ND int4 x2 into I4ZN workspace in-kernel (A2/A3 keep
     * host-side arrangement; NZ-format x2 on 310P keeps its own path). */
    #define MSD_DO_W4TRANS(WeightNz) (!(WeightNz))
    /* 310P K_G: decode the trans_quant_param u64 scale into fp32 workspace
     * once per kernel (the manual fp32 dequant path reads it per group).
     * K_C does NOT decode — it applies the raw u64 scale via VDEQ16
     * (A8W8/PpMatmul discipline, in-kernel x2ScaleGlobal_ load). */
    #define MSD_DO_SCALE_DECODE(Qt) ((Qt) == QuantType::K_G)
#else
    #define MSD_DO_PREPROCESS ASCEND_IS_AIV
    #define MSD_DO_W4TRANS(WeightNz) (false && (WeightNz))
    #define MSD_DO_SCALE_DECODE(Qt) (false)
#endif

/* 310P-only pre-process blocks of QBMM_MSD_IMPL_CLASS. They MUST live in
 * per-arch sub-macros: the shared macro is also compiled for A2/A3
 * (__CCE_AICORE__ 220 / __NPU_ARCH__ 3003), where W4TransPre/ScaleDecodePre
 * are not declared (w4trans.h / v200.h are 310P-only includes). A plain
 * `if (false) { ... }` still requires those names to resolve and broke the
 * 910B A8W4 kernel build; the empty expansion below keeps non-310P
 * translation units free of 310P-only symbols. SCALE_DECODE takes the quant
 * type as a parameter -- a literal `quantType` inside a sub-macro body would
 * never be substituted by the caller's macro argument (unknown identifier
 * at the expansion site). On 310P the statements are identical to the
 * previous inline form. */
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
    #define QBMM_MSD_W4TRANS_BLOCK                                                                                                    \
        if (MSD_DO_W4TRANS(weightNz)) {                                                                                               \
            /* I4ZN region byte offset: right after the parallNum*coreNum*baseM*baseN half mmOut slots                                 \
             * (matches the tiling workspaceSize computation). */                                                                      \
            uint64_t znOff = static_cast<uint64_t>(tilingDataIn.parallNum) *                                                          \
                             tilingDataIn.coreNum * tilingDataIn.matmulTiling.baseM *                                                  \
                             tilingDataIn.matmulTiling.baseN * sizeof(int16_t);                                                        \
            QuantBatchMatmulV4W4TransPre w4Pre;                                                                                       \
            w4Pre.Init(x2, userWS, znOff, &tilingDataIn, &tPipe);                                                                     \
            w4Pre.Process();                                                                                                          \
        }
    #define QBMM_MSD_SCALE_DECODE_BLOCK(Qt)                                                                                           \
        if (MSD_DO_SCALE_DECODE(Qt)) {                                                                                                \
            /* 310P K_G: decode the trans_quant_param u64 scale (fp32 in the low                                                       \
             * word) into a PER-CORE fp32 workspace region after the zn copies                                                         \
             * (writer==reader; see ScaleDecodePre for the §8.3 rationale). */                                                         \
            uint64_t znOff = static_cast<uint64_t>(tilingDataIn.parallNum) *                                                          \
                             tilingDataIn.coreNum * tilingDataIn.matmulTiling.baseM *                                                  \
                             tilingDataIn.matmulTiling.baseN * sizeof(int16_t);                                                        \
            uint64_t znBytes = static_cast<uint64_t>(tilingDataIn.kSize) * tilingDataIn.nSize / 2;                                     \
            QuantBatchMatmulV4ScaleDecodePre sPre;                                                                                    \
            sPre.Init(x2_scale, userWS, znOff + tilingDataIn.coreNum * znBytes, &tilingDataIn);                                        \
            sPre.Process();                                                                                                           \
        }
#else
    #define QBMM_MSD_W4TRANS_BLOCK
    #define QBMM_MSD_SCALE_DECODE_BLOCK(Qt)
#endif

#define QBMM_MSD_IMPL_CLASS(quantType, ...)                                                                                          \
    do {                                                                                                                             \
        GET_TILING_DATA_WITH_STRUCT(QuantBatchMatmulV4MsdTilingData, tilingDataIn, tiling);                                          \
        /* Paren-less `if` on purpose: on A2/A3 MSD_DO_PREPROCESS expands to                                                          \
         * ASCEND_IS_AIV, which the CANN sys_macros define as                                                                         \
         * `constexpr(g_coreType == AIV)` in device builds -- valid only as                                                          \
         * `if ASCEND_IS_AIV` (== `if constexpr(...)`), NOT inside if-parens.                                                        \
         * The parenthesized form used since 1eef825d0 was a syntax error on                                                         \
         * every A2/A3 device compile of this file. */                                                                               \
        if MSD_DO_PREPROCESS {                                                                                                       \
            QuantBatchMatmulV4MsdPre opPre;                                                                                          \
            opPre.Init(x1, x1, userWS, &tilingDataIn, &tPipe);                                                                       \
            opPre.Process();                                                                                                         \
            QBMM_MSD_W4TRANS_BLOCK                                                                                                   \
            QBMM_MSD_SCALE_DECODE_BLOCK(quantType)                                                                                   \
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
    constexpr bool bTrans = (TRANS == QUANT_BATCH_MATMUL_V4_B_TRANS || TRANS == QUANT_BATCH_MATMUL_V4_ALL_TRANS) ?
                                true :
                                false;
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
