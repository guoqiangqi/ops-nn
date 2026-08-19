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
 * \file lp_norm_v2_tiling_key.h
 * \brief lp_norm_v2 tiling key
 */

#ifndef LP_NORM_V2_TILING_KEY_H_
#define LP_NORM_V2_TILING_KEY_H_

#define LP_NORM_V2_BIT_WIDTH 4

#include "atvoss/reduce/reduce_tiling_key_decl.h"
#include "atvoss/reduce/reduce_tiling_key_decl_batch_invariant.h"

ASCENDC_TPL_ARGS_DECL(LpNormV2, REDUCE_TPL_KEY_DECL_BATCH_INVARIANT(),
                      ASCENDC_TPL_UINT_DECL(TemplateNum, LP_NORM_V2_BIT_WIDTH, ASCENDC_TPL_UI_RANGE, 1, 0, 6));

#define LP_NORM_V2_TPL_KEY_SEL_EMPTY_NORM()                                                                \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),             \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C0), ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, 0), \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, 0),                                         \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_LIST, 0)

#define LP_NORM_V2_TPL_KEY_SEL_A_NORM()                                                                       \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),                \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C0), ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, C100), \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R0),                                         \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_LIST, C0)

#define LP_NORM_V2_TPL_KEY_SEL_AR_NORMAL_NORM()                                                                     \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),                      \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C0), ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, AR_PATTERN), \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R0),                                               \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_RANGE, 1, C0, C1)

#define LP_NORM_V2_TPL_KEY_SEL_AR_GROUP_NORM()                                                                      \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),                   \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C0), ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, AR_PATTERN), \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R2),                                               \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_LIST, C0)

#define LP_NORM_V2_TPL_KEY_SEL_ARA_NORMAL_NORM()                                                                     \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),                       \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C0), ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, ARA_PATTERN), \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R0, A2R0),                                          \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_RANGE, 1, C0, C1)

#define LP_NORM_V2_TPL_KEY_SEL_ARA_GROUP_NORM()                                                                      \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),                    \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C0), ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, ARA_PATTERN), \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R2, A2R3),                                          \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_LIST, C0)

#define LP_NORM_V2_TPL_KEY_SEL_ARAR_NORMAL_NORM()                                                                     \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),                        \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C0), ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, ARAR_PATTERN), \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R0, A2R0),                                           \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_RANGE, 1, C0, C2)

#define LP_NORM_V2_TPL_KEY_SEL_ARAR_GROUP_NORM()                                                                      \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),                     \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C0), ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, ARAR_PATTERN), \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R2, A1R3, A2R3, A2R4),                               \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_LIST, C0)

#define LP_NORM_V2_TPL_KEY_SEL_ARARARAR_NORMAL_NORM()                                          \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1), \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C0),                                              \
        ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, ARARARAR_PATTERN),                \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R0, A2R0, A3R0, A4R0),        \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_RANGE, 1, C0, C4)

#define LP_NORM_V2_TPL_KEY_SEL_ARARARAR_GROUP_NORM()                                                                 \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),                    \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C0),                                                                    \
        ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, ARARARAR_PATTERN),                                      \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R2, A1R3, A1R4, A1R5, A2R3, A2R4, A2R5, A2R6, A3R4, \
                             A3R5, A3R6, A3R7, A4R5, A4R6, A4R7, A4R8),                                              \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_LIST, C0)

#define LP_NORM_V2_TPL_KEY_SEL_ARARARARA_NORMAL_NORM()                                         \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1), \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C0),                                              \
        ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, ARARARARA_PATTERN),               \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R0, A2R0, A3R0, A4R0, A5R0),  \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_RANGE, 1, C0, C4)

#define LP_NORM_V2_TPL_KEY_SEL_ARARARARA_GROUP_NORM()                                                                \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),                    \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C0),                                                                    \
        ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, ARARARARA_PATTERN),                                     \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R2, A1R3, A1R4, A1R5, A2R3, A2R4, A2R5, A2R6, A3R4, \
                             A3R5, A3R6, A3R7, A4R5, A4R6, A4R7, A4R8, A5R6, A5R7, A5R8, A5R9),                      \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_LIST, C0)
#define LP_NORM_V2_TPL_KEY_SEL_EMPTY_DET()                                                                 \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),             \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C1), ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, 0), \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, 0),                                         \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_LIST, 0)

#define LP_NORM_V2_TPL_KEY_SEL_A_DET()                                                                        \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),                \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C1), ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, C100), \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R0),                                         \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_LIST, C0)

#define LP_NORM_V2_TPL_KEY_SEL_AR_NORMAL_DET()                                                                      \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),                      \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C1), ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, AR_PATTERN), \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R0),                                               \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_RANGE, 1, C0, C1)

#define LP_NORM_V2_TPL_KEY_SEL_AR_GROUP_DET()                                                                       \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),                   \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C1), ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, AR_PATTERN), \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R2),                                               \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_LIST, C0)

#define LP_NORM_V2_TPL_KEY_SEL_ARA_NORMAL_DET()                                                                      \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),                       \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C1), ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, ARA_PATTERN), \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R0, A2R0),                                          \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_RANGE, 1, C0, C1)

#define LP_NORM_V2_TPL_KEY_SEL_ARA_GROUP_DET()                                                                       \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),                    \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C1), ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, ARA_PATTERN), \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R2, A2R3),                                          \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_LIST, C0)

#define LP_NORM_V2_TPL_KEY_SEL_ARAR_NORMAL_DET()                                                                      \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),                        \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C1), ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, ARAR_PATTERN), \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R0, A2R0),                                           \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_RANGE, 1, C0, C2)

#define LP_NORM_V2_TPL_KEY_SEL_ARAR_GROUP_DET()                                                                       \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),                     \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C1), ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, ARAR_PATTERN), \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R2, A1R3, A2R3, A2R4),                               \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_LIST, C0)

#define LP_NORM_V2_TPL_KEY_SEL_ARARARAR_NORMAL_DET()                                           \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1), \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C1),                                              \
        ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, ARARARAR_PATTERN),                \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R0, A2R0, A3R0, A4R0),        \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_RANGE, 1, C0, C4)

#define LP_NORM_V2_TPL_KEY_SEL_ARARARAR_GROUP_DET()                                                                  \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),                    \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C1),                                                                    \
        ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, ARARARAR_PATTERN),                                      \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R2, A1R3, A1R4, A1R5, A2R3, A2R4, A2R5, A2R6, A3R4, \
                             A3R5, A3R6, A3R7, A4R5, A4R6, A4R7, A4R8),                                              \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_LIST, C0)

#define LP_NORM_V2_TPL_KEY_SEL_ARARARARA_NORMAL_DET()                                          \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1), \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C1),                                              \
        ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, ARARARARA_PATTERN),               \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R0, A2R0, A3R0, A4R0, A5R0),  \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_RANGE, 1, C0, C4)

#define LP_NORM_V2_TPL_KEY_SEL_ARARARARA_GROUP_DET()                                                                 \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1),                    \
        ASCENDC_TPL_BOOL_SEL(BatchInvariant, C1),                                                                    \
        ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, ARARARARA_PATTERN),                                     \
        ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R2, A1R3, A1R4, A1R5, A2R3, A2R4, A2R5, A2R6, A3R4, \
                             A3R5, A3R6, A3R7, A4R5, A4R6, A4R7, A4R8, A5R6, A5R7, A5R8, A5R9),                      \
        ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_LIST, C0)

ASCENDC_TPL_SEL(
    // Empty
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_EMPTY_NORM(), ASCENDC_TPL_DETERMINISTIC_SEL(0),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_EMPTY_DET(), ASCENDC_TPL_DETERMINISTIC_SEL(1),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    // A
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_A_NORM(), ASCENDC_TPL_DETERMINISTIC_SEL(0),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_A_DET(), ASCENDC_TPL_DETERMINISTIC_SEL(1),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    // AR
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_AR_NORMAL_NORM(), ASCENDC_TPL_DETERMINISTIC_SEL(0),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_AR_NORMAL_DET(), ASCENDC_TPL_DETERMINISTIC_SEL(1),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_AR_GROUP_NORM(), ASCENDC_TPL_DETERMINISTIC_SEL(0),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_AR_GROUP_DET(), ASCENDC_TPL_DETERMINISTIC_SEL(1),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    // ARA
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_ARA_NORMAL_NORM(), ASCENDC_TPL_DETERMINISTIC_SEL(0),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_ARA_NORMAL_DET(), ASCENDC_TPL_DETERMINISTIC_SEL(1),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_ARA_GROUP_NORM(), ASCENDC_TPL_DETERMINISTIC_SEL(0),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_ARA_GROUP_DET(), ASCENDC_TPL_DETERMINISTIC_SEL(1),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    // ARAR
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_ARAR_NORMAL_NORM(), ASCENDC_TPL_DETERMINISTIC_SEL(0),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_ARAR_NORMAL_DET(), ASCENDC_TPL_DETERMINISTIC_SEL(1),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_ARAR_GROUP_NORM(), ASCENDC_TPL_DETERMINISTIC_SEL(0),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_ARAR_GROUP_DET(), ASCENDC_TPL_DETERMINISTIC_SEL(1),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    // ARARARAR
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_ARARARAR_NORMAL_NORM(), ASCENDC_TPL_DETERMINISTIC_SEL(0),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_ARARARAR_NORMAL_DET(), ASCENDC_TPL_DETERMINISTIC_SEL(1),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_ARARARAR_GROUP_NORM(), ASCENDC_TPL_DETERMINISTIC_SEL(0),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_ARARARAR_GROUP_DET(), ASCENDC_TPL_DETERMINISTIC_SEL(1),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    // ARARARARA
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_ARARARARA_NORMAL_NORM(), ASCENDC_TPL_DETERMINISTIC_SEL(0),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_ARARARARA_NORMAL_DET(), ASCENDC_TPL_DETERMINISTIC_SEL(1),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_ARARARARA_GROUP_NORM(), ASCENDC_TPL_DETERMINISTIC_SEL(0),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)),
    ASCENDC_TPL_ARGS_SEL(LP_NORM_V2_TPL_KEY_SEL_ARARARARA_GROUP_DET(), ASCENDC_TPL_DETERMINISTIC_SEL(1),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6)));

#endif
