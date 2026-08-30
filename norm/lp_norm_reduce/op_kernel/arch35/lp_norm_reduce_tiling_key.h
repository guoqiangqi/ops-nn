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
 * \file lp_norm_reduce_tiling_key.h
 * \brief lp_norm_reduce tiling key
 */

#ifndef LP_NORM_REDUCE_TILING_KEY_H_
#define LP_NORM_REDUCE_TILING_KEY_H_

#include "atvoss/reduce/reduce_tiling_key_decl.h"
#include "atvoss/reduce/reduce_tiling_key_decl_batch_invariant.h"

#define LP_NORM_REDUCE_BIT_WIDTH 4
#define LP_NORM_REDUCE_TEMPLATE_MIN 0
#define LP_NORM_REDUCE_TEMPLATE_MAX 6

ASCENDC_TPL_ARGS_DECL(LpNormReduce, REDUCE_TPL_KEY_DECL_BATCH_INVARIANT(),
                      ASCENDC_TPL_UINT_DECL(TemplateNum, LP_NORM_REDUCE_BIT_WIDTH, ASCENDC_TPL_UI_RANGE, 1,
                                            LP_NORM_REDUCE_TEMPLATE_MIN, LP_NORM_REDUCE_TEMPLATE_MAX));

ASCENDC_TPL_SEL(
    // Empty
    ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_EMPTY_BATCH_INVARIANT(),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, LP_NORM_REDUCE_TEMPLATE_MIN,
                                              LP_NORM_REDUCE_TEMPLATE_MAX)),
    // A
    ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_A_BATCH_INVARIANT(),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, LP_NORM_REDUCE_TEMPLATE_MIN,
                                              LP_NORM_REDUCE_TEMPLATE_MAX)),
    // AR
    ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_AR_NORMAL_BATCH_INVARIANT(),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, LP_NORM_REDUCE_TEMPLATE_MIN,
                                              LP_NORM_REDUCE_TEMPLATE_MAX)),
    ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_AR_GROUP_BATCH_INVARIANT(),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, LP_NORM_REDUCE_TEMPLATE_MIN,
                                              LP_NORM_REDUCE_TEMPLATE_MAX)),
    // ARA
    ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_ARA_NORMAL_BATCH_INVARIANT(),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, LP_NORM_REDUCE_TEMPLATE_MIN,
                                              LP_NORM_REDUCE_TEMPLATE_MAX)),
    ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_ARA_GROUP_BATCH_INVARIANT(),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, LP_NORM_REDUCE_TEMPLATE_MIN,
                                              LP_NORM_REDUCE_TEMPLATE_MAX)),
    // ARAR
    ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_ARAR_NORMAL_BATCH_INVARIANT(),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, LP_NORM_REDUCE_TEMPLATE_MIN,
                                              LP_NORM_REDUCE_TEMPLATE_MAX)),
    ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_ARAR_GROUP_BATCH_INVARIANT(),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, LP_NORM_REDUCE_TEMPLATE_MIN,
                                              LP_NORM_REDUCE_TEMPLATE_MAX)),
    // ARARARAR
    ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_ARARARAR_NORMAL_BATCH_INVARIANT(),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, LP_NORM_REDUCE_TEMPLATE_MIN,
                                              LP_NORM_REDUCE_TEMPLATE_MAX)),
    ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_ARARARAR_GROUP_BATCH_INVARIANT(),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, LP_NORM_REDUCE_TEMPLATE_MIN,
                                              LP_NORM_REDUCE_TEMPLATE_MAX)),
    // ARARARARA
    ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_ARARARARA_NORMAL_BATCH_INVARIANT(),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, LP_NORM_REDUCE_TEMPLATE_MIN,
                                              LP_NORM_REDUCE_TEMPLATE_MAX)),
    ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_ARARARARA_GROUP_BATCH_INVARIANT(),
                         ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, LP_NORM_REDUCE_TEMPLATE_MIN,
                                              LP_NORM_REDUCE_TEMPLATE_MAX)));

#endif // LP_NORM_REDUCE_TILING_KEY_H_
