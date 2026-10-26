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
#include "atvoss/reduce/reduce_tiling_key_decl_deterministic.h"

ASCENDC_TPL_ARGS_DECL(LpNormV2, REDUCE_TPL_KEY_DECL_BATCH_INVARIANT(),
                      ASCENDC_TPL_UINT_DECL(TemplateNum, LP_NORM_V2_BIT_WIDTH, ASCENDC_TPL_UI_RANGE, 1, 0, 6));

// Keep the algorithm range and deterministic-level grouping common to all Reduce modes.
#define LPNORM_INSTANCE(selector, batch, ...) \
    ASCENDC_TPL_ARGS_SEL(selector(batch, __VA_ARGS__), ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 6))

#define LPNORM_LEVEL_GROUPS(selector) \
    LPNORM_INSTANCE(selector, C0, 0), LPNORM_INSTANCE(selector, C0, 1, 2), LPNORM_INSTANCE(selector, C1, 3)

ASCENDC_TPL_SEL(
    // Empty
    LPNORM_LEVEL_GROUPS(REDUCE_TPL_KEY_SEL_EMPTY_DETERMINISTIC),
    // A
    LPNORM_LEVEL_GROUPS(REDUCE_TPL_KEY_SEL_A_DETERMINISTIC),
    // AR
    LPNORM_LEVEL_GROUPS(REDUCE_TPL_KEY_SEL_AR_NORMAL_DETERMINISTIC),
    LPNORM_LEVEL_GROUPS(REDUCE_TPL_KEY_SEL_AR_GROUP_DETERMINISTIC),
    // ARA
    LPNORM_LEVEL_GROUPS(REDUCE_TPL_KEY_SEL_ARA_NORMAL_DETERMINISTIC),
    LPNORM_LEVEL_GROUPS(REDUCE_TPL_KEY_SEL_ARA_GROUP_DETERMINISTIC),
    // ARAR
    LPNORM_LEVEL_GROUPS(REDUCE_TPL_KEY_SEL_ARAR_NORMAL_DETERMINISTIC),
    LPNORM_LEVEL_GROUPS(REDUCE_TPL_KEY_SEL_ARAR_GROUP_DETERMINISTIC),
    // ARARARAR
    LPNORM_LEVEL_GROUPS(REDUCE_TPL_KEY_SEL_ARARARAR_NORMAL_DETERMINISTIC),
    LPNORM_LEVEL_GROUPS(REDUCE_TPL_KEY_SEL_ARARARAR_GROUP_DETERMINISTIC),
    // ARARARARA
    LPNORM_LEVEL_GROUPS(REDUCE_TPL_KEY_SEL_ARARARARA_NORMAL_DETERMINISTIC),
    LPNORM_LEVEL_GROUPS(REDUCE_TPL_KEY_SEL_ARARARARA_GROUP_DETERMINISTIC));

#undef LPNORM_LEVEL_GROUPS
#undef LPNORM_INSTANCE

#endif
