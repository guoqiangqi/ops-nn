/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/**
 * \file multilabel_margin_loss_tiling_key.h
 * \brief MultilabelMarginLoss TilingKey - dispatches kernel template by self dtype.
 *
 * Reduction mode is stored in TilingData (runtime branch) rather than tiling key,
 * because the per-row code path is identical across reductions and only the final
 * scalar/elementwise emit differs.
 */
#ifndef __MULTILABEL_MARGIN_LOSS_V2_TILING_KEY_H__
#define __MULTILABEL_MARGIN_LOSS_V2_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define MML_TPL_SCH_MODE_FP32 0
#define MML_TPL_SCH_MODE_FP16 1
#define MML_TPL_SCH_MODE_BF16 2

ASCENDC_TPL_ARGS_DECL(
    MultilabelMarginLossV2,
    ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST,
                          MML_TPL_SCH_MODE_FP32, MML_TPL_SCH_MODE_FP16, MML_TPL_SCH_MODE_BF16));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
                         MML_TPL_SCH_MODE_FP32, MML_TPL_SCH_MODE_FP16, MML_TPL_SCH_MODE_BF16)));

#endif
