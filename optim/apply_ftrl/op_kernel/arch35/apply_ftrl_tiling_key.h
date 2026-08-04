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
 * \file apply_ftrl_tiling_key.h
 * \brief
 */

#ifndef APPLY_FTRL_TILING_KEY_H
#define APPLY_FTRL_TILING_KEY_H

#define ELEMENTWISE_TPL_SCH_MODE_0 0

#include "ascendc/host_api/tiling/template_argument.h"

// RegBase single-path collapse (方案 A): the graph entry (apply_ftrl.cpp) dispatches the
// hand-written RegBase DB+3vf kernel (ApplyFtrlRegbase::Kernel), which drives its own fixed
// tile loop and does NOT consume schMode. The old atvoss-inherited schMode∈{0,1} key space
// produced two bit-identical instances (apply_ftrl<0>/apply_ftrl<1>) — redundant binary +
// misleading semantics. The schMode dimension is kept (bitWidth=1) but its DECL/SEL value
// list is collapsed to the single value SCH_MODE_0, so the key space has exactly ONE key
// (index 0 → tilingKey 0). Host (apply_ftrl_tiling.cpp) forces GET_TPL_TILING_KEY(0)
// accordingly. Do not re-add SCH_MODE_1 unless a second real schedule path is introduced.
ASCENDC_TPL_ARGS_DECL(ApplyFtrl, ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, ELEMENTWISE_TPL_SCH_MODE_0));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, ELEMENTWISE_TPL_SCH_MODE_0)));

#endif // APPLY_FTRL_TILING_KEY_H
