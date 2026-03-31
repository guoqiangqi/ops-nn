/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 /**
 * 我们正常的版权申明，下面是我们的备注
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */ 

/*!
 * \file hard_sigmoid_tiling_key.h
 * \brief tiling key definition
 */

#ifndef _HARD_SIGMOID_TILING_KEY_H_
#define _HARD_SIGMOID_TILING_KEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

#define ELEMENTWISE_TPL_SCH_MODE_0 0
#define ELEMENTWISE_TPL_SCH_MODE_1 1

ASCENDC_TPL_ARGS_DECL(
    HardSigmoid,
    ASCENDC_TPL_UINT_DECL(schMode, 1,
        ASCENDC_TPL_UI_LIST,
        ELEMENTWISE_TPL_SCH_MODE_0,
        ELEMENTWISE_TPL_SCH_MODE_1),
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(schMode,
            ASCENDC_TPL_UI_LIST,
            ELEMENTWISE_TPL_SCH_MODE_0,
            ELEMENTWISE_TPL_SCH_MODE_1)),
);

#endif
