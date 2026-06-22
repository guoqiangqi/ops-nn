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
 * \file embedding_dense_grad_tiling_key.h
 * \brief EmbeddingDenseGrad 模板 tiling key：0=默认路径，1=scale_grad_by_freq，2=近唯一索引路径
 */

#ifndef __EMBEDDING_DENSE_GRAD_TILING_KEY_H__
#define __EMBEDDING_DENSE_GRAD_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define EDG_SCH_MODE_DEFAULT 0
#define EDG_SCH_MODE_SCALE 1
#define EDG_SCH_MODE_UNIQUE 2

ASCENDC_TPL_ARGS_DECL(
    EmbeddingDenseGrad,
    ASCENDC_TPL_UINT_DECL(
        schMode, 2, ASCENDC_TPL_UI_LIST, EDG_SCH_MODE_DEFAULT, EDG_SCH_MODE_SCALE, EDG_SCH_MODE_UNIQUE));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, EDG_SCH_MODE_DEFAULT, EDG_SCH_MODE_SCALE, EDG_SCH_MODE_UNIQUE)));

#endif // __EMBEDDING_DENSE_GRAD_TILING_KEY_H__
