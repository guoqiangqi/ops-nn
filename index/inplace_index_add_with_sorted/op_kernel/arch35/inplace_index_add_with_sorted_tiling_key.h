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
 * \file inplace_index_add_with_sorted_tiling_key.h
 * \brief InplaceIndexAddWithSorted TilingKey 声明。
 *
 * dtype 由底层编译链路按 def 输入名 var 注入 DTYPE_VAR，不放入 tiling key。
 * 默认模式使用 LoadBalance，FP32 模式按输出组分块。
 *
 * ✅ 使用 ASCENDC_TPL_ARGS_DECL 模板编程方式
 * ❌ 禁止使用废弃的 TILING_KEY_IS 宏
 */

#ifndef INPLACE_INDEX_ADD_WITH_SORTED_ARCH35_TILING_KEY_H_
#define INPLACE_INDEX_ADD_WITH_SORTED_ARCH35_TILING_KEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

#define SORTED_SCH_MODE_DEFAULT 0
#define SORTED_SCH_MODE_FP32 4
#define SORTED_FP32_MAX_GROUPS_PER_TILE 4

ASCENDC_TPL_ARGS_DECL(InplaceIndexAddWithSorted,
                      ASCENDC_TPL_UINT_DECL(MODE, 3, ASCENDC_TPL_UI_LIST, SORTED_SCH_MODE_DEFAULT,
                                           SORTED_SCH_MODE_FP32));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(
    MODE, ASCENDC_TPL_UI_LIST, SORTED_SCH_MODE_DEFAULT, SORTED_SCH_MODE_FP32)));

#endif
