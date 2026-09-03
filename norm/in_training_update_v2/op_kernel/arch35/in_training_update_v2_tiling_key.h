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
 * \file in_training_update_v2_tiling_key.h
 * \brief TilingKey 模板声明：仅编码两组成对 optional，恰好 4 个 OPTIONAL_MODE（DC-02）。
 *        schMode / copyMode / dtype / format / rank 均为运行时数据，不产生新模板。
 *        迭代一仅实现 OPTIONAL_MODE=0 的完整计算链；1/2/3 由 Host Tiling 显式拦截，
 *        迭代二在同一组 TilingKey 下补齐实现（不新增模板）。
 */
#ifndef __IN_TRAINING_UPDATE_V2_TILING_KEY_H__
#define __IN_TRAINING_UPDATE_V2_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define IN_TRAINING_UPDATE_V2_OPTIONAL_MODE_0 0
#define IN_TRAINING_UPDATE_V2_OPTIONAL_MODE_1 1
#define IN_TRAINING_UPDATE_V2_OPTIONAL_MODE_2 2
#define IN_TRAINING_UPDATE_V2_OPTIONAL_MODE_3 3

ASCENDC_TPL_ARGS_DECL(INTrainingUpdateV2, ASCENDC_TPL_UINT_DECL(OPTIONAL_MODE, 8, ASCENDC_TPL_UI_LIST,
                                                                IN_TRAINING_UPDATE_V2_OPTIONAL_MODE_0,
                                                                IN_TRAINING_UPDATE_V2_OPTIONAL_MODE_1,
                                                                IN_TRAINING_UPDATE_V2_OPTIONAL_MODE_2,
                                                                IN_TRAINING_UPDATE_V2_OPTIONAL_MODE_3));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(OPTIONAL_MODE, ASCENDC_TPL_UI_LIST,
                                                          IN_TRAINING_UPDATE_V2_OPTIONAL_MODE_0)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(OPTIONAL_MODE, ASCENDC_TPL_UI_LIST,
                                                          IN_TRAINING_UPDATE_V2_OPTIONAL_MODE_1)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(OPTIONAL_MODE, ASCENDC_TPL_UI_LIST,
                                                          IN_TRAINING_UPDATE_V2_OPTIONAL_MODE_2)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(OPTIONAL_MODE, ASCENDC_TPL_UI_LIST,
                                                          IN_TRAINING_UPDATE_V2_OPTIONAL_MODE_3)));

#endif // __IN_TRAINING_UPDATE_V2_TILING_KEY_H__
