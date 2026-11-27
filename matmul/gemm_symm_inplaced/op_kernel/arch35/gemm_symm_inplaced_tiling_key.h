/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file gemm_symm_inplaced_tiling_key.h
 * \brief GemmSymmInplaced kernel template argument table. GemmSymmInplaced has a single
 * kernel path (Blaze triangle-fetch symm, MIX 1 AIC : 2 AIV) and no layout
 * variants (a and b are always row-major ND; the triangle orientation is a
 * runtime tiling-data field), so the table carries the kernel type selector
 * and the tiling struct binding only.
 */

#pragma once

#include "ascendc/host_api/tiling/template_argument.h"
#include "gemm_symm_inplaced_tiling_data.h"

#define SYMM_KERNEL_BASIC 0

// 模板参数
ASCENDC_TPL_ARGS_DECL(GemmSymmInplaced, // 算子OpType
                      ASCENDC_TPL_UINT_DECL(KERNEL_TYPE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, SYMM_KERNEL_BASIC));

// 模板参数组合
// 用于调用GET_TPL_TILING_KEY获取TilingKey时，接口内部校验TilingKey是否合法
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(KERNEL_TYPE, ASCENDC_TPL_UI_LIST, SYMM_KERNEL_BASIC),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(GemmSymmInplacedTilingData)));
