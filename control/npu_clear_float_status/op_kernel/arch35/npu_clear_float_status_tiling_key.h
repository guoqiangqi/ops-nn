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
 * \file npu_clear_float_status_tiling_key.h
 * \brief Tiling key declare for npu_clear_float_status
 *
 * MDE 文档"TilingKey"章节: 不使用 TilingKey 区分场景（单 dtype 单场景）。
 * dtype 由 DTYPE_ 宏自动实例化（DTYPE_ADDR / DTYPE_DATA 均为 float32）。
 * 仅定义一个 SCH_MODE_DEFAULT 用于模板参数声明。
 */

#ifndef __NPU_CLEAR_FLOAT_STATUS_TILING_KEY_H__
#define __NPU_CLEAR_FLOAT_STATUS_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define NPU_CLEAR_FLOAT_STATUS_SCH_MODE_DEFAULT 0

ASCENDC_TPL_ARGS_DECL(
    NPUClearFloatStatus,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, NPU_CLEAR_FLOAT_STATUS_SCH_MODE_DEFAULT));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, NPU_CLEAR_FLOAT_STATUS_SCH_MODE_DEFAULT)));

#endif
