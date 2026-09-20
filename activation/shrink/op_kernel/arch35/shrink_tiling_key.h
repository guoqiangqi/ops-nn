/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * @file shrink_tiling_key.h
 * @brief Shrink Tiling template parameter definition
 *
 * dtype is driven by the def file DataType list: the build system injects the
 * DTYPE_INPUT_X macro per-dtype binary, so the TilingKey only encodes an integer
 * buffer-mode axis (no ASCENDC_TPL_DATATYPE_DECL).
 *
 * Template parameters:
 *   - bufferMode: buffer mode (0=single, 1=double)
 */
#ifndef __SHRINK_TILING_KEY_H__
#define __SHRINK_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define SHRINK_TPL_BUFFER_MODE_SINGLE 0
#define SHRINK_TPL_BUFFER_MODE_DOUBLE 1

ASCENDC_TPL_ARGS_DECL(Shrink,
                      ASCENDC_TPL_UINT_DECL(bufferMode, 8, ASCENDC_TPL_UI_LIST, SHRINK_TPL_BUFFER_MODE_SINGLE,
                                            SHRINK_TPL_BUFFER_MODE_DOUBLE), );

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(bufferMode, ASCENDC_TPL_UI_LIST,
                                                          SHRINK_TPL_BUFFER_MODE_SINGLE,
                                                          SHRINK_TPL_BUFFER_MODE_DOUBLE)), );

#endif // __SHRINK_TILING_KEY_H__
