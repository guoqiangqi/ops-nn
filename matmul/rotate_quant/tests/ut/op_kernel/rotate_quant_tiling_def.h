/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef _ROTATE_QUANT_TILING_DEF_H
#define _ROTATE_QUANT_TILING_DEF_H

#include "kernel_tiling/kernel_tiling.h"
#include "rotate_quant_tiling_data.h"
#define CCE_UT_TEST

inline RotateQuantOpt::RotateQuantTilingData GetRotateQuantTilingData(uint8_t* tiling)
{
    RotateQuantOpt::RotateQuantTilingData data;
    memcpy(&data, tiling, sizeof(RotateQuantOpt::RotateQuantTilingData));
    return data;
}

#define GET_TILING_DATA(tilingData, tilingArg) \
    RotateQuantOpt::RotateQuantTilingData tilingData = GetRotateQuantTilingData(tilingArg)

#endif
