/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flat_quant_tiling_def.h
 * \brief UT tiling data shim — delegates to production header + UT GET_TILING_DATA macro
 */

#ifndef FLAT_QUANT_TILING_DEFH
#define FLAT_QUANT_TILING_DEFH

#define __CCE_UT_TEST__

#include "kernel_tiling/kernel_tiling.h"
#include "../../../op_kernel/flat_quant_tiling_data.h"

#ifndef REGISTER_TILING_DEFAULT
#define REGISTER_TILING_DEFAULT(tilingStruct)
#endif

inline void InitFlatQuantTilingData(uint8_t* tiling, FlatQuantTilingData* constData)
{
    memcpy(constData, tiling, sizeof(FlatQuantTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg) \
    FlatQuantTilingData tiling_data;             \
    InitFlatQuantTilingData(tiling_arg, &tiling_data)

#endif
