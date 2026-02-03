/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file inplace_index_fill_apt.cpp
 * \brief
 */

#include "arch35/inplace_index_fill_simt.h"
#include "arch35/inplace_index_fill_struct.h"

#define SIMT_TILING_KEY_INT32 10001
#define SIMT_TILING_KEY_INT64 10002

using namespace InplaceIndexFill;

extern "C" __global__ __aicore__ void iplace_index_fill(
    GM_ADDR x, GM_ADDR indices, GM_ADDR value, GM_ADDR workspace, GM_ADDR tiling)
{
    if (TILING_KEY_IS(SIMT_TILING_KEY_INT32)) {
        GET_TILING_DATA_WITH_STRUCT(InplaceIndexFillSimtTilingData, tilingDataIn, tiling);
        InplaceIndexFill<uint32_t, DTYPE_INDICES> inplaceIndexfillOp;
        inplaceIndexfillOp.Init(x, indices, value, &tilingDataIn);
        inplaceIndexfillOp.Process();
    } else if (TILING_KEY_IS(SIMT_TILING_KEY_INT64)) {
        GET_TILING_DATA_WITH_STRUCT(InplaceIndexFillSimtTilingData, tilingDataIn, tiling);
        InplaceIndexFill<uint64_t, DTYPE_INDICES> inplaceIndexfillOp;
        inplaceIndexfillOp.Init(x, indices, value, &tilingDataIn);
        inplaceIndexfillOp.Process();
    }
}

GM_ADDR x, GM_ADDR indices, GM_ADDR value
