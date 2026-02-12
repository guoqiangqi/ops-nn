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
#include "arch35/inplace_index_fill_simd.h"
#include "arch35/inplace_index_fill_struct.h"

using namespace AscendC;
using namespace InplaceIndexFill;

#define SIMD_TILING_KEY 1000
#define SIMT_TILING_KEY_INT32 10001
#define SIMT_TILING_KEY_INT64 10002

<<<<<<< HEAD
using namespace AscendC;
using namespace InplaceIndexFill;

=======
>>>>>>> dev/master
extern "C" __global__ __aicore__ void inplace_index_fill(
    GM_ADDR x, GM_ADDR indices, GM_ADDR value, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::TPipe pipe;
    REGISTER_TILING_DEFAULT(InplaceIndexFillSimtTilingData);
    if (TILING_KEY_IS(SIMD_TILING_KEY)) {
        REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 1000", InplaceIndexFillSimdTilingData);
        GET_TILING_DATA_WITH_STRUCT(InplaceIndexFillSimdTilingData, tilingData, tiling);
        InplaceIndexFillSimd<DTYPE_X, DTYPE_INDICES> op(tilingData, pipe);
        op.Init(x, indices, value, workspace);
        op.Process();
    } else if (TILING_KEY_IS(SIMT_TILING_KEY_INT32)) {
<<<<<<< HEAD
        GET_TILING_DATA_WITH_STRUCT(InplaceIndexFillSimtTilingData, tilingDataIn, tiling);
        InplaceIndexFIllSimtImpl<DTYPE_X, DTYPE_INDICES, uint32_t> inplaceIndexfillOp;
        inplaceIndexfillOp.Init(x, indices, value, &tilingDataIn);
        inplaceIndexfillOp.Process();
    } else if (TILING_KEY_IS(SIMT_TILING_KEY_INT64)) {
        GET_TILING_DATA_WITH_STRUCT(InplaceIndexFillSimtTilingData, tilingDataIn, tiling);
        InplaceIndexFIllSimtImpl<DTYPE_X, DTYPE_INDICES, uint64_t> inplaceIndexfillOp;
        inplaceIndexfillOp.Init(x, indices, value, &tilingDataIn);
        inplaceIndexfillOp.Process();
=======
        GET_TILING_DATA_WITH_STRUCT(InplaceIndexFillSimtTilingData, tilingData, tiling);
        InplaceIndexFillSimt::InplaceIndexFillSimtImpl<DTYPE_X, DTYPE_INDICES, uint32_t> op;
        op.Init(x, indices, value);
        op.Process();
    } else if (TILING_KEY_IS(SIMT_TILING_KEY_INT64)) {
        GET_TILING_DATA_WITH_STRUCT(InplaceIndexFillSimtTilingData, tilingData, tiling);
        InplaceIndexFillSimt::InplaceIndexFillSimtImpl<DTYPE_X, DTYPE_INDICES, uint64_t> op;
        op.Init(x, indices, value);
        op.Process();
>>>>>>> dev/master
    }
}
