/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file masked_scatter.cpp
 * \brief MaskedScatter AscendC kernel entry points
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "masked_scatter.h"
#include "masked_scatter_tiling_data.h"

using namespace NsMaskedScatter;

template <uint32_t schMode>
__global__ __aicore__ void masked_scatter(
    GM_ADDR x, GM_ADDR mask, GM_ADDR updates,
    GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MaskedScatterTilingData);
    GET_TILING_DATA_WITH_STRUCT(MaskedScatterTilingData, tilingData, tiling);
    MaskedScatterOp<DTYPE_X> op;
    op.Init(x, mask, updates, y, &tilingData);
    op.Process();
}
