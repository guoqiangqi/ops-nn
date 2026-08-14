/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
/*!
 * \file nonzero.cpp
 * \brief NonZero kernel entry — dtype decided by compile-time DTYPE_X (fp32/fp16/bf16/int32)
 */
#include "nonzero.h"

template <uint32_t schMode>
__global__ __aicore__ void nonzero(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(NonzeroTilingData);
    GET_TILING_DATA_WITH_STRUCT(NonzeroTilingData, tilingData, tiling);

    NsNonzero::Nonzero<DTYPE_X> op;
    op.Init(x, workspace, y, &tilingData);
    op.Process();
}
