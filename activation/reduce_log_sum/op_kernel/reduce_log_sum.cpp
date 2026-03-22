/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file reduce_log_sum.cpp
 * \brief
*/

#include "reduce_log_sum.h"

template <uint32_t schMode>
__global__ __aicore__ void reduce_log_sum(GM_ADDR x, GM_ADDR axes, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ReduceLogSumTilingData);
    GET_TILING_DATA_WITH_STRUCT(ReduceLogSumTilingData, tilingData, tiling);
    MyReduceLogSum::KernelReduceLogSum<DTYPE_X, DTYPE_Y> op; 
    op.Init(x, y, tilingData);
    op.Process();
}
