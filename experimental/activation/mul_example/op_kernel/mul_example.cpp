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
 * \file mul_example.cpp
 * \brief MulExample 算子 Kernel 入口函数
 *
 * 由 TilingKey 的数据类型选择自动实例化对应模板：
 *   D_T=float   -> float 实现
 *   D_T=int32_t -> int32 实现
 */

#include "mul_example.h"

template <typename D_T>
__global__ __aicore__ void mul_example(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MulExampleTilingData);
    GET_TILING_DATA_WITH_STRUCT(MulExampleTilingData, tilingData, tiling);
    NsMulExample::MulExample<D_T> op;
    op.Init(x, y, z, &tilingData);
    op.Process();
}
