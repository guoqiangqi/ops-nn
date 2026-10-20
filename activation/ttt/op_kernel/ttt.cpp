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
 * \file ttt.cpp
 * \brief Ttt 算子 kernel 入口（arch35 - Ascend950）
 */

#include "ttt.h"

extern "C" __global__ __aicore__ void ttt(GM_ADDR addr, GM_ADDR len, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(TttTilingData);
    GET_TILING_DATA_WITH_STRUCT(TttTilingData, tilingData, tiling);
    NsTtt::Ttt op;
    op.Init(addr, len, &tilingData);
    op.Process();
}
