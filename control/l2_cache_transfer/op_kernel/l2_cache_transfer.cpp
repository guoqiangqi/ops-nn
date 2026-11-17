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
 * \file l2_cache_transfer.cpp
 * \brief L2CacheTransfer 算子 kernel 入口（arch35 - Ascend950）
 */

#include "l2_cache_transfer.h"

extern "C" __global__ __aicore__ void l2_cache_transfer(GM_ADDR addr, GM_ADDR len, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(L2CacheTransferTilingData);
    GET_TILING_DATA_WITH_STRUCT(L2CacheTransferTilingData, tilingData, tiling);
    NsL2CacheTransfer::L2CacheTransfer op;
    op.Init(addr, len, &tilingData);
    op.Process();
}
