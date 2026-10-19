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
 * \file mlp_split_dim0_concat_tiling_def.h
 * \brief kernel UT 使用的 SplitDim0ConcatTilingData 镜像定义（布局与 op_host/arch22 下定义一致）
 */
#ifndef _TEST_MLP_SPLIT_DIM0_CONCAT_TILING_DEF_H_
#define _TEST_MLP_SPLIT_DIM0_CONCAT_TILING_DEF_H_

#include <cstdint>
#include <cstring>
#include <securec.h>
#include <kernel_tiling/kernel_tiling.h>

#pragma pack(1)
struct SplitDim0ConcatTilingData {
    uint32_t formerCoreNum = 0;
    uint32_t remainCoreNum = 0;
    uint32_t inputRows = 0;
    uint32_t inputCols = 0;
    uint32_t outputRows = 0;
    uint32_t outputCols = 0;
    uint32_t rowSplit = 0;
    uint32_t tailRowSplit = 0;
    uint32_t usedCoreNum = 0;
    uint32_t coreNumOneGroup = 0;
    uint32_t splitNum = 0;
    uint32_t splitDim = 0;
};
#pragma pack()

inline void InitSplitDim0ConcatTilingData(uint8_t* tiling, SplitDim0ConcatTilingData* constData)
{
    memcpy(constData, tiling, sizeof(SplitDim0ConcatTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg) \
    SplitDim0ConcatTilingData tiling_data;       \
    InitSplitDim0ConcatTilingData(tiling_arg, &tiling_data)
#endif // _TEST_MLP_SPLIT_DIM0_CONCAT_TILING_DEF_H_
