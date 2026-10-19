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
 * \file mlp_gather_backward_tiling_def.h
 * \brief kernel UT 使用的 GatherBackwardTilingData 镜像定义（布局与 op_host/arch22 下定义一致）
 */
#ifndef _TEST_MLP_GATHER_BACKWARD_TILING_DEF_H_
#define _TEST_MLP_GATHER_BACKWARD_TILING_DEF_H_

#include <cstdint>
#include <cstring>
#include <kernel_tiling/kernel_tiling.h>

#pragma pack(1)
struct GatherBackwardTilingData {
    uint32_t outFormerCoreNum = 0;
    uint32_t outRemainCoreNum = 0;
    uint32_t outRowSplit = 0;
    uint32_t outTailRowSplit = 0;
    uint32_t cols = 0;
    uint32_t usedCoreNum = 0;
    uint32_t topk = 0;
    uint32_t idxChunkSize = 0;
};
#pragma pack()

inline void InitGatherBackwardTilingData(uint8_t* tiling, GatherBackwardTilingData* constData)
{
    memcpy(constData, tiling, sizeof(GatherBackwardTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg) \
    GatherBackwardTilingData tiling_data;        \
    InitGatherBackwardTilingData(tiling_arg, &tiling_data)
#endif // _TEST_MLP_GATHER_BACKWARD_TILING_DEF_H_
