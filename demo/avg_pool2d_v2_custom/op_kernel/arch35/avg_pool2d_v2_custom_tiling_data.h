/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file avg_pool2d_v2_custom_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __AVG_POOL2D_V2_CUSTOM_TILING_DATA_H__
#define __AVG_POOL2D_V2_CUSTOM_TILING_DATA_H__

#include <stdint.h>

struct AvgPool2dV2CustomTilingData {
    uint32_t batch_size;     // batch size (N)
    uint32_t height;         // input height (H)
    uint32_t width;          // input width (W)
    uint32_t channels;       // number of channels (C)
    uint32_t out_h;          // output height
    uint32_t out_w;          // output width
    uint32_t kernel_h;       // kernel height
    uint32_t kernel_w;       // kernel width
    uint32_t stride_h;       // stride height
    uint32_t stride_w;       // stride width
    uint32_t padding_h;      // padding height
    uint32_t padding_w;      // padding width
    uint32_t tile_w;         // tile size for channels
    uint32_t total_tasks;    // total tasks
    uint32_t tasks_per_core; // number of tasks per core
};
#endif
