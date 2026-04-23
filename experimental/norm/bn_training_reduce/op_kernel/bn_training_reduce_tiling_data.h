/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BN_TRAINING_REDUCE_TILING_DATA_H_
#define BN_TRAINING_REDUCE_TILING_DATA_H_

#include <cstdint>

struct BnTrainingReduceTilingData
{
    uint32_t tiling_key;

    uint32_t core_num;
    uint32_t used_core_num;

    uint32_t channels;
    uint32_t reduce_dim;

    uint32_t reduce_tile;
    uint32_t reduce_tile_num;
    uint32_t reduce_tail;

    uint32_t spatial_tile;
    uint32_t spatial_tile_num;
    uint32_t spatial_tail;

    uint32_t use_double_buffer;
    uint32_t vector_block;

    uint32_t core_data;
    uint32_t core_tail;
    uint32_t tail_chan;

    uint32_t channel_block;
    uint32_t channel_block_num;

    uint32_t dtype_id;
    uint32_t format_id;

    uint32_t n_dim;
    uint32_t c_dim;
    uint32_t d_dim;
    uint32_t h_dim;
    uint32_t w_dim;
    uint32_t c0_dim;
};

#endif  // BN_TRAINING_REDUCE_TILING_DATA_H_