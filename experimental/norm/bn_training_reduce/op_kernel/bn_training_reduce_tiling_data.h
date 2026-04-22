/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BN_TRAINING_REDUCE_TILING_DATA_H_
#define BN_TRAINING_REDUCE_TILING_DATA_H_

#include "register/tilingdata_base.h"

namespace optiling
{

BEGIN_TILING_DATA_DEF(BnTrainingReduceTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, core_num);
    TILING_DATA_FIELD_DEF(uint32_t, channels);
    TILING_DATA_FIELD_DEF(uint32_t, reduce_dim);

    TILING_DATA_FIELD_DEF(uint32_t, reduce_tile);
    TILING_DATA_FIELD_DEF(uint32_t, reduce_tile_num);
    TILING_DATA_FIELD_DEF(uint32_t, reduce_tail);
    TILING_DATA_FIELD_DEF(uint32_t, use_double_buffer);

    TILING_DATA_FIELD_DEF(uint32_t, core_data);
    TILING_DATA_FIELD_DEF(uint32_t, core_tail);
    TILING_DATA_FIELD_DEF(uint32_t, tail_chan);

    TILING_DATA_FIELD_DEF(uint32_t, channel_block);
    TILING_DATA_FIELD_DEF(uint32_t, dtype_id);
    TILING_DATA_FIELD_DEF(uint32_t, format_id);

    TILING_DATA_FIELD_DEF(uint32_t, n_dim);
    TILING_DATA_FIELD_DEF(uint32_t, c_dim);
    TILING_DATA_FIELD_DEF(uint32_t, d_dim);
    TILING_DATA_FIELD_DEF(uint32_t, h_dim);
    TILING_DATA_FIELD_DEF(uint32_t, w_dim);
    TILING_DATA_FIELD_DEF(uint32_t, c0_dim);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BnTrainingReduce, BnTrainingReduceTilingData)

} // namespace optiling

#endif // BN_TRAINING_REDUCE_TILING_DATA_H_