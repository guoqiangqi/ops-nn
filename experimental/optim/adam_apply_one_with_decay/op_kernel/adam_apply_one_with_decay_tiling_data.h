/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adam_apply_one_with_decay_tiling_data.h
 * \brief AdamApplyOneWithDecay TilingData structure definition
 */

#ifndef _ADAM_APPLY_ONE_WITH_DECAY_TILING_DATA_H_
#define _ADAM_APPLY_ONE_WITH_DECAY_TILING_DATA_H_

struct AdamApplyOneWithDecayTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 0;
    int64_t ubFactor = 0;
    bool useDoubleBuffer = false;
    float scalar_input4 = 0.0f;
    float scalar_mul0_x = 0.0f;
    float scalar_mul1_x = 0.0f;
    float scalar_mul2_x = 0.0f;
    float scalar_mul3_x = 0.0f;
    float scalar_mul4_x = 0.0f;
    float scalar_add2_y = 0.0f;
};

#endif // _ADAM_APPLY_ONE_WITH_DECAY_TILING_DATA_H_
