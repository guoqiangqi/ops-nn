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
 * \file smooth_l1_loss_v2_tiling.h
 * \brief
 */

#ifndef SMOOTH_L1_LOSS_GRAD_V2_TILING_DEF_H
#define SMOOTH_L1_LOSS_GRAD_V2_TILING_DEF_H

#include "register/tilingdata_base.h"

namespace optiling {
struct SmoothL1LossGradV2CompileInfo {
    int32_t totalCoreNum = 0;
    int64_t ubSize = 0;
    bool isRegbase = false;
    float sigma = 1.0f;
    int reduction = 0; // 0: none, 1: sum, 2: mean
};
} // namespace optiling

#endif // SMOOTH_L1_LOSS_GRAD_V2_TILING_DEF_H
