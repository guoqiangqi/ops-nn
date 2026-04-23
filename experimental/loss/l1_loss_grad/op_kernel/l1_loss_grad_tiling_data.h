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
 * \file l1_loss_grad_tiling_data.h
 * \brief tiling data struct
 */
#ifndef L1_LOSS_GRAD_TILING_DATA_H
#define L1_LOSS_GRAD_TILING_DATA_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(L1LossGradTilingData)
TILING_DATA_FIELD_DEF(uint64_t, smallCoreDataNum);
TILING_DATA_FIELD_DEF(uint64_t, bigCoreDataNum);
TILING_DATA_FIELD_DEF(uint64_t, finalBigTileNum);
TILING_DATA_FIELD_DEF(uint64_t, finalSmallTileNum);
TILING_DATA_FIELD_DEF(uint64_t, tileDataNum);
TILING_DATA_FIELD_DEF(uint64_t, smallTailDataNum);
TILING_DATA_FIELD_DEF(uint64_t, bigTailDataNum);
TILING_DATA_FIELD_DEF(uint64_t, tailBlockNum);
TILING_DATA_FIELD_DEF(float, scaleValue);
TILING_DATA_FIELD_DEF(uint32_t, dtype);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(L1LossGrad, L1LossGradTilingData)

} // namespace optiling

#endif