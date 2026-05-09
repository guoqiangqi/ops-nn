/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file fused_mul_apply_keras_momentum_tiling_data.h
 * \brief FusedMulApplyKerasMomentum TilingData layout
 *
 * 1D split parameters + use_nesterov flag。lr / momentum / x2 三个 1-element 标量
 * 由 kernel 在 Init 时直接 DataCopyPad 从 GM 取，所以不进 TilingData。
 */

#ifndef _FUSED_MUL_APPLY_KERAS_MOMENTUM_TILING_DATA_H_
#define _FUSED_MUL_APPLY_KERAS_MOMENTUM_TILING_DATA_H_

#include <cstdint>

struct FusedMulApplyKerasMomentumTilingData {
    int64_t totalLength             = 0;
    int64_t blockLength             = 0;
    int64_t lastBlockLength         = 0;
    int64_t tileLength              = 0;
    int64_t tileNum                 = 0;
    int64_t lastTileLength          = 0;
    int64_t lastBlockTileNum        = 0;
    int64_t lastBlockLastTileLength = 0;
    int32_t usedCoreNum             = 0;
    int32_t useNesterov             = 0;
};

#endif  // _FUSED_MUL_APPLY_KERAS_MOMENTUM_TILING_DATA_H_
