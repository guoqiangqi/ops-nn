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
 * \file sigmoid_cross_entropy_with_logits_v2_tiling_data.h
 * \brief tiling data struct
 */

#ifndef SIGMOID_CROSS_ENTROPY_WITH_LOGITS_V2_TILING_DATA_H
#define SIGMOID_CROSS_ENTROPY_WITH_LOGITS_V2_TILING_DATA_H

#if defined(__CCE_AICORE__)
// Device-side tiling data is provided by the auto-generated kernel_meta header.
#else
#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(SigmoidCrossEntropyWithLogitsV2TilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalLength);
TILING_DATA_FIELD_DEF(uint32_t, tileNum);
TILING_DATA_FIELD_DEF(uint32_t, tileLength);
TILING_DATA_FIELD_DEF(uint8_t, has_weight);
TILING_DATA_FIELD_DEF(uint8_t, has_pos_weight);
TILING_DATA_FIELD_DEF(uint32_t, dtype_enum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SigmoidCrossEntropyWithLogitsV2, SigmoidCrossEntropyWithLogitsV2TilingData)

} // namespace optiling
#endif

#endif // SIGMOID_CROSS_ENTROPY_WITH_LOGITS_V2_TILING_DATA_H
