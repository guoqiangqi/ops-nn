/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_backward_v3_tiling.h
 * \brief tiling data struct for sigmoid_backward_v3 operator
 */

#ifndef SIGMOID_BACKWARD_V3_TILING_DEF_H
#define SIGMOID_BACKWARD_V3_TILING_DEF_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
struct SigmoidBackwardV3CompileInfo {};

BEGIN_TILING_DATA_DEF(SigmoidBackwardV3TilingData)

TILING_DATA_FIELD_DEF(int32_t, totalNum);
TILING_DATA_FIELD_DEF(int32_t, tileNum);
TILING_DATA_FIELD_DEF(int32_t, tileTail);
TILING_DATA_FIELD_DEF(int32_t, PPMaxCalNum);
TILING_DATA_FIELD_DEF(uint32_t, needCoreNum);
TILING_DATA_FIELD_DEF(float, param);

END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SigmoidBackwardV3, SigmoidBackwardV3TilingData)
} // namespace optiling

#endif
