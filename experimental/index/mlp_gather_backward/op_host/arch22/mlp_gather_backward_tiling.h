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
 * \file mlp_gather_backward_tiling.h
 * \brief MlpGatherBackward tiling 数据结构定义
 */
#ifndef MLP_GATHER_BACKWARD_TILING_H
#define MLP_GATHER_BACKWARD_TILING_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(GatherBackwardTilingData)
TILING_DATA_FIELD_DEF(uint32_t, outFormerCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, outRemainCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, outRowSplit);
TILING_DATA_FIELD_DEF(uint32_t, outTailRowSplit);
TILING_DATA_FIELD_DEF(uint32_t, cols);
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, topk);
TILING_DATA_FIELD_DEF(uint32_t, idxChunkSize); // 每批加载的 idx 行数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MlpGatherBackward, GatherBackwardTilingData)
} // namespace optiling

#endif // MLP_GATHER_BACKWARD_TILING_H
