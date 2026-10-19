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
 * \file mlp_embedding_grad_tiling.h
 * \brief MlpEmbeddingGrad tiling 数据结构定义
 */
#ifndef MLP_EMBEDDING_GRAD_TILING_H
#define MLP_EMBEDDING_GRAD_TILING_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MlpEmbeddingGradTilingData)
TILING_DATA_FIELD_DEF(uint32_t, outFormerCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, outRemainCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, outRowSplit);
TILING_DATA_FIELD_DEF(uint32_t, outTailRowSplit);
TILING_DATA_FIELD_DEF(uint32_t, numWeights); // 输出梯度总行数
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, cols);
TILING_DATA_FIELD_DEF(uint32_t, indiceRows);
TILING_DATA_FIELD_DEF(uint32_t, optZero);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MlpEmbeddingGrad, MlpEmbeddingGradTilingData)
} // namespace optiling

#endif // MLP_EMBEDDING_GRAD_TILING_H
