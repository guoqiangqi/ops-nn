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
 * \file embedding_dense_grad_v2_indices_cast_tiling.h
 * \brief
 */
#ifndef EMBEDDING_DENSE_GRAD_V2_INDICES_CAST_TILING_H
#define EMBEDDING_DENSE_GRAD_V2_INDICES_CAST_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(EmbeddingDenseGradV2IndicesCastTilingData)
TILING_DATA_FIELD_DEF(uint64_t, count)
TILING_DATA_FIELD_DEF(uint64_t, coreNum)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(EmbeddingDenseGradV2IndicesCast, EmbeddingDenseGradV2IndicesCastTilingData)
struct EmbeddingDenseGradV2IndicesCastCompileInfo {
    uint64_t coreNum = 0;
};
} // namespace optiling
#endif
