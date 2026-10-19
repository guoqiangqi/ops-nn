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
 * \file mlp_symmetric_matmul_tiling.h
 * \brief MlpSymmetricMatmul tiling 数据结构定义
 */
#ifndef OPS_MLP_SYMMETRIC_MATMUL_TILING_H
#define OPS_MLP_SYMMETRIC_MATMUL_TILING_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(SymmetricMatmulBaseParams)
TILING_DATA_FIELD_DEF(uint32_t, B);
TILING_DATA_FIELD_DEF(uint32_t, M);
TILING_DATA_FIELD_DEF(uint32_t, N);
TILING_DATA_FIELD_DEF(uint32_t, K);
TILING_DATA_FIELD_DEF(uint32_t, transB);
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, singleM);
TILING_DATA_FIELD_DEF(uint32_t, singleN);
TILING_DATA_FIELD_DEF(uint32_t, transMSize);
TILING_DATA_FIELD_DEF(uint32_t, transNSize);
TILING_DATA_FIELD_DEF(uint32_t, validTileNum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SymmetricMatmulBaseParamsOp, SymmetricMatmulBaseParams)

BEGIN_TILING_DATA_DEF(SymmetricMatmulTilingData)
TILING_DATA_FIELD_DEF_STRUCT(SymmetricMatmulBaseParams, matmulBaseParams);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mmTilingData);
TILING_DATA_FIELD_DEF_STRUCT(ConfusionTransposeTiling, transTilingData);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MlpSymmetricMatmul, SymmetricMatmulTilingData)
} // namespace optiling

#endif // OPS_MLP_SYMMETRIC_MATMUL_TILING_H
