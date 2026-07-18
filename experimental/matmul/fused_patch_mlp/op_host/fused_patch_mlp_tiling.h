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
 * \file fused_patch_mlp_tiling.h
 * \brief fused_patch_mlp tiling definition
 */

#ifndef FUSED_PATCH_MLP_TILING_H
#define FUSED_PATCH_MLP_TILING_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {

// 字段布局与 op_kernel 侧的 FusedPatchMlpTilingData（tests/ut/op_kernel/fused_patch_mlp_tiling_def.h）保持一致：
// 4 个 uint32 标量 + 两套 TCubeTiling（首层 K=patch，后续层 K=hidden）。
BEGIN_TILING_DATA_DEF(FusedPatchMlpTilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalN);              // 展平后的 patch 行数 M
TILING_DATA_FIELD_DEF(uint32_t, inFeatures);          // patch_size
TILING_DATA_FIELD_DEF(uint32_t, hiddenSize);          // hidden_size
TILING_DATA_FIELD_DEF(uint32_t, numLayers);           // MLP 层数
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mm0Tiling); // 首层 K=patch
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mmHTiling); // 后续层 K=hidden
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedPatchMlp, FusedPatchMlpTilingData)

struct FusedPatchMlpCompileInfo {};

} // namespace optiling

#endif // FUSED_PATCH_MLP_TILING_H
