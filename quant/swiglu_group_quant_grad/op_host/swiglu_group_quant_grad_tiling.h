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
 * \file swiglu_group_quant_grad_tiling.h
 * \brief SwiGLU Group Dynamic Quant Backward tiling data definition
 */

#ifndef SWIGLU_GROUP_QUANT_GRAD_TILING_H
#define SWIGLU_GROUP_QUANT_GRAD_TILING_H

#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(SwigluGroupQuantGradTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, coreNumAll);
    TILING_DATA_FIELD_DEF(uint32_t, ubSize);
    
    TILING_DATA_FIELD_DEF(uint32_t, totalTokens);
    TILING_DATA_FIELD_DEF(uint32_t, dim2H);
    TILING_DATA_FIELD_DEF(uint32_t, dimH);
    
    TILING_DATA_FIELD_DEF(uint32_t, hasTopkWeight);
    TILING_DATA_FIELD_DEF(uint32_t, hasYOrigin);
    TILING_DATA_FIELD_DEF(uint32_t, hasGroupIndex);
    TILING_DATA_FIELD_DEF(uint32_t, hasClamp);
    TILING_DATA_FIELD_DEF(uint32_t, needSplitH);
    
    TILING_DATA_FIELD_DEF(float, clampValue);
    
    TILING_DATA_FIELD_DEF(uint32_t, groupNum);
    TILING_DATA_FIELD_DEF(uint32_t, truncValue);
    
    TILING_DATA_FIELD_DEF(uint32_t, tileTokens);
    TILING_DATA_FIELD_DEF(uint32_t, tileH);
    TILING_DATA_FIELD_DEF(uint32_t, numHTiles);
    TILING_DATA_FIELD_DEF(uint32_t, totalTiles);
    
    TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
    TILING_DATA_FIELD_DEF(uint32_t, tokensPerCore);
    TILING_DATA_FIELD_DEF(uint32_t, coreTokenStart);
    
    TILING_DATA_FIELD_DEF(uint32_t, tilingKey);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SwigluGroupQuantGrad, SwigluGroupQuantGradTilingData)

struct SwigluGroupQuantGradCompileInfo {
    uint32_t totalCore = 1;
    uint32_t ubSize = 0;
    uint32_t inputDataByte = 4;
    float clampValue = 0.0f;
    uint32_t hasTopkWeight = 0;
    uint32_t hasYOrigin = 0;
    uint32_t hasGroupIndex = 0;
    
    uint32_t dataNumSingleUb = 1;
    uint32_t blockNum = 8;
};

struct SwigluGroupQuantGradTilingParam {
    uint32_t tileTokens = 1;
    uint32_t tileH = 1;
    uint32_t numHTiles = 1;
    uint32_t totalTiles = 1;
    uint32_t usedCoreNum = 1;
    uint32_t tokensPerCore = 1;
    uint32_t coreTokenStart = 0;
};

} // namespace optiling

#endif // SWIGLU_GROUP_QUANT_GRAD_TILING_H