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
 * \file mlp_muon_acc_tiling.h
 * \brief MlpMuonAcc tiling 数据结构定义
 */
#ifndef MLP_MUON_ACC_TILING_H
#define MLP_MUON_ACC_TILING_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {

// Muon acceleration optimizer tiling data
BEGIN_TILING_DATA_DEF(MlpMuonAccTilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalElements);
TILING_DATA_FIELD_DEF(uint32_t, vecCoreNum);
TILING_DATA_FIELD_DEF(float, betaAccel);
TILING_DATA_FIELD_DEF(float, alphaAccel);
TILING_DATA_FIELD_DEF(float, adjustedLr);
TILING_DATA_FIELD_DEF(float, wdFactor);
TILING_DATA_FIELD_DEF(float, adaptiveScale);
// bf16(1-betaAccel): Lite bf16 state 的 add_(u_bf16, alpha=1-beta) 中 alpha 标量被 torch 量化到 bf16,
// host 预计算保证 bit-exact (Standard 仍用 fp32 的 1-betaAccel)
TILING_DATA_FIELD_DEF(float, oneMinusBetaAccelBf16);
TILING_DATA_FIELD_DEF(int8_t, useLiteOptimizer);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MlpMuonAcc, MlpMuonAccTilingData)
} // namespace optiling

#endif // MLP_MUON_ACC_TILING_H
