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
 * \file mlp_muon_acc_tiling.cpp
 * \brief MlpMuonAcc tiling 实现（迁移自 mt_ops_all/training/mlp_muon_acc）
 */
#include "mlp_muon_acc_tiling.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <cstdint>
#include <cstring>

using namespace ge;

namespace optiling {

static inline float RoundToBf16(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t roundingBias = 0x7fffu + lsb;
    u += roundingBias;
    u &= 0xffff0000u;
    float r;
    std::memcpy(&r, &u, sizeof(r));
    return r;
}

static ge::graphStatus MlpMuonAccTilingFunc(gert::TilingContext* context)
{
    MlpMuonAccTilingData tiling;

    const gert::Shape& paramShape = context->GetInputShape(0)->GetStorageShape();
    int64_t totalElements = 1;
    for (size_t i = 0; i < paramShape.GetDimNum(); ++i) {
        totalElements *= paramShape.GetDim(i);
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();

    float betaAccel = *(context->GetAttrs()->GetAttrPointer<float>(0));
    float alphaAccel = *(context->GetAttrs()->GetAttrPointer<float>(1));
    float adjustedLr = *(context->GetAttrs()->GetAttrPointer<float>(2));
    float wdFactor = *(context->GetAttrs()->GetAttrPointer<float>(3));
    float adaptiveScale = *(context->GetAttrs()->GetAttrPointer<float>(4));
    int64_t useLiteOptimizer = *(context->GetAttrs()->GetAttrPointer<int64_t>(5));

    // param dtype 决定主数据是否 bf16 (param/update/param_out)
    ge::DataType paramDtype = context->GetInputDesc(0)->GetDataType();
    bool paramIsBf16 = (paramDtype == ge::DT_BF16);

    // 防御: accel state(exp_update_diff, input 2) 必须 bf16 当且仅当 Lite(useLite==1);
    // 否则 kernel 会用错误 dtype 解释 state GM -> 误读/越界
    ge::DataType stateDtype = context->GetInputDesc(2)->GetDataType();
    bool stateIsBf16 = (stateDtype == ge::DT_BF16);
    if (stateIsBf16 != (useLiteOptimizer != 0)) {
        return ge::GRAPH_FAILED;
    }

    // tilingKey = useLiteOptimizer + (paramIsBf16 ? 2 : 0)
    //   0 = Standard fp32   1 = Lite fp32-param
    //   2 = Standard bf16   3 = Lite bf16-param
    int tilingKey = useLiteOptimizer + (paramIsBf16 ? 2 : 0);
    context->SetTilingKey(tilingKey);

    tiling.set_totalElements(static_cast<uint32_t>(totalElements));
    tiling.set_vecCoreNum(aivNum);
    tiling.set_betaAccel(betaAccel);
    tiling.set_alphaAccel(alphaAccel);
    tiling.set_adjustedLr(adjustedLr);
    tiling.set_wdFactor(wdFactor);
    tiling.set_adaptiveScale(adaptiveScale);
    tiling.set_oneMinusBetaAccelBf16(RoundToBf16(1.0f - betaAccel));
    tiling.set_useLiteOptimizer(static_cast<int8_t>(useLiteOptimizer));

    context->SetBlockDim(aivNum);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MlpMuonAcc).Tiling(MlpMuonAccTilingFunc);
} // namespace optiling
