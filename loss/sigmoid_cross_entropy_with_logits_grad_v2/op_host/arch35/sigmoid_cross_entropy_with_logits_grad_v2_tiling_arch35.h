/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_cross_entropy_with_logits_grad_v2_tiling_arch35.h
 * \brief
 */
#ifndef OPS_OP_TILING_RUNTIME_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_TILING_H
#define OPS_OP_TILING_RUNTIME_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_TILING_H

#include "register/tilingdata_base.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "op_host/tiling_base.h"
#include "tiling/tiling_api.h"
#include "register/op_impl_registry.h"

namespace optiling {

class SigmoidCrossEntropyWithLogitsGradV2Tiling : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit SigmoidCrossEntropyWithLogitsGradV2Tiling(gert::TilingContext* context) : TilingBaseClass(context) {}

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;

private:
    uint64_t tilingKey_ = 0;
    ge::graphStatus GetDtype();
    ge::graphStatus GetScale();
    void DumpTilingInfo();
    bool hasWeight_ = false;
    bool hasPosWeight_ = false;
    bool isMean_ = false;
    float scale_ = 0;
    ge::DataType dtype_ = ge::DT_FLOAT;
};
}  // namespace optiling
#endif  // OPS_OP_TILING_RUNTIME_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_TILING_H
