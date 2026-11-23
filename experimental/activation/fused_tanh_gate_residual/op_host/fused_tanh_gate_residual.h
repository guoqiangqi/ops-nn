/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * FusedTanhGateResidual —— ASC 风格算子定义（opbuild/aclnn 自动生成契约）。
 * 语义：y = x + tanh(gate) * attn；x/attn/y (rowTotal, d) bf16；gate (1, d) bf16 广播。
 */
#ifndef FUSED_TANH_GATE_RESIDUAL_H
#define FUSED_TANH_GATE_RESIDUAL_H
#include "register/asc/op_def_registry.h"
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(FusedTanhGateResidualTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, rowTotal)
    TILING_DATA_FIELD_DEF(uint32_t, d)
    TILING_DATA_FIELD_DEF(uint32_t, rowsPerCore)
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedTanhGateResidualDef, FusedTanhGateResidualTilingData)
}  // namespace optiling

namespace optiling {
ge::graphStatus Tiling4FusedTanhGateResidual(gert::TilingContext *context);
ge::graphStatus InferShape4FusedTanhGateResidual(gert::InferShapeContext *context);
}  // namespace optiling

namespace ops {
class FusedTanhGateResidualDef : public OpDef {
 public:
  explicit FusedTanhGateResidualDef(const char *type = "FusedTanhGateResidualDef") : OpDef(type) {
    Input("x").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
    Input("gate").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
    Input("attn").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
    AICore().AddConfig("ascend910b");
    AICore().SetTiling(optiling::Tiling4FusedTanhGateResidual);
    SetInferShape(optiling::InferShape4FusedTanhGateResidual);
  }
};
OP_ADD(FusedTanhGateResidualDef);
}  // namespace ops
#endif  // FUSED_TANH_GATE_RESIDUAL_H
