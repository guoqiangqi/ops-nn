/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file fused_mul_apply_keras_momentum_def.cpp
 * \brief FusedMulApplyKerasMomentum 算子定义（Ascend950 / arch35）
 *
 * Optimizer-style operator: 6 inputs (2 ref + 4 scalar/grad), 2 inplace outputs.
 *
 * Inputs (按 op_proto nn_training_ops.h REG_OP 顺序):
 *   var      (Tensor, fp32/fp16/bf16, ND, shape == accum == x1)   -- inplace
 *   accum    (Tensor, fp32/fp16/bf16, ND, shape == var   == x1)   -- inplace
 *   lr       (Tensor, fp32/fp16/bf16, ND, 0-D 或 1-element 1-D)   -- 标量
 *   x1       (Tensor, fp32/fp16/bf16, ND, shape == var == accum)  -- 梯度 g
 *   momentum (Tensor, fp32/fp16/bf16, ND, 0-D 或 1-element 1-D)   -- 标量 mu
 *   x2       (Tensor, fp32/fp16/bf16, ND, 0-D 或 1-element 1-D)   -- 标量 s
 *
 * Outputs:
 *   var_out   (Tensor, fp32/fp16/bf16, ND) -- 与 var 共享存储 (in-place)
 *   accum_out (Tensor, fp32/fp16/bf16, ND) -- 与 accum 共享存储 (in-place)
 *
 * Attrs (op_proto 顺序):
 *   use_locking  (bool, default false) -- kernel 层 no-op，与上游接口对齐
 *   use_nesterov (bool, default false) -- true 走 Nesterov 分支
 *
 * 算法 (subtractive form, 与 TBE / op_proto 完全一致):
 *   g         = x1 * x2
 *   accum_new = momentum * accum - lr * g
 *   if use_nesterov:
 *       var_new = var + (momentum * accum_new - lr * g)
 *   else:
 *       var_new = var + accum_new
 *
 * Target: Ascend950 (arch35 / DAV_3510) only.
 */
#include "register/op_def_registry.h"

namespace ops {

class FusedMulApplyKerasMomentum : public OpDef {
public:
    explicit FusedMulApplyKerasMomentum(const char* name) : OpDef(name)
    {
        // --- Inputs (6) ---------------------------------------------------
        this->Input("var")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("accum")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("lr")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("x1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("momentum")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("x2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // --- Outputs (2, inplace via shared storage at L2 layer) ----------
        this->Output("var_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("accum_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // --- Attrs (op_proto 顺序: use_locking 在前, use_nesterov 在后) ---
        this->Attr("use_locking").AttrType(OPTIONAL).Bool(false);
        this->Attr("use_nesterov").AttrType(OPTIONAL).Bool(false);

        // --- Ascend950 (arch35) AI Core configuration ---------------------
        OpAICoreConfig aiCoreConfig;
        aiCoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "fused_mul_apply_keras_momentum");
        this->AICore().AddConfig("ascend950", aiCoreConfig);
    }
};

OP_ADD(FusedMulApplyKerasMomentum);

}  // namespace ops
