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
 * \file apply_adagrad_da_def.cpp
 * \brief ApplyAdagradDA 算子定义（迭代一骨架：单 TilingKey fp32/L1=0/Aligned）
 *
 * 设计偏差记录（2026-04-23）：
 *   原 DESIGN.md 6.6 节将 lr/l1/l2/global_step 设为 [1] tensor。
 *   参考工程 apply_rms_prop（同类优化器、Ref 输出）已记录：scalar 作为 Input 会触发
 *   Tiling CheckShape 把 rank=0 当等 shape tensor，导致 Kernel MTE DDR 越界 (507035)。
 *   为规避此已知问题，本工程将 4 个 scalar 一律改为 Attr（lr/l1/l2: Float, global_step: Int）。
 *   语义与 DESIGN 6.6 节"Init 阶段缓存到 host 标量"完全等价。
 *
 * 输入（4 tensor，shape 全部相同）:
 *   var / gradient_accumulator (ga) / gradient_squared_accumulator (gsa) / grad
 * 输出（3 tensor）:
 *   var_out / ga_out / gsa_out  （inplace 语义，由 L2 API ViewCopy 回原 tensor）
 * Attr（4 个）:
 *   lr (Float) / l1 (Float) / l2 (Float) / global_step (Int)
 *
 * dtype 约束：所有 4 tensor 必须同 dtype，dtype ∈ { FLOAT, FLOAT16, BF16 }
 * 迭代一只走 fp32 + L1==0 + Aligned 单 TilingKey。
 */

#include "register/op_def_registry.h"

namespace ops {

class ApplyAdagradDA : public OpDef {
public:
    explicit ApplyAdagradDA(const char* name) : OpDef(name)
    {
        // -----------------------------------------------------------------
        // 输入（4）：shape 相同的 tensor
        // -----------------------------------------------------------------
        this->Input("var")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("gradient_accumulator")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("gradient_squared_accumulator")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("grad")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // -----------------------------------------------------------------
        // 输出（3）
        // -----------------------------------------------------------------
        this->Output("var_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("gradient_accumulator_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("gradient_squared_accumulator_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // -----------------------------------------------------------------
        // 属性（4）：原设计为 tensor，改为 Attr 以规避 ElewiseBaseTiling rank=0 问题
        // -----------------------------------------------------------------
        this->Attr("lr").Float(0.01f);
        this->Attr("l1").Float(0.0f);
        this->Attr("l2").Float(0.0f);
        this->Attr("global_step").Int(1);

        // -----------------------------------------------------------------
        // AICoreConfig：仅注册 ascend950（DAV_3510）
        // -----------------------------------------------------------------
        OpAICoreConfig aiCoreConfig;
        aiCoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "apply_adagrad_da");
        this->AICore().AddConfig("ascend950", aiCoreConfig);
    }
};

OP_ADD(ApplyAdagradDA);

}  // namespace ops
