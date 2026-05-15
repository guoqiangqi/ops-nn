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
 * \file lars_v2_update_def.cpp
 * \brief LarsV2Update operator definition (LARS gradient rescaling stage 2).
 *
 * Inputs (6) — all float32, ND:
 *   w             : weight tensor, arbitrary shape
 *   g             : gradient tensor, same shape as w
 *   w_square_sum  : 1-element scalar (= sum of w_i^2)
 *   g_square_sum  : 1-element scalar (= sum of g_i^2)
 *   weight_decay  : 1-element scalar
 *   learning_rate : 1-element scalar (used as denominator when use_clip=true,
 *                   matches MindSpore LARSV2Update / TBE semantic)
 *
 * Output (1):
 *   y : LARS-rescaled gradient, same shape and dtype as g
 *
 * Attrs (3):
 *   hyperpara : trust coefficient eta (default 1e-3)
 *   epsilon   : numerical stabiliser (default 1e-5)
 *   use_clip  : when true, clamp coef/lr to [0, 1] (matches TBE clip path)
 *
 * Target: Ascend910B + Ascend950 (arch35 / DAV_3510).
 */
#include "register/op_def_registry.h"

namespace ops {

class LarsV2Update : public OpDef {
public:
    explicit LarsV2Update(const char* name) : OpDef(name)
    {
        this->Input("w")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("g")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("w_square_sum")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("g_square_sum")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("weight_decay")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("learning_rate")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("hyperpara").AttrType(OPTIONAL).Float(0.001f);
        this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-5f);
        this->Attr("use_clip").AttrType(OPTIONAL).Bool(false);

        OpAICoreConfig aiCoreConfig;
        aiCoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false)
            .ExtendCfgInfo("opFile.value", "lars_v2_update");
        this->AICore().AddConfig("ascend910b", aiCoreConfig);
        this->AICore().AddConfig("ascend950", aiCoreConfig);
    }
};

OP_ADD(LarsV2Update);

}  // namespace ops
