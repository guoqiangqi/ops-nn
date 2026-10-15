/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.openhuawei.com
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file grouped_matmul_situ_quant_def.cpp
 * \brief OpDef registration of GroupedMatmulSituQuant (ascend950/arch35).
 *
 * Fused MoE MXFP8 x MXFP4 grouped matmul + SituMxQuant.
 * Interface contract (business shape):
 *   x              (totalM, K)      FLOAT8_E4M3FN ND
 *   weight         (E, K, N)        FLOAT4_E2M1 FRACTAL_NZ
 *   deq_scale      (E,N,K/64,2)     FLOAT8_E8M0 NCHW     MX scaleB
 *   per_token_scale(totalM,K/64,2)  FLOAT8_E8M0 ND       MX scaleA
 *   group_list     (E,)             INT64   ND          length type (group_list_type=1)
 *   y              (totalM, N/2)    FLOAT8_E4M3FN ND
 *   y_scale        (totalM,ceil((N/2)/64),2) FLOAT8_E8M0 ND (one scale per 32 y values)
 * Bias is intentionally absent. Historical INT8/INT4 inputs are no longer registered.
 */
#include "register/op_def_registry.h"

namespace ops {
namespace {
constexpr int32_t DEFAULT_GROUP_LIST_TYPE = 1;
constexpr float DEFAULT_BETA = 4.0;
constexpr float DEFAULT_LINEAR_BETA = 25.0;
} // namespace

class GroupedMatmulSituQuant : public OpDef {
public:
    explicit GroupedMatmulSituQuant(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E4M3FN})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT4_E2M1})
            .Format({ge::FORMAT_FRACTAL_NZ})
            .UnknownShapeFormat({ge::FORMAT_FRACTAL_NZ});
        this->Input("deq_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E8M0})
            .Format({ge::FORMAT_NCHW})
            .UnknownShapeFormat({ge::FORMAT_NCHW});
        this->Input("per_token_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E8M0})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("group_list")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E4M3FN})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E8M0})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("beta").AttrType(OPTIONAL).Float(DEFAULT_BETA);
        this->Attr("linear_beta").AttrType(OPTIONAL).Float(DEFAULT_LINEAR_BETA);
        this->Attr("activate_left").AttrType(OPTIONAL).Bool(true);
        this->Attr("group_list_type").AttrType(OPTIONAL).Int(DEFAULT_GROUP_LIST_TYPE);

        OpAICoreConfig config950;
        config950.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
        this->AICore().AddConfig("ascend950", config950);
    }
};

OP_ADD(GroupedMatmulSituQuant);
} // namespace ops
