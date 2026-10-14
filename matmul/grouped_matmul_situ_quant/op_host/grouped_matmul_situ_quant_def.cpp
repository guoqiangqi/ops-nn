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
 * Fused MoE W4A8 grouped matmul + Situ activation + per-row dynamic INT8 quantization.
 * Interface contract (business shape):
 *   x              (totalM, K)      INT8    ND          MoE-concatenated activations
 *   weight         (E, K, N)        INT4/INT8 FRACTAL_NZ INT4 is the compatibility input;
 *                                                 INT8 is model-load-time pre-expanded C0=32 NZ
 *                                                 and skips stage-0. INT4 data is the legacy
 *                                                 C0=64 KN-NZ int4 layout, i.e. the torch
 *                                                 int32 5D (E, ceil(N/64), ceil(K/16), 16, 8)
 *                                                 carrier reinterpreted as INT4.
 *   deq_scale      (E, 1, N)        UINT64  ND          fp32 scale in the low 32 bits,
 *                                                 KGroupCount = 1 (per-channel)
 *   per_token_scale(totalM,)        FLOAT   ND
 *   group_list     (E,)             INT64   ND          length type (group_list_type=1)
 *   y              (totalM, N/2)    INT8    ND
 *   y_scale        (totalM,)        FLOAT   ND          absmax / 127 per row
 * Bias is intentionally absent: on the INT4->INT8 unpack route it is folded into the
 * upstream MSD weightAssistMatrix (see docs in the migration notes).
 * MX mode reuses deq_scale/per_token_scale as E8M0 scaleB/scaleA and selects the
 * FLOAT8_E4M3FN x FLOAT4_E2M1 compile configuration.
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
        // OpDef dtype/format lists are zipped into binary compile configurations.
        // Keep every input/output list at length three: config 0 is packed INT4,
        // config 1 is pre-expanded INT8, config 2 is MXFP8 x MXFP4. The bin-param generator does not
        // broadcast one-item lists across configurations.
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8, ge::DT_FLOAT8_E4M3FN})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT4, ge::DT_INT8, ge::DT_FLOAT4_E2M1})
            .Format({ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ})
            .UnknownShapeFormat({ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ});
        this->Input("deq_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT64, ge::DT_UINT64, ge::DT_FLOAT8_E8M0})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("per_token_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E8M0})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("group_list")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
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
