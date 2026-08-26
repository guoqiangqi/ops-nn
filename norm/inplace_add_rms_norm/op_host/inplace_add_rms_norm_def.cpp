/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file inplace_add_rms_norm_def.cpp
 * \brief
 */
#include "register/op_def_registry.h"
#include "../../norm_common/op_host/op_def_config_util.h"

namespace ops {
class InplaceAddRmsNorm : public OpDef {
public:
    explicit InplaceAddRmsNorm(const char* name) : OpDef(name)
    {
        NormCommon::ConfigureRequiredFloat16FloatBf16NdOpInput(*this, "x1");
        NormCommon::ConfigureRequiredFloat16FloatBf16NdOpInput(*this, "x2");
        NormCommon::ConfigureRequiredFloat16FloatBf16NdOpInput(*this, "gamma");
        this->Output("x1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("rstd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("x2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6);

        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");

        OpAICoreConfig config310P;
        NormCommon::ConfigureRequiredFloat16FloatNdInput(config310P, "x1");
        NormCommon::ConfigureRequiredFloat16FloatNdInput(config310P, "x2");
        NormCommon::ConfigureRequiredFloat16FloatNdInput(config310P, "gamma");
        NormCommon::ConfigureRequiredFloat16FloatNdOutput(config310P, "x1");
        NormCommon::ConfigureRequiredFloatPairNdOutput(config310P, "rstd");
        NormCommon::ConfigureRequiredFloat16FloatNdOutput(config310P, "x2");
        config310P.DynamicCompileStaticFlag(true).DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend310p", config310P);
        this->AICore().AddConfig("kirinx90", config310P);
        this->AICore().AddConfig("kirin9030", config310P);

        OpAICoreConfig config_950;
        NormCommon::ConfigureRequiredFloat16FloatBf16NdInput(config_950, "x1");
        NormCommon::ConfigureRequiredFloat16FloatBf16NdInput(config_950, "x2");
        NormCommon::ConfigureRequiredFloat16FloatBf16NdInput(config_950, "gamma");
        config_950.Output("x1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        config_950.Output("rstd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        config_950.Output("x2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        config_950.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opFile.value", "inplace_add_rms_norm_apt");
        this->AICore().AddConfig("ascend950", config_950);
    }
};
OP_ADD(InplaceAddRmsNorm);
} // namespace ops
