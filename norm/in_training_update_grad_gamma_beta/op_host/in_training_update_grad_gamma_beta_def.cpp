/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file in_training_update_grad_gamma_beta_def.cpp
 * \brief OpDef registration for INTrainingUpdateGradGammaBeta (NDC1HWC0 FormatFixed, dynamic shape flags, ascend950
 * only).
 */

#include "register/op_def_registry.h"

namespace ops {
// arch35-only, GE-only. Single dtype combination: fp32 in / fp32 out.
// Registration keeps the NDC1HWC0 (6D) FormatFixed convention aligned with the shipped ascend950
// binary config and the sibling INTrainingUpdateGrad; the kernel itself works on generic ND
// contiguous data (the public contract only declares NCHW / NHWC, see README).
class INTrainingUpdateGradGammaBeta : public OpDef {
public:
    explicit INTrainingUpdateGradGammaBeta(const char* name) : OpDef(name)
    {
        this->Input("res_gamma")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_NDC1HWC0})
            .UnknownShapeFormat({ge::FORMAT_NDC1HWC0});
        this->Input("res_beta")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_NDC1HWC0})
            .UnknownShapeFormat({ge::FORMAT_NDC1HWC0});
        this->Output("pd_gamma")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_NDC1HWC0})
            .UnknownShapeFormat({ge::FORMAT_NDC1HWC0});
        this->Output("pd_beta")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_NDC1HWC0})
            .UnknownShapeFormat({ge::FORMAT_NDC1HWC0});

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .PrecisionReduceFlag(false);
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(INTrainingUpdateGradGammaBeta);
} // namespace ops
