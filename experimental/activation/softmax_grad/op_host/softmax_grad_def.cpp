/**
 * This file is part of the OpenBOAT project at Nanjing University of Information Science & Technology(NUIST)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group,  Nanjing University of Information Science & Technology(NUIST).
 * All Rights Reserved.
 *
 * Authors (accounts):

 * - Yu Wenbin <@yu-fachen>
 * - Liang Ke <@gcw_QGCmxkgB>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file softmax_grad_def.cpp
 * \brief
 */
#include "register/op_def_registry.h"
#include <vector>

namespace ops {
class SoftmaxGrad : public OpDef {
public:
    explicit SoftmaxGrad(const char* name) : OpDef(name)
    {
        this->Input("softmax")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        this->Input("grad_softmax")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        this->Output("grad_x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        this->Attr("axes")
            .AttrType(OPTIONAL)
            .ListInt(std::vector<int64_t>{-1});

        
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "softmax_grad");  // 对应 kernel 入口文件名

        this->AICore().AddConfig("ascend910b", aicoreConfig);
    }
};

OP_ADD(SoftmaxGrad);
} // namespace ops
