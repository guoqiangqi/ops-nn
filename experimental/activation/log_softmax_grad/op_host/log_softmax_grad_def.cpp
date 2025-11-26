/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_grad.cpp
 * \brief OpDef for LogSoftmaxGrad AscendC implementation
 */
#include "register/op_def_registry.h"

namespace ops {

class LogSoftmaxGrad : public OpDef {
public:
    explicit LogSoftmaxGradsconst char* name) : OpDef(name)
    {
        // 注意：这里的名字要和 op_info / TBE 对齐：
        //   input0: x    （前向 logsoftmax 的输出，TBE 那边叫 x）
        //   input1: grad （上游梯度）
        //   output0: y   （对前向输入的梯度）
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        this->Input("grad")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // axis / dim 属性：与 tiling 中 ATTR_DIM_INDEX=0 对齐
        // 这里写成单个 int 轴，默认 -1（最后一维）
        this->Attr("axis")
            .AttrType(OPTIONAL)
            .Int();

        OpAICoreConfig aicoreConfig;
        aicoreConfig
            .DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)      // fp16/bf16 用 fp32 提升精度，和 TBE 对齐
            .ExtendCfgInfo("opFile.value",
                           "log_softmax_grad");  // 要和 AscendC kernel 入口文件名一致

        // Ascend 910B 配置，如果还有其它 SoC，可以按需再 AddConfig 一份
        this->AICore().AddConfig("ascend910b", aicoreConfig);
    }
};

OP_ADD(LogSoftmaxGrad);

} // namespace ops
