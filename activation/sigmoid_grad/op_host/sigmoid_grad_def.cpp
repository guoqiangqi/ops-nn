/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_grad_def.cpp
 * \brief aicore info for sigmoid grad op
 */

#include "register/op_def_registry.h"

namespace ops {

    class SigmoidGrad : public OpDef
    {
    public:
        explicit SigmoidGrad(const char* name) : OpDef(name)
        {
            // 输入1: x - 损失函数对sigmoid输出的梯度
            this->Input("x")
                    .ParamType(REQUIRED)
                    .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                               ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                               ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                               ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
                    .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                             ge::FORMAT_NC1HWC0,ge::FORMAT_NC1HWC0,ge::FORMAT_NC1HWC0,
                             ge::FORMAT_FRACTAL_NZ,ge::FORMAT_FRACTAL_NZ,ge::FORMAT_FRACTAL_NZ,
                             ge::FORMAT_C1HWNCoC0,ge::FORMAT_C1HWNCoC0,ge::FORMAT_C1HWNCoC0})
                    .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                         ge::FORMAT_NC1HWC0,ge::FORMAT_NC1HWC0,ge::FORMAT_NC1HWC0,
                                         ge::FORMAT_FRACTAL_NZ,ge::FORMAT_FRACTAL_NZ,ge::FORMAT_FRACTAL_NZ,
                                         ge::FORMAT_C1HWNCoC0,ge::FORMAT_C1HWNCoC0,ge::FORMAT_C1HWNCoC0})
                    .AutoContiguous();

            // 输入2: y - 前向sigmoid的输出
            this->Input("y")
                    .ParamType(REQUIRED)
                    .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                               ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                               ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                               ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
                    .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                             ge::FORMAT_NC1HWC0,ge::FORMAT_NC1HWC0,ge::FORMAT_NC1HWC0,
                             ge::FORMAT_FRACTAL_NZ,ge::FORMAT_FRACTAL_NZ,ge::FORMAT_FRACTAL_NZ,
                             ge::FORMAT_C1HWNCoC0,ge::FORMAT_C1HWNCoC0,ge::FORMAT_C1HWNCoC0})
                    .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                         ge::FORMAT_NC1HWC0,ge::FORMAT_NC1HWC0,ge::FORMAT_NC1HWC0,
                                         ge::FORMAT_FRACTAL_NZ,ge::FORMAT_FRACTAL_NZ,ge::FORMAT_FRACTAL_NZ,
                                         ge::FORMAT_C1HWNCoC0,ge::FORMAT_C1HWNCoC0,ge::FORMAT_C1HWNCoC0})
                    .AutoContiguous();

            // 输出: z - sigmoid输入的梯度
            this->Output("z")
                    .ParamType(REQUIRED)
                    .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                               ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                               ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                               ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
                    .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                             ge::FORMAT_NC1HWC0,ge::FORMAT_NC1HWC0,ge::FORMAT_NC1HWC0,
                             ge::FORMAT_FRACTAL_NZ,ge::FORMAT_FRACTAL_NZ,ge::FORMAT_FRACTAL_NZ,
                             ge::FORMAT_C1HWNCoC0,ge::FORMAT_C1HWNCoC0,ge::FORMAT_C1HWNCoC0})
                    .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                         ge::FORMAT_NC1HWC0,ge::FORMAT_NC1HWC0,ge::FORMAT_NC1HWC0,
                                         ge::FORMAT_FRACTAL_NZ,ge::FORMAT_FRACTAL_NZ,ge::FORMAT_FRACTAL_NZ,
                                         ge::FORMAT_C1HWNCoC0,ge::FORMAT_C1HWNCoC0,ge::FORMAT_C1HWNCoC0})
                    .AutoContiguous();

            // AICore配置
            OpAICoreConfig aicoreConfig;
            aicoreConfig.DynamicCompileStaticFlag(true)
                    .DynamicFormatFlag(false)
                    .DynamicRankSupportFlag(true)
                    .DynamicShapeSupportFlag(true)
                    .NeedCheckSupportFlag(false)
                    .PrecisionReduceFlag(true)
                    .ExtendCfgInfo("opFile.value", "sigmoid_grad");  // 对应kernel入口文件名

            // 支持的芯片版本
            this->AICore().AddConfig("ascend910b", aicoreConfig);
            this->AICore().AddConfig("ascend910_93", aicoreConfig);
        }
    };

    OP_ADD(SigmoidGrad);  // 添加算子信息库

} // namespace ops
