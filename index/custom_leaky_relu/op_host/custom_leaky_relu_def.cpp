/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file custom_leaky_relu_def.cpp
 * \brief Leaky ReLU算子的定义和注册
 * \details 定义算子的输入输出参数、属性和AI Core配置
 */

#include "register/op_def_registry.h"

namespace ops {

/**
 * \class CustomLeakyRelu
 * \brief Leaky ReLU自定义算子定义类
 * 
 * Leaky ReLU公式: y = max(x, 0) + min(x, 0) * negative_slope
 */
class CustomLeakyRelu : public OpDef {
public:
    explicit CustomLeakyRelu(const char* name) : OpDef(name)
    {
        // 输入参数定义 - 输入张量x
        this->Input("x")
            .ParamType(REQUIRED)                    // 必选输入
            .DataType({ge::DT_FLOAT})               // 支持float32数据类型
            .Format({ge::FORMAT_ND})                // 支持ND格式
            .UnknownShapeFormat({ge::FORMAT_ND});   // 未知shape时的格式

        // 输出参数定义 - 输出张量y
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // 属性定义 - negative_slope（负斜率）
        // Leaky ReLU公式: y = x (x>0) 或 y = x * negative_slope (x<=0)
        this->Attr("negative_slope")
            .AttrType(OPTIONAL)      // 可选属性
            .Float(0.01);            // 默认值为0.01

        // AI Core配置 - 针对Ascend 950平台
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicShapeSupportFlag(true)                  // 支持动态shape
            .ExtendCfgInfo("opFile.value", "custom_leaky_relu_apt"); // kernel文件名
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

// 注册算子
OP_ADD(CustomLeakyRelu);

} // namespace ops
