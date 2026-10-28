/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file addn_fixed_example_pypto_def.cpp
 * \brief AddnFixedExamplePypto算子的定义
 *
 * N元加法：N个同长张量逐元素求和，通过**固定输入 + 池/偏移表**承载运行期可变个数。
 * kernel由PyPTO DSL(op_kernel/addn_fixed_example_pypto.py)编写。
 */
#include "register/op_def_registry.h"

namespace ops {
/*!
 * \brief AddnFixedExamplePypto算子类定义
 *
 * - 输入 x : 连续张量 [N, cols]，第 i 行即第 i 个待求和张量（REQUIRED，固定）
 * - 输出 y : [1, cols]，逐元素求和结果
 *
 * 支持的数据类型: x/y=FLOAT16；格式 ND
 */
class AddnFixedExamplePypto : public OpDef {
public:
    explicit AddnFixedExamplePypto(const char* name) : OpDef(name)
    {
        // 池张量：N 个待求和张量
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        // 求和结果
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        // AI Core编译配置
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            // opFile.value必须与PyPTO kernel文件名以及 enable_pypto_kernel 保持一致
            .ExtendCfgInfo("opFile.value", "addn_fixed_example_pypto");
        // 仅注册ascend950(a5)
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(AddnFixedExamplePypto);
} // namespace ops
