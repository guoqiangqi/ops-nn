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
 * \file addn_example_pypto_def.cpp
 * \brief AddnExamplePypto算子的定义
 *
 * N元加法：N个同长张量逐元素求和。kernel由PyPTO DSL(op_kernel/addn_example_pypto.py)编写。
 * 输入个数N在运行期可变——输入 x 注册为 ParamType(DYNAMIC)，host 传 aclTensorList
 * （见 op_kernel 文件头说明）。
 */
#include "register/op_def_registry.h"

namespace ops {
/*!
 * \brief AddnExamplePypto算子类定义
 *
 * - 输入 x      : DYNAMIC 输入，N 个 [1, cols] FLOAT16 张量（host 侧为 aclTensorList）
 * - 输出 y      : [1, cols] FLOAT16，逐元素求和结果
 * - 输出 shapeOut: [1, rank] INT64，动态输入张量 0 的 shape（验证 pl.dynamic_input_dim）
 * - 属性 N      : 输入张量个数
 *
 * 支持的数据类型: x/y=FLOAT16, shapeOut=INT64
 * 支持的格式: ND
 */
class AddnExamplePypto : public OpDef {
public:
    explicit AddnExamplePypto(const char* name) : OpDef(name)
    {
        // 池张量：N 个待求和张量（EXPERIMENT: 端口级变长）
        this->Input("x")
            .ParamType(DYNAMIC)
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
        // 动态输入张量0的形状（rank 维）——由 pl.dynamic_input_dim 从折叠描述符逐轴读出，
        // 用于端到端验证该原语能读对真实 DYNAMIC 描述符里的 shape。
        // dtype 用 INT64，与 pl.dynamic_input_dim 的返回类型一致（无需任何 cast）。
        this->Output("shapeOut")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        // 变长输入的个数（EXPERIMENT）
        this->Attr("N").AttrType(OPTIONAL).Int(1);

        // AI Core编译配置
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            // opFile.value必须与PyPTO kernel文件名(op_kernel/addn_example_pypto.py)以及
            // enable_pypto_kernel(addn_example_pypto)保持一致
            .ExtendCfgInfo("opFile.value", "addn_example_pypto");
        // 仅注册ascend950(a5)，与toolkit自动推导的arch一致。
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(AddnExamplePypto); // 注册算子到算子信息库
} // namespace ops
