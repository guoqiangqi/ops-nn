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
 * \file npu_clear_float_status_def.cpp
 * \brief Operator definition for npu_clear_float_status
 *
 * SE 文档"算子原型定义"章节 REG_OP:
 *   REG_OP(NPUClearFloatStatus)
 *       .INPUT(addr, TensorType{DT_FLOAT})
 *       .OUTPUT(data, TensorType({DT_FLOAT}))
 *       .OP_END_FACTORY_REG(NPUClearFloatStatus)
 *
 * dtype 组合（SE 文档"支持的数据类型与格式"章节）:
 *   #1: addr=float32, data=float32 (唯一组合)
 */

#include "register/op_def_registry.h"

namespace ops {
class NPUClearFloatStatus : public OpDef {
public:
    explicit NPUClearFloatStatus(const char* name) : OpDef(name)
    {
        // SE 文档"完整输入规格": addr (8,) float32 ND — 地址占位符
        this->Input("addr")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        // SE 文档"完整输出规格": data (8,) float32 ND — 固定输出 8 个 float32 零值
        this->Output("data")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        // SE 文档"算子属性": 无属性

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "npu_clear_float_status_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(NPUClearFloatStatus);
} // namespace ops
